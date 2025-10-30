"""Lightweight ONNX inference script for FoundationStereo."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import onnxruntime as ort
import open3d as o3d
import tyro
from jaxtyping import Float, Int, UInt8

Pads = tuple[int, int, int, int]


@dataclass(slots=True)
class OnnxInferConfig:
    """Configuration for minimal ONNX inference."""

    left_file: Path
    """Path to the left stereo image."""

    right_file: Path
    """Path to the right stereo image."""

    onnx_path: Path
    """Path to the ONNX model file."""

    out_dir: Path
    """Directory used to store disparity visualizations and point clouds."""

    intrinsic_file: Path = Path("assets/K.txt")
    """Text file containing intrinsics matrix (row-major) and stereo baseline."""

    height: int | None = None
    """Optional resize height applied before inference."""

    width: int | None = None
    """Optional resize width applied before inference."""

    scale: float = 1.0
    """Uniform pre-inference image scale factor; must lie within (0, 1]."""

    remove_invisible: bool = True
    """Mask points whose projected right coordinate is negative."""

    z_far: float = 10.0
    """Depth clipping distance (metres) applied when writing the point cloud."""

    denoise_cloud: bool = True
    """Apply radius outlier removal on the generated point cloud."""

    denoise_nb_points: int = 30
    """Minimum neighbours required for radius outlier filtering."""

    denoise_radius: float = 0.03
    """Search radius used for radius outlier filtering."""

    log_level: str = "INFO"
    """Python logging level string."""


def _load_image(path: Path) -> UInt8[np.ndarray, "h w c"]:
    img: UInt8[np.ndarray, "h w c"] = imageio.imread(path)  # type: ignore[assignment]
    if img.ndim == 2:
        tiled: UInt8[np.ndarray, "h w c"] = np.stack([img] * 3, axis=-1)
        img = tiled
    return img


def _resize_if_needed(
    img: UInt8[np.ndarray, "h w c"],
    height: int | None,
    width: int | None,
    scale: float,
) -> UInt8[np.ndarray, "h w c"]:
    result: UInt8[np.ndarray, "h w c"] = img
    if height is not None and width is not None:
        resized_hw: UInt8[np.ndarray, "h w c"] = cv2.resize(result, (width, height))
        result = resized_hw
    if scale != 1.0:
        if scale <= 0 or scale > 1:
            raise ValueError("scale must be within (0, 1]")
        resized_scale: UInt8[np.ndarray, "h w c"] = cv2.resize(result, None, fx=scale, fy=scale)
        result = resized_scale
    return result


def _pad_to_multiple(
    x: Float[np.ndarray, "b c h w"],
    multiple: int = 32,
) -> tuple[Float[np.ndarray, "b c h w"], Pads]:
    height: int = int(x.shape[2])
    width: int = int(x.shape[3])
    pad_h: int = (multiple - height % multiple) % multiple
    pad_w: int = (multiple - width % multiple) % multiple
    pad_top: int = pad_h // 2
    pad_bottom: int = pad_h - pad_top
    pad_left: int = pad_w // 2
    pad_right: int = pad_w - pad_left
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0, 0, 0)
    padded: Float[np.ndarray, "b c h w"] = np.pad(
        x,
        ((0, 0), (0, 0), (pad_top, pad_bottom), (pad_left, pad_right)),
        mode="constant",
    )
    return padded, (pad_top, pad_bottom, pad_left, pad_right)


def _unpad(
    x: Float[np.ndarray, "b c h w"],
    pads: Pads,
) -> Float[np.ndarray, "b c h w"]:
    top: int
    bottom: int
    left: int
    right: int
    top, bottom, left, right = pads
    if top or bottom or left or right:
        unpadded: Float[np.ndarray, "b c h w"] = x[
            ..., top : x.shape[-2] - bottom, left : x.shape[-1] - right
        ]
        return unpadded
    return x


def _colorize_disparity(
    disp: Float[np.ndarray, "h w"],
) -> UInt8[np.ndarray, "h w 3"]:
    valid: np.ndarray = np.isfinite(disp) & (disp > 0)
    if not np.any(valid):
        empty: UInt8[np.ndarray, "h w 3"] = np.zeros((*disp.shape, 3), dtype=np.uint8)
        return empty
    disp_valid: Float[np.ndarray, "n"] = disp[valid]
    disp_norm: Float[np.ndarray, "h w"] = (disp - disp_valid.min()) / (
        disp_valid.max() - disp_valid.min() + 1e-6
    )
    disp_norm = np.clip(disp_norm, 0.0, 1.0)
    disp_uint8: UInt8[np.ndarray, "h w"] = (disp_norm * 255).astype(np.uint8)
    vis: UInt8[np.ndarray, "h w 3"] = cv2.applyColorMap(disp_uint8, cv2.COLORMAP_JET)
    vis[~valid] = 0
    return vis


def _load_intrinsics(path: Path) -> tuple[Float[np.ndarray, "3 3"], float]:
    with open(path, "r", encoding="utf-8") as f:
        lines: list[str] = [line.strip() for line in f if line.strip()]
    K: Float[np.ndarray, "3 3"] = np.array(
        list(map(float, lines[0].split())), dtype=np.float32
    ).reshape(3, 3)
    baseline: float = float(lines[1])
    return K, baseline


def _save_point_cloud(
    disp: Float[np.ndarray, "h w"],
    left_img: UInt8[np.ndarray, "h w 3"],
    K: Float[np.ndarray, "3 3"],
    baseline: float,
    out_dir: Path,
    remove_invisible: bool,
    z_far: float,
    denoise: bool,
    denoise_nb: int,
    denoise_radius: float,
) -> None:
    ys: Int[np.ndarray, "h w"]
    xs: Int[np.ndarray, "h w"]
    ys, xs = np.meshgrid(np.arange(disp.shape[0]), np.arange(disp.shape[1]), indexing="ij")
    disparity: Float[np.ndarray, "h w"] = disp.copy()
    if remove_invisible:
        us_right: Float[np.ndarray, "h w"] = xs - disparity
        disparity[us_right < 0] = np.nan

    depth: Float[np.ndarray, "h w"] = K[0, 0] * baseline / disparity
    depth[np.isinf(depth) | np.isnan(depth) | (depth <= 0)] = 0.0

    xyz_map: Float[np.ndarray, "h w 3"] = depth2xyzmap(depth, K)
    points: Float[np.ndarray, "n 3"] = xyz_map.reshape(-1, 3)
    colors: UInt8[np.ndarray, "n 3"] = left_img.reshape(-1, 3)
    mask: np.ndarray = (points[:, 2] > 0) & (points[:, 2] <= z_far)
    filtered_points: Float[np.ndarray, "m 3"] = points[mask]
    filtered_colors: UInt8[np.ndarray, "m 3"] = colors[mask]

    pcd: o3d.geometry.PointCloud = toOpen3dCloud(filtered_points, filtered_colors)
    out_dir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(out_dir / "cloud.ply"), pcd)

    if denoise and len(pcd.points) > 0:
        _, ind = pcd.remove_radius_outlier(nb_points=denoise_nb, radius=denoise_radius)
        denoised: o3d.geometry.PointCloud = pcd.select_by_index(ind)
        o3d.io.write_point_cloud(str(out_dir / "cloud_denoise.ply"), denoised)


def depth2xyzmap(
    depth: Float[np.ndarray, "h w"],
    K: Float[np.ndarray, "3 3"],
) -> Float[np.ndarray, "h w 3"]:
    height: int = int(depth.shape[0])
    width: int = int(depth.shape[1])
    vs: Int[np.ndarray, "h w"]
    us: Int[np.ndarray, "h w"]
    vs, us = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    zs: Float[np.ndarray, "h w"] = depth
    xs: Float[np.ndarray, "h w"] = (us - K[0, 2]) * zs / K[0, 0]
    ys: Float[np.ndarray, "h w"] = (vs - K[1, 2]) * zs / K[1, 1]
    xyz: Float[np.ndarray, "h w 3"] = np.stack((xs, ys, zs), axis=-1)
    return xyz.astype(np.float32)


def toOpen3dCloud(
    points: Float[np.ndarray, "n 3"],
    colors: UInt8[np.ndarray, "n 3"],
) -> o3d.geometry.PointCloud:
    cloud: o3d.geometry.PointCloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    colors_float: Float[np.ndarray, "n 3"] = colors.astype(np.float64)
    if colors_float.max() > 1.0:
        colors_float /= 255.0
    cloud.colors = o3d.utility.Vector3dVector(colors_float)
    return cloud


def main(config: OnnxInferConfig) -> None:
    logging_level: int = getattr(logging, config.log_level.upper(), logging.INFO)
    logging.basicConfig(level=logging_level, format="%(message)s")

    left: UInt8[np.ndarray, "h w 3"] = _resize_if_needed(
        _load_image(config.left_file), config.height, config.width, config.scale
    )
    right: UInt8[np.ndarray, "h w 3"] = _resize_if_needed(
        _load_image(config.right_file), config.height, config.width, config.scale
    )

    out_dir: Path = config.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    left_tensor: Float[np.ndarray, "1 3 h w"] = left.astype(np.float32)[None].transpose(0, 3, 1, 2)
    right_tensor: Float[np.ndarray, "1 3 h w"] = right.astype(np.float32)[None].transpose(0, 3, 1, 2)

    left_padded: Float[np.ndarray, "1 3 h w"]
    pad_offsets: Pads
    left_padded, pad_offsets = _pad_to_multiple(left_tensor)
    left_tensor = left_padded
    right_padded: Float[np.ndarray, "1 3 h w"]
    _right_pads: Pads
    right_padded, _right_pads = _pad_to_multiple(right_tensor)
    right_tensor = right_padded

    session: ort.InferenceSession = ort.InferenceSession(
        str(config.onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    inputs: dict[str, Float[np.ndarray, "1 3 h w"]] = {
        session.get_inputs()[0].name: left_tensor,
        session.get_inputs()[1].name: right_tensor,
    }
    logging.info("Running ONNX inference ...")
    disp_batched: Float[np.ndarray, "b c h w"] = session.run(None, inputs)[0]
    disp_unpadded: Float[np.ndarray, "b c h w"] = _unpad(disp_batched, pad_offsets)
    disp: Float[np.ndarray, "h w"] = disp_unpadded.squeeze().astype(np.float32)

    vis: UInt8[np.ndarray, "h w 3"] = _colorize_disparity(disp)
    imageio.imwrite(out_dir / "vis.png", vis)

    np.save(out_dir / "disp.npy", disp)

    K: Float[np.ndarray, "3 3"]
    baseline: float
    K, baseline = _load_intrinsics(config.intrinsic_file)
    _save_point_cloud(
        disp,
        left,
        K,
        baseline,
        out_dir,
        config.remove_invisible,
        config.z_far,
        config.denoise_cloud,
        config.denoise_nb_points,
        config.denoise_radius,
    )
    logging.info("ONNX inference complete. Outputs written to %s", out_dir)


if __name__ == "__main__":
    config: OnnxInferConfig = tyro.cli(OnnxInferConfig)
    main(config)
