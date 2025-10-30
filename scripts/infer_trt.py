"""Lightweight TensorRT inference script for FoundationStereo."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
import open3d as o3d
import torch
import tensorrt as trt
import tyro
from jaxtyping import Float, Int, UInt8

RGBImage = UInt8[np.ndarray, "h w 3"]
DispMap = Float[np.ndarray, "h w"]
DepthMap = Float[np.ndarray, "h w"]
PointCloudArray = Float[np.ndarray, "n 3"]
TorchInput = Float[torch.Tensor, "1 3 h w"]
TorchDisp = Float[torch.Tensor, "1 1 h w"]
XYZMap = Float[np.ndarray, "h w 3"]
OutputsMeta = dict[str, tuple[tuple[int, ...], torch.dtype]]


@dataclass(slots=True)
class TrtInferConfig:
    """Configuration for minimal TensorRT inference."""

    left_file: Path
    """Path to the left stereo image."""

    right_file: Path
    """Path to the right stereo image."""

    engine_path: Path
    """Path to the TensorRT engine (.plan) file."""

    out_dir: Path
    """Directory used to store disparity visualizations and point clouds."""

    intrinsic_file: Path = Path("assets/K.txt")
    """Text file containing intrinsics matrix (row-major) and stereo baseline."""

    height: int = 448
    """Resize height applied prior to TensorRT inference."""

    width: int = 672
    """Resize width applied prior to TensorRT inference."""

    scale: float = 1.0
    """Uniform image scale factor applied after resizing; must lie within (0, 1]."""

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


class TensorRTEngineRunner:
    """Minimal TensorRT engine wrapper supporting explicit batch inputs."""

    def __init__(self, engine_path: Path, height: int, width: int) -> None:
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device required for TensorRT inference")
        torch.cuda.init()
        # Maintain a dedicated non-default CUDA stream to avoid TensorRT default-stream fallbacks.
        self.stream: torch.cuda.Stream = torch.cuda.Stream()
        with open(engine_path, "rb") as f:
            engine_bytes = f.read()
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.height = height
        self.width = width

        if not hasattr(self.engine, "num_io_tensors"):
            raise RuntimeError(
                "TensorRT runtime API v3 required; rebuild the engine with TensorRT 10.0 or newer."
            )
        self._init_v3_api()

    def _init_v3_api(self) -> None:
        dtype_map = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
        }
        self.left_tensor_name: str = ""
        self.right_tensor_name: str = ""
        self.outputs: OutputsMeta = {}
        for idx in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(idx)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                if not self.context.set_input_shape(
                    name, (1, 3, self.height, self.width)
                ):
                    raise RuntimeError(f"Failed to set input shape for tensor {name}")
                if name == "left":
                    self.left_tensor_name = name
                elif name == "right":
                    self.right_tensor_name = name
            else:
                shape = tuple(self.context.get_tensor_shape(name))
                dtype = dtype_map.get(self.engine.get_tensor_dtype(name))
                if dtype is None:
                    raise RuntimeError(f"Unsupported output dtype for tensor {name}")
                self.outputs[name] = (shape, dtype)
        if hasattr(self.context, "all_tensor_shapes_specified"):
            if not self.context.all_tensor_shapes_specified:
                raise RuntimeError("TensorRT context has unspecified tensor shapes")
        if not self.left_tensor_name or not self.right_tensor_name:
            raise RuntimeError(
                "TensorRT engine must expose 'left' and 'right' tensors when using runtime API v3."
            )

    def __call__(self, left_tensor: TorchInput, right_tensor: TorchInput) -> DispMap:
        default_stream: torch.cuda.Stream = torch.cuda.current_stream()
        self.stream.wait_stream(default_stream)
        output_tensors: dict[str, TorchDisp] = {}

        with torch.cuda.stream(self.stream):
            left: TorchInput = left_tensor.cuda(non_blocking=True).contiguous()
            right: TorchInput = right_tensor.cuda(non_blocking=True).contiguous()

            for name, (shape, dtype) in self.outputs.items():
                if len(shape) != 4:
                    raise RuntimeError(
                        f"Unexpected output rank for tensor {name}: {shape}"
                    )
                batch, channels, height, width = shape
                if batch != 1 or channels != 1:
                    raise RuntimeError(
                        f"Expected (1, 1, H, W) output, got {shape} for tensor {name}"
                    )
                tensor: TorchDisp = torch.empty(shape, dtype=dtype, device="cuda")
                output_tensors[name] = tensor

            assert self.context.set_tensor_address(
                self.left_tensor_name, int(left.data_ptr())
            )
            assert self.context.set_tensor_address(
                self.right_tensor_name, int(right.data_ptr())
            )
            for name, tensor in output_tensors.items():
                assert self.context.set_tensor_address(name, int(tensor.data_ptr()))
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")

        self.stream.synchronize()
        default_stream.wait_stream(self.stream)

        first_output: TorchDisp = output_tensors[next(iter(output_tensors))]
        disparity: DispMap = first_output.squeeze().cpu().numpy().astype(np.float32)
        return disparity


def _load_image(path: Path) -> RGBImage:
    img: RGBImage = imageio.imread(path)  # type: ignore[assignment]
    if img.ndim == 2:
        tiled: RGBImage = np.stack([img] * 3, axis=-1)
        img = tiled
    return img


def _resize(
    img: RGBImage,
    height: int,
    width: int,
    scale: float,
) -> RGBImage:
    resized_hw: RGBImage = cv2.resize(img, (width, height))
    result: RGBImage = resized_hw
    if scale != 1.0:
        if scale <= 0 or scale > 1:
            raise ValueError("scale must be within (0, 1]")
        resized_scale: RGBImage = cv2.resize(result, None, fx=scale, fy=scale)
        result = resized_scale
    return result


def _tensor_from_image(img: RGBImage) -> TorchInput:
    tensor: TorchInput = torch.as_tensor(
        img.copy(), dtype=torch.float32, device="cuda"
    ).permute(2, 0, 1)[None]
    return tensor


def _load_intrinsics(path: Path) -> tuple[Float[np.ndarray, "3 3"], float]:
    with open(path, "r", encoding="utf-8") as f:
        lines: list[str] = [line.strip() for line in f if line.strip()]
    K: Float[np.ndarray, "3 3"] = np.array(
        list(map(float, lines[0].split())), dtype=np.float32
    ).reshape(3, 3)
    baseline: float = float(lines[1])
    return K, baseline


def depth2xyzmap(
    depth: DepthMap,
    K: Float[np.ndarray, "3 3"],
) -> XYZMap:
    height: int = int(depth.shape[0])
    width: int = int(depth.shape[1])
    vs: Int[np.ndarray, "h w"]
    us: Int[np.ndarray, "h w"]
    vs, us = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    xs: DepthMap = (us - K[0, 2]) * depth / K[0, 0]
    ys: DepthMap = (vs - K[1, 2]) * depth / K[1, 1]
    xyz: XYZMap = np.stack((xs, ys, depth), axis=-1).astype(np.float32)
    return xyz


def toOpen3dCloud(
    points: PointCloudArray,
    colors: UInt8[np.ndarray, "n 3"],
) -> o3d.geometry.PointCloud:
    pc: o3d.geometry.PointCloud = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    colors_float: Float[np.ndarray, "n 3"] = colors.astype(np.float64)
    if colors_float.max() > 1.0:
        colors_float /= 255.0
    pc.colors = o3d.utility.Vector3dVector(colors_float)
    return pc


def _colorize_disparity(
    disp: DispMap,
) -> UInt8[np.ndarray, "h w 3"]:
    valid: np.ndarray = np.isfinite(disp) & (disp > 0)
    if not np.any(valid):
        empty: UInt8[np.ndarray, "h w 3"] = np.zeros((*disp.shape, 3), dtype=np.uint8)
        return empty
    disp_valid: DispMap = disp[valid]
    disp_norm: DispMap = (disp - disp_valid.min()) / (
        disp_valid.max() - disp_valid.min() + 1e-6
    )
    disp_norm = np.clip(disp_norm, 0.0, 1.0)
    disp_uint8: UInt8[np.ndarray, "h w"] = (disp_norm * 255).astype(np.uint8)
    vis: UInt8[np.ndarray, "h w 3"] = cv2.applyColorMap(disp_uint8, cv2.COLORMAP_JET)
    vis[~valid] = 0
    return vis


def _save_point_cloud(
    disp: DispMap,
    left_img: RGBImage,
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
    ys, xs = np.meshgrid(
        np.arange(disp.shape[0]), np.arange(disp.shape[1]), indexing="ij"
    )
    disparity: DispMap = disp.copy()
    if remove_invisible:
        disparity[xs - disparity < 0] = np.nan
    depth: DepthMap = K[0, 0] * baseline / disparity
    depth[np.isinf(depth) | np.isnan(depth) | (depth <= 0)] = 0.0
    xyz_map: XYZMap = depth2xyzmap(depth, K)
    points: PointCloudArray = xyz_map.reshape(-1, 3)
    colors: UInt8[np.ndarray, "n 3"] = left_img.reshape(-1, 3)
    mask: np.ndarray = (points[:, 2] > 0) & (points[:, 2] <= z_far)
    filtered_points: PointCloudArray = points[mask]
    filtered_colors: UInt8[np.ndarray, "m 3"] = colors[mask]
    pcd: o3d.geometry.PointCloud = toOpen3dCloud(filtered_points, filtered_colors)
    out_dir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(out_dir / "cloud.ply"), pcd)
    if denoise and len(pcd.points) > 0:
        _, ind = pcd.remove_radius_outlier(nb_points=denoise_nb, radius=denoise_radius)
        denoised: o3d.geometry.PointCloud = pcd.select_by_index(ind)
        o3d.io.write_point_cloud(str(out_dir / "cloud_denoise.ply"), denoised)


def main(config: TrtInferConfig) -> None:
    logging_level: int = getattr(logging, config.log_level.upper(), logging.INFO)
    logging.basicConfig(level=logging_level, format="%(message)s")

    left: RGBImage = _resize(
        _load_image(config.left_file), config.height, config.width, config.scale
    )
    right: RGBImage = _resize(
        _load_image(config.right_file), config.height, config.width, config.scale
    )

    runner: TensorRTEngineRunner = TensorRTEngineRunner(
        config.engine_path, left.shape[0], left.shape[1]
    )
    left_tensor: TorchInput = _tensor_from_image(left)
    right_tensor: TorchInput = _tensor_from_image(right)

    logging.info("Running TensorRT inference ...")
    disp: DispMap = runner(left_tensor, right_tensor).astype(np.float32)

    vis: UInt8[np.ndarray, "h w 3"] = _colorize_disparity(disp)
    out_dir: Path = config.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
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
    logging.info("TensorRT inference complete. Outputs written to %s", out_dir)


if __name__ == "__main__":
    config: TrtInferConfig = tyro.cli(TrtInferConfig)
    main(config)
