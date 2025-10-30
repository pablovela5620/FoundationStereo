"""Validate parity between PyTorch and ONNX inference."""

import os

os.environ.setdefault("XFORMERS_DISABLED", "1")

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import onnxruntime as ort
import torch
from jaxtyping import Float, UInt8
from omegaconf import OmegaConf

code_dir = Path(__file__).resolve().parent
sys.path.append(str(code_dir))
sys.path.append(str(code_dir.parent))

from core.foundation_stereo import FoundationStereo
from core.utils.utils import InputPadder
from run_demo_tensorrt import TensorRTEngineRunner


def _load_images(
    left_path: Path,
    right_path: Path,
    scale: float,
    height: int | None,
    width: int | None,
) -> tuple[
    UInt8[np.ndarray, "h w 3"],
    UInt8[np.ndarray, "h w 3"],
]:
    left_img: UInt8[np.ndarray, "h w 3"] = imageio.imread(left_path)
    right_img: UInt8[np.ndarray, "h w 3"] = imageio.imread(right_path)
    if height is not None and width is not None:
        left_img = cv2.resize(left_img, (width, height))
        right_img = cv2.resize(right_img, (width, height))
    if not np.isclose(scale, 1.0):
        left_img = cv2.resize(left_img, fx=scale, fy=scale, dsize=None)
        right_img = cv2.resize(right_img, fx=scale, fy=scale, dsize=None)
    return left_img, right_img


def _to_tensor(image: UInt8[np.ndarray, "h w 3"]) -> Float[torch.Tensor, "1 3 h w"]:
    tensor: Float[torch.Tensor, "1 3 h w"] = (
        torch.as_tensor(image.copy()).cuda().float()[None].permute(0, 3, 1, 2)
    )
    return tensor


def _load_pytorch_model(
    ckpt_path: Path,
    valid_iters: int,
) -> tuple[FoundationStereo, OmegaConf]:
    cfg_path = ckpt_path.parent / "cfg.yaml"
    cfg_dict = OmegaConf.load(cfg_path)
    cfg_dict["valid_iters"] = valid_iters
    if "vit_size" not in cfg_dict:
        cfg_dict["vit_size"] = "vitl"
    cfg = OmegaConf.create(cfg_dict)
    model = FoundationStereo(cfg)
    try:
        checkpoint = torch.load(ckpt_path, weights_only=False)
    except TypeError as exc:  # Older torch signature
        if "weights_only" in str(exc):
            checkpoint = torch.load(ckpt_path)
        else:  # pragma: no cover - re-raise unexpected issue
            raise
    model.load_state_dict(checkpoint["model"])
    model.cuda()
    model.eval()
    return model, cfg


def _run_pytorch(
    model: FoundationStereo,
    left_tensor: Float[torch.Tensor, "1 3 h w"],
    right_tensor: Float[torch.Tensor, "1 3 h w"],
    mixed_precision: bool,
    warmup: int,
    runs: int,
) -> tuple[Float[np.ndarray, "h w"], np.ndarray]:
    padder = InputPadder(left_tensor.shape, divis_by=32, force_square=False)
    padded_left, padded_right = padder.pad(left_tensor, right_tensor)
    timings: list[float] = []
    disparity = None
    total_iters = max(warmup + runs, 1)
    for idx in range(total_iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.cuda.amp.autocast(enabled=mixed_precision):
            disparity = model.forward(
                padded_left,
                padded_right,
                iters=model.args.valid_iters,
                test_mode=True,
            )
        torch.cuda.synchronize()
        if idx >= warmup:
            timings.append(time.perf_counter() - start)
    assert disparity is not None
    disparity_np = padder.unpad(disparity.float()).detach().cpu().numpy()
    torch_disp: Float[np.ndarray, "h w"] = disparity_np[0, 0]
    return torch_disp, np.asarray(timings)


def _run_onnx(
    onnx_path: Path,
    left_tensor: Float[torch.Tensor, "1 3 h w"],
    right_tensor: Float[torch.Tensor, "1 3 h w"],
    warmup: int,
    runs: int,
) -> tuple[Float[np.ndarray, "h w"], np.ndarray]:
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = [
        (
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "arena_extend_strategy": "kNextPowerOfTwo",
            },
        ),
        "CPUExecutionProvider",
    ]
    session = ort.InferenceSession(str(onnx_path), sess_options=session_options, providers=providers)
    inputs = {
        session.get_inputs()[0].name: left_tensor.detach().cpu().numpy(),
        session.get_inputs()[1].name: right_tensor.detach().cpu().numpy(),
    }
    outputs = None
    timings: list[float] = []
    total_iters = max(warmup + runs, 1)
    for idx in range(total_iters):
        start = time.perf_counter()
        outputs = session.run(None, inputs)
        duration = time.perf_counter() - start
        if idx >= warmup:
            timings.append(duration)
    assert outputs is not None
    onnx_disp: Float[np.ndarray, "h w"] = outputs[0].squeeze().astype(np.float32, copy=False)
    return onnx_disp, np.asarray(timings)


def _run_trt(
    engine_path: Path,
    left_tensor: Float[torch.Tensor, "1 3 h w"],
    right_tensor: Float[torch.Tensor, "1 3 h w"],
    height: int,
    width: int,
    warmup: int,
    runs: int,
) -> tuple[Float[np.ndarray, "h w"], np.ndarray]:
    runner = TensorRTEngineRunner(str(engine_path), height, width)
    timings: list[float] = []
    disparity: Float[np.ndarray, "h w"] | None = None
    total_iters = max(warmup + runs, 1)
    for idx in range(total_iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        disparity = runner(left_tensor, right_tensor)
        torch.cuda.synchronize()
        if idx >= warmup:
            timings.append(time.perf_counter() - start)
    assert disparity is not None
    trt_disp: Float[np.ndarray, "h w"] = disparity.astype(np.float32, copy=False)
    return trt_disp, np.asarray(timings)


def _compare(
    torch_disp: Float[np.ndarray, "h w"],
    onnx_disp: Float[np.ndarray, "h w"],
    outlier_threshold: float,
    max_outliers: int,
    max_mean_abs_diff: float,
    max_rmse: float,
    max_outlier_abs_diff: float,
) -> dict[str, float]:
    abs_diff = np.abs(torch_disp - onnx_disp)
    metrics = {
        "mean_abs_diff": float(abs_diff.mean()),
        "max_abs_diff": float(abs_diff.max()),
        "rmse": float(np.sqrt(np.mean(np.square(abs_diff)))),
    }
    outlier_mask = abs_diff > outlier_threshold
    outlier_count = int(outlier_mask.sum())
    metrics["outlier_count"] = outlier_count
    metrics["outlier_threshold"] = outlier_threshold
    metrics["outlier_max"] = float(abs_diff[outlier_mask].max()) if outlier_count else 0.0

    failures: list[str] = []
    if metrics["mean_abs_diff"] > max_mean_abs_diff:
        failures.append(
            f"mean_abs_diff {metrics['mean_abs_diff']:.4f} > {max_mean_abs_diff}"
        )
    if metrics["rmse"] > max_rmse:
        failures.append(f"rmse {metrics['rmse']:.4f} > {max_rmse}")
    if outlier_count > max_outliers:
        failures.append(f"outlier_count {outlier_count} > {max_outliers}")
    if outlier_count and metrics["outlier_max"] > max_outlier_abs_diff:
        failures.append(
            f"outlier_max {metrics['outlier_max']:.4f} > {max_outlier_abs_diff}"
        )
    if failures:
        raise AssertionError(
            "ONNX output deviates from PyTorch beyond tolerance: "
            + "; ".join(failures)
            + f"; metrics={metrics}"
        )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate PyTorch vs ONNX/TensorRT outputs")
    parser.add_argument("--left_file", default="./assets/left.png", type=Path)
    parser.add_argument("--right_file", default="./assets/right.png", type=Path)
    parser.add_argument(
        "--ckpt_path",
        default=Path("./pretrained_models/23-51-11/model_best_bp2.pth"),
        type=Path,
        help="PyTorch checkpoint path",
    )
    parser.add_argument(
        "--onnx_path",
        default=Path("./pretrained_models/foundation_stereo.onnx"),
        type=Path,
        help="Exported ONNX model path",
    )
    parser.add_argument(
        "--trt_path",
        default=None,
        type=Path,
        help="TensorRT engine path (.plan). Leave unset to skip TRT comparison.",
    )
    parser.add_argument("--valid_iters", type=int, default=20)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--height", type=int, default=448)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--warmup_runs", type=int, default=5)
    parser.add_argument("--runs", type=int, default=25)
    parser.add_argument("--outlier_threshold", type=float, default=5.0)
    parser.add_argument("--max_outliers", type=int, default=32)
    parser.add_argument("--max_mean_abs_diff", type=float, default=0.05)
    parser.add_argument("--max_rmse", type=float, default=0.1)
    parser.add_argument("--max_outlier_abs_diff", type=float, default=20.0)
    parser.add_argument(
        "--disable_mixed_precision",
        action="store_true",
        help="Force PyTorch inference to run in FP32 for parity with ONNX runtime.",
    )
    parser.add_argument("--log_level", default="INFO")
    return parser.parse_args()


def _format_timing_stats(label: str, timings: np.ndarray) -> str:
    return (
        f"{label} (runs={timings.size}): mean={timings.mean()*1e3:.2f} ms | "
        f"std={timings.std(ddof=0)*1e3:.2f} ms | min={timings.min()*1e3:.2f} ms | "
        f"max={timings.max()*1e3:.2f} ms"
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(message)s")

    torch.autograd.set_grad_enabled(False)

    left_img, right_img = _load_images(args.left_file, args.right_file, args.scale, args.height, args.width)
    left_tensor = _to_tensor(left_img)
    right_tensor = _to_tensor(right_img)

    model, cfg = _load_pytorch_model(args.ckpt_path, args.valid_iters)
    use_mixed_precision = bool(cfg.mixed_precision) and not args.disable_mixed_precision
    model.args.mixed_precision = use_mixed_precision
    torch_disp, torch_timings = _run_pytorch(
        model,
        left_tensor,
        right_tensor,
        use_mixed_precision,
        args.warmup_runs,
        args.runs,
    )
    logging.info(_format_timing_stats("PyTorch", torch_timings))

    if args.onnx_path is not None:
        onnx_disp, onnx_timings = _run_onnx(
            args.onnx_path,
            left_tensor,
            right_tensor,
            args.warmup_runs,
            args.runs,
        )
        metrics_onnx = _compare(
            torch_disp,
            onnx_disp,
            args.outlier_threshold,
            args.max_outliers,
            args.max_mean_abs_diff,
            args.max_rmse,
            args.max_outlier_abs_diff,
        )
        logging.info(_format_timing_stats("ONNX", onnx_timings))
        logging.info(
            "PyTorch vs ONNX diff → mean_abs_diff=%.4f max_abs_diff=%.4f rmse=%.4f outliers=%d",
            metrics_onnx["mean_abs_diff"],
            metrics_onnx["max_abs_diff"],
            metrics_onnx["rmse"],
            int(metrics_onnx.get("outlier_count", 0)),
        )

    if args.trt_path is not None:
        trt_disp, trt_timings = _run_trt(
            args.trt_path,
            left_tensor,
            right_tensor,
            args.height,
            args.width,
            args.warmup_runs,
            args.runs,
        )
        metrics_trt = _compare(
            torch_disp,
            trt_disp,
            args.outlier_threshold,
            args.max_outliers,
            args.max_mean_abs_diff,
            args.max_rmse,
            args.max_outlier_abs_diff,
        )
        logging.info(_format_timing_stats("TensorRT", trt_timings))
        logging.info(
            "PyTorch vs TensorRT diff → mean_abs_diff=%.4f max_abs_diff=%.4f rmse=%.4f outliers=%d",
            metrics_trt["mean_abs_diff"],
            metrics_trt["max_abs_diff"],
            metrics_trt["rmse"],
            int(metrics_trt.get("outlier_count", 0)),
        )


if __name__ == "__main__":
    main()
