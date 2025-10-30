"""Build a TensorRT engine from an ONNX model using Python API."""

import argparse
import logging
from pathlib import Path

import tensorrt as trt
import torch


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    height: int,
    width: int,
    fp16: bool,
    workspace_gb: float,
) -> None:
    logger = trt.Logger(trt.Logger.INFO)
    trt.init_libnvinfer_plugins(logger, "")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to build TensorRT engines")
    torch.cuda.set_device(0)

    builder = trt.Builder(logger)
    network_flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flag)
    parser = trt.OnnxParser(network, logger)

    logging.info("Parsing ONNX model: %s", onnx_path)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for idx in range(parser.num_errors):
                logging.error("ONNX parser error %d: %s", idx, parser.get_error(idx))
            raise RuntimeError("Failed to parse ONNX model")

    config = builder.create_builder_config()
    workspace_bytes = int(workspace_gb * (1 << 30))
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    logging.info("Workspace size set to %.2f GB", workspace_gb)

    if fp16 and builder.platform_has_fast_fp16:
        logging.info("Enabling FP16 precision")
        config.set_flag(trt.BuilderFlag.FP16)
    elif fp16:
        logging.warning("Requested FP16 but platform does not support fast FP16")

    profile = builder.create_optimization_profile()
    min_shape = (1, 3, height, width)
    opt_shape = min_shape
    max_shape = min_shape
    for idx in range(network.num_inputs):
        tensor = network.get_input(idx)
        profile.set_shape(tensor.name, min_shape, opt_shape, max_shape)
        logging.info("Set optimization profile for input '%s' -> %s", tensor.name, min_shape)
    config.add_optimization_profile(profile)

    logging.info("Building TensorRT engine ...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("Failed to build TensorRT engine")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized_engine))
    logging.info("Saved TensorRT engine to %s", engine_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a TensorRT engine from ONNX")
    parser.add_argument("--onnx_path", type=Path, required=True)
    parser.add_argument("--engine_path", type=Path, required=True)
    parser.add_argument("--height", type=int, default=448)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 precision")
    parser.add_argument("--workspace_gb", type=float, default=8.0)
    parser.add_argument("--log_level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(message)s")
    build_engine(args.onnx_path, args.engine_path, args.height, args.width, args.fp16, args.workspace_gb)


if __name__ == "__main__":
    main()
