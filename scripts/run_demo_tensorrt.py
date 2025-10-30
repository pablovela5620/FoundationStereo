import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore')  # TODO

import argparse
import cv2
import glob
import imageio
import logging
import os
import numpy as np
from typing import List
import copy

import omegaconf
import onnxruntime as ort
import open3d as o3d
import torch
import yaml
import time

import numpy as np
import tensorrt as trt

import sys
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../')

from Utils import *
from core.foundation_stereo import FoundationStereo
from core.utils.utils import InputPadder


class TensorRTEngineRunner:
    def __init__(self, engine_path: str, height: int, width: int):
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        with open(engine_path, "rb") as f:
            engine_bytes = f.read()
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize engine {engine_path}")
        self.context = self.engine.create_execution_context()

        self.height = height
        self.width = width
        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self.output_specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}

        dtype_map = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
        }

        if hasattr(self.engine, "num_io_tensors"):
            tensor_count = self.engine.num_io_tensors
            tensor_names = [self.engine.get_tensor_name(i) for i in range(tensor_count)]
            for name in tensor_names:
                mode = self.engine.get_tensor_mode(name)
                if mode == trt.TensorIOMode.INPUT:
                    if not self.context.set_input_shape(name, (1, 3, self.height, self.width)):
                        raise RuntimeError(f"Failed to set shape for input {name}")
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)
            for name in self.output_names:
                shape = tuple(self.context.get_tensor_shape(name))
                dtype = dtype_map.get(self.engine.get_tensor_dtype(name))
                if dtype is None:
                    raise RuntimeError(f"Unsupported dtype for output tensor {name}")
                self.output_specs[name] = (shape, dtype)
            self.v3_api = True
        else:
            # Fallback to legacy bindings API
            for binding_index in range(self.engine.num_bindings):
                name = self.engine.get_binding_name(binding_index)
                if self.engine.binding_is_input(name):
                    self.context.set_binding_shape(binding_index, (1, 3, self.height, self.width))
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)
                    shape = tuple(self.context.get_binding_shape(binding_index))
                    dtype = dtype_map.get(self.engine.get_binding_dtype(name))
                    if dtype is None:
                        raise RuntimeError(f"Unsupported dtype for output tensor {name}")
                    self.output_specs[name] = (shape, dtype)
            if not self.context.all_binding_shapes_specified:
                raise RuntimeError("Not all binding shapes are specified for TensorRT context")
            self.v3_api = False

    def __call__(self, left_tensor: torch.Tensor, right_tensor: torch.Tensor) -> np.ndarray:
        stream = torch.cuda.current_stream()
        left_gpu = left_tensor.cuda(non_blocking=True).contiguous()
        right_gpu = right_tensor.cuda(non_blocking=True).contiguous()

        outputs: dict[str, torch.Tensor] = {}
        for name, (shape, dtype) in self.output_specs.items():
            outputs[name] = torch.empty(shape, device="cuda", dtype=dtype)

        if self.v3_api:
            if "left" in self.input_names:
                self.context.set_input_shape("left", (1, 3, self.height, self.width))
            if "right" in self.input_names:
                self.context.set_input_shape("right", (1, 3, self.height, self.width))
            assert self.context.set_tensor_address("left", int(left_gpu.data_ptr()))
            assert self.context.set_tensor_address("right", int(right_gpu.data_ptr()))
            for name, tensor in outputs.items():
                assert self.context.set_tensor_address(name, int(tensor.data_ptr()))
            if not self.context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
        else:
            bindings = [0] * self.engine.num_bindings
            bindings[self.engine.get_binding_index("left")] = int(left_gpu.data_ptr())
            bindings[self.engine.get_binding_index("right")] = int(right_gpu.data_ptr())
            for name, tensor in outputs.items():
                bindings[self.engine.get_binding_index(name)] = int(tensor.data_ptr())
            if not self.context.execute_async_v3(stream.cuda_stream, bindings):
                raise RuntimeError("TensorRT execution failed")

        stream.synchronize()
        first_output = outputs[next(iter(outputs))]
        return first_output.squeeze().cpu().numpy()

def preprocess(image_path, args):
    input_image = imageio.imread(image_path)
    if args.height and args.width:
      input_image = cv2.resize(input_image, (args.width, args.height))
    resized_image = torch.as_tensor(input_image.copy()).float()[None].permute(0,3,1,2).contiguous()
    return resized_image, input_image


def get_onnx_model(args):
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    model = ort.InferenceSession(args.pretrained, sess_options=session_options, providers=['CUDAExecutionProvider'])
    return model


def get_engine_model(args):
    return TensorRTEngineRunner(args.pretrained, args.height, args.width)


def inference(left_img_path: str, right_img_path: str, model, args: argparse.Namespace):
    left_img, input_left = preprocess(left_img_path, args)
    right_img, _ = preprocess(right_img_path, args)

    for _ in range(10):
      torch.cuda.synchronize()
      start_time = time.time()
      if args.pretrained.endswith('.onnx'):
          left_disp = model.run(None, {'left': left_img.numpy(), 'right': right_img.numpy()})[0]
      else:
          left_disp = model(left_img, right_img)
      torch.cuda.synchronize()
      end_time = time.time()
      logging.info(f'Inference time: {end_time - start_time:.3f} seconds')

    left_disp = left_disp.squeeze()  # HxW

    vis = vis_disparity(left_disp)
    vis = np.concatenate([input_left, vis], axis=1)
    imageio.imwrite(os.path.join(args.save_path, 'visual', left_img_path.split('/')[-1]), vis)

    if args.pc:
        save_path = left_img_path.split('/')[-1].split('.')[0] + '.ply'
        baseline = 193.001/1e3
        doffs = 0
        K = np.array([1998.842, 0, 588.364,
                    0, 1998.842, 505.864,
                    0,0,1]).reshape(3,3)
        depth = K[0,0]*baseline/(left_disp + doffs)
        xyz_map = depth2xyzmap(depth, K)
        pcd = toOpen3dCloud(xyz_map.reshape(-1,3), input_left.reshape(-1,3))
        keep_mask = (np.asarray(pcd.points)[:,2]>0) & (np.asarray(pcd.points)[:,2]<=args.z_far)
        keep_ids = np.arange(len(np.asarray(pcd.points)))[keep_mask]
        pcd = pcd.select_by_index(keep_ids)
        o3d.io.write_point_cloud(os.path.join(args.save_path, 'cloud', save_path), pcd)



def parse_args() -> omegaconf.OmegaConf:
    parser = argparse.ArgumentParser(description='Stereo 2025')
    code_dir = os.path.dirname(os.path.realpath(__file__))

    # File options
    parser.add_argument('--left_img', '-l', required=True, help='Path to left image.')
    parser.add_argument('--right_img', '-r', required=True, help='Path to right image.')
    parser.add_argument('--save_path', '-s', default=f'{code_dir}/../output', help='Path to save results.')
    parser.add_argument('--pretrained', default='2024-12-13-23-51-11/model_best_bp2.pth', help='Path to pretrained model')

    # Inference options
    parser.add_argument('--height', type=int, default=448, help='Image height')
    parser.add_argument('--width', type=int, default=672, help='Image width')
    parser.add_argument('--pc', action='store_true', help='Save point cloud')
    parser.add_argument('--z_far', default=100, type=float, help='max depth to clip in point cloud')
    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    paths = ['continuous/disparity', 'visual', 'denoised_cloud', 'cloud']
    for p in paths:
        os.makedirs(os.path.join(args.save_path, p), exist_ok=True)

    assert os.path.isfile(args.pretrained), f'Pretrained model {args.pretrained} not found'
    logging.info('Pretrained model loaded from %s', args.pretrained)
    set_seed(0)
    if args.pretrained.endswith('.onnx'):
        model = get_onnx_model(args)
    elif args.pretrained.endswith('.engine') or args.pretrained.endswith('.plan'):
        model = get_engine_model(args)
    else:
        assert False, f'Unknown model format {args.pretrained}.'

    inference(args.left_img, args.right_img, model, args)

if __name__ == '__main__':
    main()
