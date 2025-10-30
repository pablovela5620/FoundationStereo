# Acceleration Comparison Wrap-Up & Next Steps

## Key Takeaways
- TensorRT FP16 engine on RTX 5090 averages **≈ 60 ms** per inference (≈ 4.8× faster than PyTorch and ≈ 16.7× faster than ONNX Runtime) while staying within the disparity tolerance we enforced (mean abs diff ≤ 0.05, max ≤ 20 px, ≤ 32 outliers).
- ONNX Runtime (CUDA EP) remains numerically close to PyTorch but still needs ~1 s/inference because several ops fall back to generic kernels and induce host↔device copies.
- End-to-end point clouds from PyTorch/ONNX/TensorRT match to sub-millimetre average chamfer error once all three use the same resized inputs and identical masking/intrinsics.
- TensorRT plan files are **not portable** across GPU architectures or different driver/TRT stacks; keep the ONNX export plus build scripts to regenerate per target box.
- Minimal inference entry points (`scripts/onnx_infer.py`, `scripts/trt_infer.py`) now adhere to the jaxtyping/AGENTS style guide with explicit dtype+shape annotations on intermediate tensors.

## Minimal ONNX Inference Feature Plan
1. **Create a super-lean `scripts/onnx_infer.py`** (entirely separate from the benchmarking/validation code) that only relies on `numpy`, `onnxruntime`, `opencv-python-headless`, and `imageio`. It should accept left/right images, optional resize, the ONNX path, and emit disparity/point cloud outputs mirroring `run_demo.py`.
2. Add a slim Pixi environment (per [multi-environment docs](https://pixi.sh/latest/workspace/multi_environment/)):
   ```toml
   [feature.onnx-core]
   channels = ["conda-forge"]

   [feature.onnx-core.dependencies]
   python = "3.11.*"

   [feature.onnx-core.pypi-dependencies]
   numpy = "*"
   onnxruntime-gpu = "*"
   opencv-python-headless = "*"
   imageio = "*"
   open3d = "*"

   [environments.onnx]
   features = ["onnx-core"]
   ```
   Add a Pixi task (e.g. `onnx-infer`) pointing to the new script.
3. Document usage in `README.md` under a “Minimal ONNX Inference” section, clarifying that the main environment is still required for training and benchmarking. Include a runnable example:
   ```bash
   pixi run -e onnx python scripts/onnx_infer.py \
     --left_file ./assets/left.png \
     --right_file ./assets/right.png \
     --onnx_path ./pretrained_models/foundation_stereo.onnx \
     --out_dir ./outputs_min_onnx \
     --intrinsic_file ./assets/K.txt \
     --height 448 --width 672
   ```
4. After every exporter tweak, rerun `scripts/validate_onnx.py` from the default environment to confirm PyTorch ↔ ONNX parity and refresh the recorded timings below.

## Minimal TensorRT Inference Feature Plan
1. **Create a super-lean `scripts/trt_infer.py`** (separate from validation tooling) that loads a `.plan` via TensorRT’s Python API, binds inputs/outputs with CUDA streams (leveraging lightweight `torch` tensors), and writes disparity/point cloud outputs.
2. Add a slim TensorRT env:
   ```toml
   [feature.trt-core]
   channels = ["nvidia", "conda-forge"]

   [feature.trt-core.dependencies]
   python = "3.11.*"
   cuda-runtime = "12.8.*"

   [feature.trt-core.pypi-dependencies]
   numpy = "*"
   torch = { version = ">=2.7.0", index = "https://download.pytorch.org/whl/cu128" }
   tensorrt = "*"
   cuda-python = "*"
   opencv-python-headless = "*"
   imageio = "*"
   open3d = "*"
   nvidia-cuda-runtime-cu12 = "*"
   nvidia-cudnn-cu12 = "*"
   nvidia-cublas-cu12 = "*"

   [environments.trt]
   features = ["trt-core"]
   ```
   Expose a Pixi task (e.g. `trt-infer`) that mirrors the ONNX CLI.
3. Update the README with a “Minimal TensorRT Inference” section explaining how to generate the `.plan` (via the main env) and run the lean script. Include a runnable example:
   ```bash
   pixi run python scripts/build_trt_engine.py \
     --onnx_path ./pretrained_models/foundation_stereo.onnx \
     --engine_path ./pretrained_models/foundation_stereo.plan \
     --height 448 --width 672 --fp16 --workspace_gb 4

   pixi run -e trt python scripts/trt_infer.py \
     --left_file ./assets/left.png \
     --right_file ./assets/right.png \
     --engine_path ./pretrained_models/foundation_stereo.plan \
     --out_dir ./outputs_min_trt \
     --intrinsic_file ./assets/K.txt \
     --height 448 --width 672
   ```
4. If the lean TensorRT environment triggers CUDA driver error 35, fall back to the default environment (full CUDA toolkit) or refresh the host driver – the plan remains specific to the GPU architecture.

## Maintain the Full-Feature Main Environment
- Keep the default environment with PyTorch + ONNX Runtime + TensorRT so `scripts/validate_onnx.py`, `build_trt_engine.py`, and training utilities continue to work end-to-end.
- Ensure the new slim scripts import only packages declared in their respective environments.
- Update `pixi.toml` to include all three environments and add tasks so `pixi task list` exposes `onnx-infer`, `trt-infer`, and the existing comparison commands.
- After any model/export change, run the comparison script in the main env to confirm accuracy and speed expectations still hold.

## Validation Checklist
- [ ] `pixi run python scripts/validate_onnx.py …` (default env) reports PyTorch, ONNX, and TensorRT parity with expected timings.
- [ ] `pixi run -e onnx onnx-infer …` succeeds with only the minimal ONNX dependencies installed.
- [ ] `pixi run -e trt trt-infer …` executes the TensorRT engine using the lean environment.

## Quick Reference Commands
- PyTorch baseline (default env):
  ```bash
  pixi run python scripts/run_demo.py \
    --left_file ./assets/left.png \
    --right_file ./assets/right.png \
    --ckpt_dir ./pretrained_models/23-51-11/model_best_bp2.pth \
    --out_dir ./outputs_min_pytorch \
    --intrinsic_file ./assets/K.txt
  ```
- ONNX minimal inference:
  ```bash
  pixi run -e onnx python scripts/onnx_infer.py \
    --left_file ./assets/left.png \
    --right_file ./assets/right.png \
    --onnx_path ./pretrained_models/foundation_stereo.onnx \
    --out_dir ./outputs_min_onnx \
    --intrinsic_file ./assets/K.txt \
    --height 448 --width 672
  ```
- TensorRT minimal inference:
  ```bash
  pixi run -e trt python scripts/trt_infer.py \
    --left_file ./assets/left.png \
    --right_file ./assets/right.png \
    --engine_path ./pretrained_models/foundation_stereo.plan \
    --out_dir ./outputs_min_trt \
    --intrinsic_file ./assets/K.txt \
    --height 448 --width 672
  ```
- Timing/accuracy comparison (default env):
  ```bash
  pixi run python scripts/validate_onnx.py \
    --left_file ./assets/left.png \
    --right_file ./assets/right.png \
    --ckpt_dir ./pretrained_models/23-51-11/model_best_bp2.pth \
    --onnx_path ./pretrained_models/foundation_stereo.onnx \
    --engine_path ./pretrained_models/foundation_stereo.plan \
    --out_dir ./outputs_validation \
    --runs 25 \
    --warmup 5
  ```
