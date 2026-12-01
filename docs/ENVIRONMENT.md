# Environment

Set up and verified on 2026-10-19; every later stage reused this environment without dependency changes.

## Host

| Item | Observed value |
|---|---|
| OS | Windows 11 Pro, x64, version 10.0.26300 |
| CPU | AMD Ryzen 7 9850X3D, 8 cores / 16 logical processors |
| System memory | 31.19 GiB reported by Windows |
| GPU | NVIDIA GeForce RTX 5070, 12,227 MiB (`nvidia-smi`), compute capability 12.0 |
| NVIDIA driver | 617.42 (driver CUDA UMD version 13.4) |
| Python | CPython 3.13.15, standard 64-bit build; `py -3.13` resolves to it |
| pip | 26.2.1 |
| Standalone CUDA compiler | `nvcc` not on PATH; not needed |

The driver's CUDA version, the CUDA runtime bundled with PyTorch and a standalone CUDA Toolkit are different things. The prebuilt PyTorch wheels bring their own CUDA 13.0 runtime, so no toolkit is required.

## Project Environment

`.venv` is isolated from global site-packages (`include-system-site-packages = false`) and took about 3.05 GiB at setup, excluding the pip cache. Global packages were not changed.

| Direct dependency | Version | Why |
|---|---|---|
| torch | 2.14.0+cu130 | Official Windows CPython 3.13 CUDA 13.0 wheel; works on this GPU |
| torchvision | 0.29.0+cu130 | Official pair for Torch 2.14.0; detection operators verified |
| numpy | 2.5.3 | Matches the existing global environment |
| Pillow | 12.3.0 | Matches the existing global environment |
| pycocotools | 2.0.11 | Standard COCO API and COCOeval; compatible `cp312-abi3` Windows wheel |

`requirements.txt` pins these five; `requirements-lock.txt` records all 15 installed distributions from `pip freeze --all`, for this Windows x64 / CPython 3.13 / CUDA 13.0 setup only, without artifact hashes.

Checks run in `.venv` at setup: CUDA available on the RTX 5070; `torch.version.cuda` 13.0; cuDNN 92400; compiled architectures include `sm_120`; CPU and CUDA matrix multiplication, `torchvision.ops.nms` and `roi_align` gave the expected results; a small CUDA convolution ran; a Pillow/NumPy/Torch image roundtrip preserved pixels; `pip check` passed; a synthetic COCOeval case gave AP of about 1 for an exact detection and 0 for a disjoint one. These checks do not by themselves validate the model pipeline.

## Recreate the Environment

From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip --isolated --disable-pip-version-check install --only-binary=:all: --progress-bar off torch==2.14.0+cu130 torchvision==0.29.0+cu130 --index-url https://download.pytorch.org/whl/cu130
& .\.venv\Scripts\python.exe -m pip --isolated --disable-pip-version-check install --only-binary=:all: --progress-bar off -r requirements.txt --index-url https://pypi.org/simple
& .\.venv\Scripts\python.exe -m pip --isolated --disable-pip-version-check check
```

- Install the Torch pair from the official CUDA index first; plain `pip install -r requirements.txt` cannot find the CUDA builds. Do not use the CUDA index for the whole file: at setup time its NumPy mirror lacked 2.5.3 (the first install pulled 2.5.2, which the second replaced).
- To recreate every tested version, use `-r requirements-lock.txt` in the second install, then repeat the checks above.
- Do not use `--system-site-packages`, add `--extra-index-url`, or swap in a CPU or older-GPU Torch build. Recreate `.venv` on another machine instead of copying it.

## Use the Environment

Call the project interpreter directly; activation is optional and needs no execution-policy change:

```powershell
& .\.venv\Scripts\python.exe --version
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Select `.venv/Scripts/python.exe` as the editor's interpreter.

## Official Compatibility References

- [PyTorch 2.14.0 general availability](https://dev-discuss.pytorch.org/t/pytorch-2-14-0-general-availability/3431): Torch 2.14.0 and Torchvision 0.29.0 are released together.
- [CUDA 13.0 Torch wheels](https://download.pytorch.org/whl/cu130/torch/) and [Torchvision wheels](https://download.pytorch.org/whl/cu130/torchvision/): contain the `cp313-cp313-win_amd64` builds.
- [NVIDIA CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html): CUDA 13.x needs driver branch 580 or later; 617.42 qualifies.
- [NVIDIA CUDA GPU table](https://developer.nvidia.com/cuda/gpus): RTX 5070 has compute capability 12.0.
- [PyTorch note on bundled CUDA dependencies](https://discuss.pytorch.org/t/should-i-install-the-extra-cudatoolkit-and-cudnn/194528): prebuilt packages include the runtime libraries.
- [pycocotools 2.0.11](https://pypi.org/project/pycocotools/2.0.11/), [NumPy 2.5.3](https://pypi.org/project/numpy/2.5.3/#files) and [Pillow 12.3.0](https://pypi.org/project/pillow/12.3.0/#files) release files: Windows wheels for this interpreter.
- [Python packaging compatibility tags](https://packaging.pypa.io/en/stable/tags.html) and [pycocotools build configuration](https://github.com/ppwwyyxx/cocoapi/blob/master/PythonAPI/setup.py): why the `cp312-abi3` wheel works on standard CPython 3.13 (a free-threaded `cp313t` build is different).
