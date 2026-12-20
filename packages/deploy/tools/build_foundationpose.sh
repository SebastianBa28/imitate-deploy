#!/usr/bin/env bash
# Builds FoundationPose's CUDA/C++ extensions into the pixi `pose` env, for this GPU (sm_120, CUDA 12.8):
#   cd packages/deploy && pixi run -e pose build-fp
# Needs <repo>/third_party/FoundationPose (git clone https://github.com/NVlabs/FoundationPose). pytorch3d takes
# ~10-20 min to compile. Re-running skips what is already installed (FORCE=1 rebuilds everything).
set -euo pipefail
: "${CONDA_PREFIX:?run through pixi: pixi run -e pose build-fp}"
FP_ROOT="$(cd "${FP_ROOT:?}" && pwd)"
export CUDA_HOME="$CONDA_PREFIX" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export MAX_JOBS="${MAX_JOBS:-$(( $(nproc) / 2 ))}"     # pytorch3d's nvcc jobs use a lot of RAM
PY=python
have() { [ -z "${FORCE:-}" ] && $PY -c "import $1" 2>/dev/null; }

echo "== torch: $($PY -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())')"
echo "== nvcc:  $(nvcc --version | tail -1)"

if have nvdiffrast.torch; then echo "== nvdiffrast: installed"; else
  echo "== nvdiffrast"; $PY -m pip install --no-build-isolation --no-deps git+https://github.com/NVlabs/nvdiffrast.git
fi

if have pytorch3d.renderer; then echo "== pytorch3d: installed"; else
  echo "== pytorch3d (slow)"; FORCE_CUDA=1 $PY -m pip install --no-build-isolation --no-deps \
    git+https://github.com/facebookresearch/pytorch3d.git
fi

echo "== mycpp"
if [ -n "${FORCE:-}" ] || ! ls "$FP_ROOT"/mycpp/build/mycpp*.so >/dev/null 2>&1; then
  rm -rf "$FP_ROOT/mycpp/build" && mkdir -p "$FP_ROOT/mycpp/build" && cd "$FP_ROOT/mycpp/build"
  cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
    -DPython3_ROOT_DIR="$CONDA_PREFIX" -DPYBIND11_PYTHON_EXECUTABLE="$CONDA_PREFIX/bin/python"
  cmake --build . -j"$(nproc)"
fi

cd "$FP_ROOT"
$PY -c "
import sys; sys.path.insert(0, 'mycpp/build')
import torch, nvdiffrast.torch, pytorch3d.renderer, mycpp
print('== OK: torch', torch.__version__, 'arch', torch.cuda.get_arch_list(), 'device', torch.cuda.get_device_name(0))"
