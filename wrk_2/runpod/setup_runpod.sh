#!/usr/bin/env bash
set -euo pipefail
# RunPod setup verified on RTX PRO 4000 Blackwell / Ubuntu 24.04, November 4, 2026.
# Run from the extracted repository. Use a CUDA 12.8 development image with SSH (Blackwell-compatible PyTorch).
test -f pyproject.toml
export PATH="/usr/local/cuda/bin:$PATH"
command -v nvidia-smi
command -v nvcc
nvidia-smi
nvcc --version
test "$(uname -m)" = x86_64
ldconfig -p | grep libEGL_nvidia > /dev/null || {
  echo 'NVIDIA EGL driver library is missing; graphics passthrough is required.' >&2
  exit 1
}
apt-get update
apt-get install -y git build-essential libgl1-mesa-dev libegl1 libglfw3-dev freeglut3-dev libgles2-mesa-dev libxext6 libx11-6 curl ca-certificates
# Ubuntu 24.04 protects its system Python; bootstrap uv in a dedicated venv.
apt-get install -y python3-venv
python3 -m venv /opt/zupa-bootstrap
/opt/zupa-bootstrap/bin/python -m pip install 'uv==0.9.7'
uv() { /opt/zupa-bootstrap/bin/uv "$@"; }
TASK_ROOT="$(pwd)"
uv python install 3.10
# The verified pod already has working torch 2.8.0+cu128 with sm_120 support.
# Pin matching versions in the isolated environment; uv may materialize matching dependencies.
python -c "import torch, torchvision; assert torch.cuda.is_available(); assert 'sm_120' in torch.cuda.get_arch_list(); print(torch.__version__, torchvision.__version__)"
# Software on local container disk; experiment evidence stays under /workspace.
test -x /opt/zupa-act/bin/python || uv venv --python "$(command -v python)" --system-site-packages /opt/zupa-act
if [ -e /workspace/zupa-act ] && [ ! -L /workspace/zupa-act ]; then
  mv /workspace/zupa-act "/workspace/zupa-act.partial.$(date +%s)"
fi
ln -sfn /opt/zupa-act /workspace/zupa-act
printf 'torch==2.8.0\ntorchvision==0.23.0\nnumpy==2.2.6\n' > /workspace/zupa-act-constraints.txt
uv pip install --python /opt/zupa-act/bin/python -c /workspace/zupa-act-constraints.txt 'lerobot==0.6.1' 'numpy==2.2.6' 'matplotlib==3.10.8' 'scipy==1.15.3' 'pyyaml==6.0.3' 'nbclient==0.10.4' 'ipykernel==6.30.1'
/opt/zupa-act/bin/python -m ipykernel install --sys-prefix --name zupa-act-runpod --display-name "ZUPA ACT RunPod"
# Legacy simulator worker: never mix these dependencies into the training environment.
test -x /opt/zupa-softgym/bin/python || uv venv --python 3.10 /opt/zupa-softgym
ln -sfn /opt/zupa-softgym /workspace/zupa-softgym
uv pip install --python /opt/zupa-softgym/bin/python 'pip==23.3.2' 'setuptools==65.5.0' 'wheel==0.38.4'
uv pip install --python /opt/zupa-softgym/bin/python 'numpy==1.23.5' 'scipy==1.10.1' 'opencv-python==4.8.0.76' 'Pillow==9.5.0' 'PyYAML==6.0.3' 'pybind11==2.10.4' 'cmake==3.27.9' 'imageio==2.31.6' 'joblib==1.3.2' 'pyquaternion==0.9.9' 'gym==0.23.1' 'moviepy==1.0.3' 'imageio-ffmpeg==0.4.9' 'gtimer==1.0.0b5' 'scikit-video==1.1.11' 'plotly==5.18.0' 'Shapely==1.8.5.post1' 'matplotlib==3.7.5'
if [ ! -d /workspace/softgym/.git ]; then
    git clone https://github.com/Xingyu-Lin/softgym.git /workspace/softgym
fi
git -C /workspace/softgym checkout bb383f64cd488062587714abbae38f27ed9f2457
export PYFLEXROOT=/workspace/softgym/PyFlex
export PATH="/opt/zupa-softgym/bin:$PATH"
mkdir -p /opt/zupa-compat
cat > /opt/zupa-compat/finite_math_compat.cpp <<'CPP'
#include <cmath>
// FleX's older archive references an unversioned glibc finite-input alias.
// The public powf implementation provides the corresponding finite-input operation.
extern "C" float __powf_finite(float x, float y) { return std::pow(x, y); }
CPP
python3 - <<'PYCOMPAT'
from pathlib import Path
p = Path('/workspace/softgym/PyFlex/bindings/CMakeLists.txt')
s = p.read_text()
line = 'target_sources(pyflex PRIVATE /opt/zupa-compat/finite_math_compat.cpp)'
if line not in s:
    p.write_text(s + '\n' + line + '\n')
PYCOMPAT
# Extract NVIDIA's legacy CUDA runtime locally; never install/downgrade host drivers.
python3 - <<'PYCUDART'
from pathlib import Path
import urllib.request, hashlib
p = Path('/opt/zupa-compat/cuda-cudart92.deb')
url = 'https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1604/x86_64/cuda-cudart-9-2_9.2.148.1-1_amd64.deb'
data = p.read_bytes() if p.exists() else urllib.request.urlopen(url).read()
assert hashlib.sha256(data).hexdigest() == 'ee8e53c120a66a66cece19eccf21781f266486af4d55d1d972caaea8d13febcc'
p.write_bytes(data)
PYCUDART
dpkg-deb -x /opt/zupa-compat/cuda-cudart92.deb /opt/zupa-cuda92
# Configure explicitly for Python 3.10; upstream compile_1.0.sh hardcodes 3.6.
cmake -S "$PYFLEXROOT/bindings" -B "$PYFLEXROOT/bindings/build-zupa" -DCUDA_USE_STATIC_CUDA_RUNTIME=OFF -DCUDA_CUDART_LIBRARY=/opt/zupa-cuda92/usr/local/cuda-9.2/targets/x86_64-linux/lib/libcudart.so.9.2.148 -DPYBIND11_PYTHON_VERSION=3.10 -DPYTHON_EXECUTABLE=/opt/zupa-softgym/bin/python -Dpybind11_DIR="$(/opt/zupa-softgym/bin/python -m pybind11 --cmakedir)"
cmake --build "$PYFLEXROOT/bindings/build-zupa" --parallel 4
mkdir -p runs/act_prep
cat > runs/act_prep/runpod_env.sh <<ENV
export PYFLEXROOT=/workspace/softgym/PyFlex
export PYTHONPATH="$TASK_ROOT:/workspace/softgym:/workspace/softgym/PyFlex/bindings/build-zupa"
export LD_LIBRARY_PATH="/workspace/softgym/PyFlex/external/SDL2-2.0.4/lib/x64:\${LD_LIBRARY_PATH:-}"
export ZUPA_SOFTGYM_PYTHON=/opt/zupa-softgym/bin/python
export ZUPA_PROFILE=runpod
ENV
echo 'Setup built. Next: source runs/act_prep/runpod_env.sh and execute the notebook preflight.'
