set -euo pipefail
export PATH="/opt/zupa-softgym/bin:/usr/local/cuda/bin:$PATH"
export PYFLEXROOT=/workspace/softgym/PyFlex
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
cmake -S "$PYFLEXROOT/bindings" -B "$PYFLEXROOT/bindings/build-zupa" -DPYBIND11_PYTHON_VERSION=3.10 -DPYTHON_EXECUTABLE=/opt/zupa-softgym/bin/python -Dpybind11_DIR="$(/opt/zupa-softgym/bin/python -m pybind11 --cmakedir)"
cmake --build "$PYFLEXROOT/bindings/build-zupa" --parallel 4
