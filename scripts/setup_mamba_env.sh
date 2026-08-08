#!/usr/bin/env bash
# =============================================================================
# Mamba-2 (SSD) izole ortam kurulumu — RTX 5060 Ti / SM_120 / Blackwell
# =============================================================================
# NEDEN: mamba-ssm ve causal-conv1d hazır wheel YAYINLAMIYOR (source-only). Bu
# yüzden CUDA extension'ları YEREL derlenir. Sistem Python'ına (3.14, PEP 668
# externally-managed) DOKUNMAYIZ; torch 2.12'yi miras alan izole bir venv kurar,
# mamba-ssm + causal-conv1d'yi sm_120 için derleriz.
#
# Ortam PROJE DIŞINA kurulur ($MAMBA_VENV) — session-revert'ler projeyi geri
# alsa bile derlenmiş ortam korunur.
#
# Kanıtlanmış tarif (2026-07-02, GPU'da derlendi):
#   - gcc-15 zorunlu: sistem gcc-16, CUDA 13.3 nvcc yalnız gcc<=15 kabul eder.
#   - TORCH_CUDA_ARCH_LIST=12.0: sm_120 (Blackwell) fast-path derlemesi.
#   - --no-build-isolation: venv'in miras aldığı torch 2.12 build sırasında görünsün.
#   - setuptools<82: torch 2.12 sınırı.
# =============================================================================
set -euo pipefail

MAMBA_VENV="${MAMBA_VENV:-$HOME/.venvs/evolutionai-mamba}"
export CUDA_HOME=/opt/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15
export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-15"
export TORCH_CUDA_ARCH_LIST="12.0"
export CAUSAL_CONV1D_FORCE_BUILD=TRUE
export MAMBA_FORCE_BUILD=TRUE
export MAX_JOBS="${MAX_JOBS:-8}"

echo ">>> venv: $MAMBA_VENV (sistem torch 2.12'yi miras alır)"
python3.14 -m venv --system-site-packages "$MAMBA_VENV"
# shellcheck disable=SC1091
source "$MAMBA_VENV/bin/activate"

python -m pip install -q --upgrade pip
python -m pip install -q "setuptools<82" wheel packaging ninja einops

echo ">>> nvcc: $(nvcc --version | tail -1)  | gcc: $CC  | arch: $TORCH_CUDA_ARCH_LIST"

echo ">>> causal-conv1d derleniyor (sm_120)..."
python -m pip install -v --no-build-isolation causal-conv1d

echo ">>> mamba-ssm derleniyor (sm_120)..."
python -m pip install -v --no-build-isolation mamba-ssm

echo ">>> doğrulama..."
python - <<'PY'
import torch, causal_conv1d, mamba_ssm
print("torch", torch.__version__, "cuda?", torch.cuda.is_available())
print("causal-conv1d", causal_conv1d.__version__)
print("mamba-ssm", mamba_ssm.__version__)
PY
echo ">>> BITTI. Kullanım:  source $MAMBA_VENV/bin/activate"
