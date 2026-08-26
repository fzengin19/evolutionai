#!/usr/bin/env bash
# =============================================================================
# evoenv — izole GPU/mamba ortami (micromamba tabanli, SISTEME DOKUNMAZ)
# =============================================================================
# NEDEN: causal-conv1d + mamba-ssm hazir wheel yayinlamiyor, kaynaktan
# derleniyor -- bu da nvcc + uyumlu bir host derleyici (g++) gerektiriyor.
# Daha once bunu sistem paketleriyle (pacman: cuda, gcc15, python-pytorch-cuda)
# cozmeye calisirken google-glog surum catismasi yuzunden derleme koptu ve
# temizlik icin ~25 sistem paketini kaldirmak gerekti (bkz. proje sohbet
# gecmisi, 2026-08-09).
#
# Bu script AYNI isi tamamen izole bir micromamba ortaminda yapar: nvcc, g++,
# torch, causal-conv1d, mamba-ssm hepsi $EVOENV_ROOT altinda yasar; pacman'a
# HIC dokunulmaz, sistemdeki hicbir kutuphaneyle (glog dahil) karismaz.
#
# GERI ALMA: tek komut -- rm -rf "$EVOENV_ROOT"  (varsayilan: ~/.evoenv)
#
# scripts/setup_mamba_env.sh (eski, sistem-genis /opt/cuda + gcc-15'e bagimli
# yontem) KASITLI olarak dokunulmadan birakildi -- referans/gecmis kayit.
# =============================================================================
set -euo pipefail

EVOENV_ROOT="${EVOENV_ROOT:-$HOME/.evoenv}"
EVOENV_NAME="${EVOENV_NAME:-evoenv}"
MICROMAMBA_BIN="$EVOENV_ROOT/bin/micromamba"

echo ">>> evoenv kok dizini: $EVOENV_ROOT"
echo ">>> ortam adi:         $EVOENV_NAME"

# --- 1) micromamba: tek statik binary, sisteme KURULMAZ, $EVOENV_ROOT icine ---
mkdir -p "$EVOENV_ROOT/bin"
if [ ! -x "$MICROMAMBA_BIN" ]; then
  echo ">>> micromamba indiriliyor -> $MICROMAMBA_BIN"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xj -C "$EVOENV_ROOT/bin" --strip-components=1 bin/micromamba
fi

export MAMBA_ROOT_PREFIX="$EVOENV_ROOT/root"

# --- 2) izole ortam: NO PIN, conda-forge+nvidia'nin cozdugu en guncel uyumlu
#     kombinasyon kurulur (kullanici tercihi: surum sabitleme yok). Solver
#     gxx <-> cuda-nvcc uyumunu kendi run-constraint metadata'siyla cozer;
#     sistemin gcc-16'sina hic dokunulmuyor (izole env kendi derleyicisini
#     getiriyor), o yuzden riski dusuk.
if [ ! -d "$MAMBA_ROOT_PREFIX/envs/$EVOENV_NAME" ]; then
  echo ">>> '$EVOENV_NAME' ortami olusturuluyor (conda-forge + nvidia kanali, en guncel surumler)..."
  "$MICROMAMBA_BIN" create -y -n "$EVOENV_NAME" \
    -c nvidia -c conda-forge \
    python gxx cuda-nvcc cuda-cudart-dev cuda-nvrtc
else
  echo ">>> '$EVOENV_NAME' zaten var, olusturma atlandi."
fi

# --- 3) ortami etkinlestir ---
# NOT: conda-forge/nvidia'nin activate.d betikleri (orn. cuda-nvcc'nin kendi
# activate script'i) "set -u" ile calismaya gore yazilmamis -- tanimsiz
# degiskenleri (NVCC_PREPEND_FLAGS gibi) varsayilan bos kabul ediyor. Bu
# yuzden etkinlestirme sirasinda "nounset"i gecici kapatiyoruz.
set +u
eval "$("$MICROMAMBA_BIN" shell hook -s bash)"
micromamba activate "$EVOENV_NAME"
set -u

export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
# YALNIZ sm_120: gecen seferki RAM krizinin kok nedeni 9 mimari icin paralel
# ptxas'ti (sm_75,80,87,90,100,103,110,120,121). Burada tek hedef mimariye
# sabitliyoruz.
export TORCH_CUDA_ARCH_LIST="12.0"
# 16GB sistem RAM'i icin guvenli paralellik tavani (varsayilan 8 -> 4).
export MAX_JOBS="${MAX_JOBS:-4}"
export CAUSAL_CONV1D_FORCE_BUILD=TRUE
export MAMBA_FORCE_BUILD=TRUE

echo ">>> pip paketleri kuruluyor (torch + derleme araclari, surum sabitlenmedi)..."
python -m pip install -q --upgrade pip
python -m pip install -q torch setuptools wheel packaging ninja einops

echo ">>> nvcc: $(nvcc --version | tail -1)"
echo ">>> gcc:  $("$CC" --version | head -1)"
echo ">>> arch: $TORCH_CUDA_ARCH_LIST  | MAX_JOBS: $MAX_JOBS"

echo ">>> causal-conv1d derleniyor (yalniz sm_120)..."
python -m pip install -v --no-build-isolation causal-conv1d

echo ">>> mamba-ssm derleniyor (yalniz sm_120)..."
python -m pip install -v --no-build-isolation mamba-ssm

echo ">>> dogrulama..."
python - <<'PY'
import torch, causal_conv1d, mamba_ssm
print("torch", torch.__version__, "cuda?", torch.cuda.is_available())
print("causal-conv1d", causal_conv1d.__version__)
print("mamba-ssm", mamba_ssm.__version__)
PY

echo ""
echo ">>> BITTI."
echo ">>> Kullanim:"
echo "      eval \"\$($MICROMAMBA_BIN shell hook -s bash)\" && micromamba activate $EVOENV_NAME"
echo ">>> Tamamen kaldirmak icin (sistemi ETKILEMEZ):"
echo "      rm -rf $EVOENV_ROOT"
