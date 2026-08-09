#!/usr/bin/env bash
# =============================================================================
# "Pure lane" geliştirme ortamı — GPU/ROCm/CUDA GEREKTİRMEZ
# =============================================================================
# NEDEN: experiments/growth_surrogate/.../metrics.py ve onun testleri kasıtlı
# olarak evolutionai/torch import ETMEZ ("PURE lane" — bkz. dosyanın kendi
# docstring'i). Bu script SADECE o testleri (ve benzer saf-Python deneyleri)
# çalıştırmak için gereken minimum ortamı kurar: bir venv + pytest + numpy.
#
# BU SCRIPT GPU EĞİTİM ORTAMINI KURMAZ. Gerçek GPU/CUDA/mamba-ssm ortamı için
# ayrı ve çok daha ağır bir adım var: scripts/setup_mamba_env.sh (nvcc, gcc-15,
# sistem torch 2.12 miras alma vb. ön koşullar ister). Onu şimdi ÇALIŞTIRMA —
# yalnız pipeline'ın test-gate'i için bu yeterli.
#
# Sürüm sabitlemiyoruz (kullanıcı isteği): pip mevcut en güncel uyumlu sürümü
# kurar. Proje kendi sürüm aralıklarını pyproject.toml/requirements.txt'de
# zaten tanımlıyor; burada onlara ek bir sabitleme YAPMIYORUZ.
# =============================================================================
set -euo pipefail

PURE_VENV="${PURE_VENV:-$HOME/.venvs/evolutionai-pure}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo ">>> Python sürümü: $(python3 --version)"

# --- (opsiyonel, atlanabilir) derleme araçları -----------------------------
# numpy gibi paketler için PyPI'de hazır wheel yoksa (çok yeni bir Python
# sürümünde olabilir) kaynaktan derleme gerekebilir. base-devel yoksa ve
# sudo şifresi girmek istemiyorsan bu adımı Ctrl+C ile atla; pip önce wheel
# dener, yalnız wheel bulunamazsa buna ihtiyaç duyar.
if command -v pacman >/dev/null 2>&1; then
  if ! pacman -Qq base-devel >/dev/null 2>&1; then
    echo ">>> base-devel kurulu değil. Derleme gerekirse pip başarısız olabilir."
    echo ">>> Kurmak için (opsiyonel, sudo ister):"
    echo "        sudo pacman -S --needed base-devel"
    echo ">>> Devam ediliyor (bu adım atlandı)..."
  fi
fi

# --- venv --------------------------------------------------------------
echo ">>> venv oluşturuluyor: $PURE_VENV"
python3 -m venv "$PURE_VENV"
# shellcheck disable=SC1091
source "$PURE_VENV/bin/activate"

python -m pip install --upgrade pip

echo ">>> test araçları + numpy kuruluyor (sürüm sabitlenmedi)..."
python -m pip install pytest pytest-cov hypothesis numpy

# --- doğrulama -----------------------------------------------------------
echo ">>> doğrulama: metrics.py pure-lane import ediliyor..."
PYTHONPATH="$REPO_ROOT/experiments/growth_surrogate/2026-07-06-probe-discrimination/code" \
  python -c "import metrics; print('metrics.py OK, RuleThresholds version:', metrics.RuleThresholds().version)"

echo ">>> BİTTİ."
echo ">>> Kullanım:      source $PURE_VENV/bin/activate"
echo ">>> Test komutu:   $PURE_VENV/bin/python -m pytest experiments/growth_surrogate/2026-07-06-probe-discrimination/code/test_metrics.py -q"
