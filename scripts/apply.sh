#!/usr/bin/env bash
set -euo pipefail

# Apply Meta Muse Glimmer 1.5 SM120 optimizations onto a clean SGLang checkout
# and optionally patch FlashInfer's sm12x_cute/policy.py for SM120 tile_k=256 tactics.
#
# Usage:
#   ./scripts/apply.sh /path/to/sglang [/path/to/venv/lib/python3.12/site-packages]
#
# Expected upstream commit:
#   https://github.com/sgl-project/sglang.git
#   fcc3f24381f6f06248407e41632f60152d7730e5

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SGLANG_DIR="${1:?Usage: $0 /path/to/sglang [site-packages]}"
SITE_PKGS="${2:-}"

EXPECTED_COMMIT="fcc3f24381f6f06248407e41632f60152d7730e5"
ACTUAL_COMMIT="$(git -C "$SGLANG_DIR" rev-parse HEAD)"
if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
  echo "WARNING: sglang HEAD is $ACTUAL_COMMIT (tested against $EXPECTED_COMMIT)" >&2
fi

echo "==> Applying sglang-sm120.patch..."
git -C "$SGLANG_DIR" apply --check "$REPO_ROOT/patches/sglang-sm120.patch"
git -C "$SGLANG_DIR" apply "$REPO_ROOT/patches/sglang-sm120.patch"

echo "==> Copying new SM120 modules..."
cp "$REPO_ROOT/files/sm120_nvfp4_kv.py" \
   "$SGLANG_DIR/python/sglang/srt/layers/attention/sm120_nvfp4_kv.py"
cp "$REPO_ROOT/files/sm120_nvfp4_decode.cu" \
   "$SGLANG_DIR/python/sglang/srt/layers/attention/sm120_nvfp4_decode.cu"
cp "$REPO_ROOT/files/sm120_adaptive_dflash.py" \
   "$SGLANG_DIR/python/sglang/srt/speculative/sm120_adaptive_dflash.py"

if [[ -n "$SITE_PKGS" ]]; then
  POL="$SITE_PKGS/flashinfer/gemm/kernels/sm12x_cute/policy.py"
  if [[ -f "$POL" ]]; then
    echo "==> Patching FlashInfer sm12x_cute/policy.py (SGLANG_SM120_CUTE_TILEK256=1)..."
    cp -a "$POL" "$POL.bak"
    # Unlink hardlinks before patching in place if uv/pip hardlinked site-packages
    cp "$POL" "$POL.tmp" && mv -f "$POL.tmp" "$POL"
    patch -p1 -d "$SITE_PKGS" < "$REPO_ROOT/patches/flashinfer-sm12x-cute-tilek256.patch"
  else
    echo "WARNING: $POL not found; skipping FlashInfer tile_k=256 patch" >&2
  fi
fi

echo "==> Done! Next step:"
echo "  MODEL_DIR=/path/to/muse-glimmer-1.5-30b-nvfp4 \\"
echo "  DRAFT_DIR=/path/to/muse-glimmer-1.5-30b-nvfp4-dflash2 \\"
echo "  ./scripts/run.sh"
