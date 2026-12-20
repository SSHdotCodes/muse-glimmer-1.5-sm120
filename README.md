# Meta Muse Glimmer 1.5 (30B NVFP4 QAD + DFlash-2) on RTX PRO 6000 Blackwell (SM120)

Reproducible **Wave 11** optimization patches, custom SM120 NVFP4 KV-pool Triton kernels, adaptive DFlash-2 verification, launch scripts, and benchmark harness for serving **Meta Muse Glimmer 1.5 30B NVFP4 QAD + DFlash-2** on a single **NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, SM120)** with **15.14M global KV tokens (`28.9× 512K`)**.

> **No model weights are included.** This repo contains only patches, SM120 helper modules, scripts, and benchmark results targeting upstream `sglang` and `flashinfer`.

## Verified Hardware & Software Stack
| Component | Version |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`97,887 MiB`, SM120) |
| Driver / CUDA | `620.70.06` / CUDA `13.4` (`V13.4.92`) |
| PyTorch / Triton / FlashInfer | `2.15.0+cu134` / `3.9.0` / `0.7.7` |
| Upstream `sglang` | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) @ `fcc3f24381f6f06248407e41632f60152d7730e5` |

## Why NVFP4 Global KV Is QAT-Native Here
Per the model's `qat_quantization_spec.json` (`"qat_recipe_name": "NVFP4w / NVFP4-MLP-a / NVFP4-unit-global-KV"`), Meta QAT-trained the 13 global NoPE layers (`3, 7, 11, ..., 51`) specifically for **unit-global-scale (`1.0`) NVFP4 KV** (`fp4_e2m1`, `block_size=16`, `fp8_e4m3fn` scales clamped `[2^-9, 448.0]`), while the 39 sliding-window layers (`window=2047`) stay **BF16**. At `288 B/tok/layer` (`3,744 B/tok`), that is `1.78×` smaller than FP8 and `3.56×` smaller than BF16.

## Verified Results (`Wave 7A` → `Wave 11`)
Tested with `mem_fraction_static=0.905`, `swa_full_tokens_ratio=0.009`, `chunked_prefill_size=8192`, `max_running_requests=64`, `DFlash-2` adaptive `2:16,16:8,64:4`.

| Metric | `Wave 7A` (FP8 KV) | `Wave 8K` (NVFP4 KV) | `Wave 10` | **`Wave 11` (final)** |
| --- | ---: | ---: | ---: | ---: |
| **Global / SWA KV pool** | `8,724,352` / `139,584` | `15,139,712` / `136,256` | `15,139,712` / `136,256` | **`15,139,712` / `136,256` (`28.9× 512K`)** |
| **Avail VRAM at init** | `2.58 GB` | `1.71 GB` | `1.97 GB` | **`2.00 GB`** |
| **Prefill `64K` / `128K`** | `11,445` / `9,087` | `13,076` / `11,535` | `13,742` / `12,349` | **`13,788` / `12,382 tok/s`** |
| **Prefill `256K` / `557K`** | — / — | `9,401` / `6,884` (`80.89s`) | `10,275` / `7,659` (`72.68s`) | **`10,295` / `7,680 tok/s` (`72.49s`)** |
| **`c=1` `effort=low` / `high`** | `323.5` / — | `453.5` / `331.7` | `553.9` (`580.5` w10c) / `367.9` | `422.9` / `342.7 tok/s`* |
| **`c=1` code `T0 low` / `T1 high`** | `251.5` / — | `373.4` / `176.0` | `293.5` / `157.6` | `272.9` / `169.7 tok/s`* |
| **`c=64` wall / steady-state** | `3,983.6` / — | `5,129.7` / `5,229.5` | `4,976.7` / `5,493.0` | `4,806.0` / **`5,877.2 tok/s`** |
| **vs BF16-KV reference** | `mean 0.01362` / `max 0.27412` | `25.37%`, `0.02363` / `0.48138` | `31.01%`, `0.02549` / `0.48789` | `29.40%`, **`0.01768`** / `0.65989` |
| **Capabilities** | — | 5/5 needles, tools `0.20s`, 4K `1.02s` | 5/5 needles, tools `0.25s`, 4K `1.03s` | **5/5 needles, tools `0.25s`, vision `0.23s`, 4K `1.02s`** |

\*`c=1` throughput tracks `accept_len` on the benchmark prompt; `Wave 11` has the lowest `mean_abs_lp_diff` (`0.01768`), fastest long-context prefill (`72.49s` at `557K`), highest `c=64` steady-state (`5,877.2 tok/s`), and largest init VRAM headroom (`2.00 GB`) of any NVFP4-KV run.

### `sm120_nvfp4_kv.py` Decode Kernel Bandwidth (`sl=524,288`, `288 B/tok/layer`)
- `qlen=1`: Triton **V3** **`106.0 µs` (`1,425 GB/s`)** vs V2 `129.4 µs`
- `qlen=2`: Triton **V3** **`125.4 µs` (`1,204 GB/s`)** vs V2 `177.3 µs`
- `qlen=4 / 8 / 16`: Triton **V2** **`181.5 / 318.0 / 615.5 µs`** (vs V1 `303.8 / 442.0 / 918.8 µs`, **`1.4–1.7×` faster**)

## What's Inside
- **`patches/sglang-sm120.patch`** — unified diff against `fcc3f24381f6f06248407e41632f60152d7730e5` covering:
  - `HYBRID_NVFP4_V2` dispatch (`cute-dsl`/`b12x`/`cudnn` tuned per `M` for `down_proj` and `gate_up_proj`), `Dense SiLU+FP4`, `Fused QKV+Gate`, `DRAFT_NVFP4`, `LM_HEAD_NVFP4`
  - `SGLANG_SM120_FUSE_DRAFT_QUANT_SCALES=1` (fuses `amax` + `x_gs` + `alpha` across ~27 draft/lm_head linears/step)
  - `SGLANG_SM120_QKNORM_ROPE_FUSE=1` (in-place weightless RMSNorm + BF16 round + GPT-J RoPE on 39 SWA layers, IEEE `div_rn`/`sqrt_rn`)
  - `SGLANG_SM120_SANDWICH_NORM=1` + `SGLANG_SM120_FUSED_RMSNORM_FP4_BF16=1` (4-in-1 `post_attn_norm + residual + post_attention_layernorm + BF16 round + NVFP4 128×4 swizzled quant`)
  - `SGLANG_SM120_GLOBAL_NVFP4_PREFILL_FAST=1`, `V2=1` (hoisted Q quant, `nvfp4_attn` on causal self-chunk, `PBM=0`, fused Triton HND→NHD + `lse*log2e` merge kernel, preallocated scratch, `CORR_BF16=1`)
  - `SGLANG_SM120_NVFP4_DIRECT_GATHER=1` (bit-exact `k/ks/v/vs_match=1.000000`, `corr_max=0.00000`, `cos_o=0.9999999` vs FlashInfer `quantize_qkv`)
  - `SGLANG_SM120_SWA_SPLIT_PREFILL=1` (runs paged SWA + custom mask + merge only on `q[:2047]`, skipping 75% masked-out tokens of each `8192` chunk)
  - `SGLANG_SM120_AUX_ADAPTIVE_WIDTH=1` + `SGLANG_SM120_SPARSE_DRAFT_PROBS=1` (`-207 MiB` VRAM, halved `reject_sampling` HBM reads) + latent greedy `bs >= 3` bug fix in `dflash_worker_v2.py`
- **`patches/flashinfer-sm12x-cute-tilek256.patch`** — env-gated `SGLANG_SM120_CUTE_TILEK256=1` unlocking SM120-legal `tile_k=256` / `extra_mainloop_stage` / `register_redistribution` tactics with isolated autotuner cache `VERSION`
- **`files/sm120_nvfp4_kv.py`** — Meta QAT NVFP4 global KV pool, aliased prefill/decode workspace, Triton pre-warm (`_init_kv_copy_and_warmup`), direct gather/transpose/`qm@K^T` kernels, and `V1`/`V2`/`V3`/`HYBRID` decode kernels
- **`files/sm120_adaptive_dflash.py`** — adaptive verify width (`2:16,16:8,64:4`)
- **`files/sm120_nvfp4_decode.cu`** — optional experimental CUDA C++ decode kernel (compiles cleanly with `0` spills; off by default because Triton V3/V2 beat it)
- **`scripts/apply.sh`**, **`scripts/run.sh`**, **`systemd/muse-glimmer-1.5-nvfp4-sglang.service.template`**, **`bench_glimmer.py`**

## Quick Start
```bash
# 1. Clone pinned upstream SGLang (with venv containing PyTorch 2.15+cu134 / Triton 3.9 / FlashInfer 0.7.7)
git clone https://github.com/sgl-project/sglang.git /path/to/sglang
git -C /path/to/sglang checkout fcc3f24381f6f06248407e41632f60152d7730e5

# 2. Apply SGLang + optional FlashInfer tile_k=256 patches
./scripts/apply.sh /path/to/sglang /path/to/venv/lib/python3.12/site-packages

# 3. Install SGLang editable into your venv if not already installed
/path/to/venv/bin/pip install --no-build-isolation --no-deps -e /path/to/sglang/python

# 4. Run the server (loopback 127.0.0.1:30069)
MODEL_DIR=/path/to/muse-glimmer-1.5-30b-nvfp4 \
DRAFT_DIR=/path/to/muse-glimmer-1.5-30b-nvfp4-dflash2 \
VENV_DIR=/path/to/venv \
./scripts/run.sh

# 5. Benchmark (in another terminal)
/path/to/venv/bin/python bench_glimmer.py --conc 4,8,16,32,64 --prefill 16,64,128,256,512
```

## Tested & Rejected
- `SGLANG_SM120_FUSED_RMSNORM_FP4=1` (FlashInfer): skipped BF16 round-trip + `fastmath=True` (`max_abs_lp_diff` `0.27→0.47`); replaced by lossless `SGLANG_SM120_FUSED_RMSNORM_FP4_BF16=1`.
- `SGLANG_SM120_TARGET_W4A16_NVFP4=1`: slower `c=1`/mid-concurrency, worse `lp_diff`, OOM risk at `16K` prefill.
- `SGLANG_SM120_SWA_FA4=1`: slightly slower prefill and higher `max_abs_lp_diff` (`0.66020`).
- Fixed DFlash `N=16`: OOM at `mem=0.92`, `-30%` at `c=32`.
- `chunked_prefill_size=16384` + `PREF_CHUNK=65536`: slower across every prefill bucket than `8192` / `32768`.
- `ADAPT_MAP=4:16,16:8,64:4`: `-13.7%` at `c=4` vs `2:16,16:8,64:4`.
- `SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=1`, `FI_HOST_INDPTR=1`, `FI_HOST_PLAN=1`: slower across `c=1..64`.
- `SGLANG_SM120_NVFP4_DECODE_CUDA=1`: compiled cleanly with `0` spills, but slower than Triton V3 (`qlen<=2`) and V2 (`qlen>=4`).
- `flashinfer.cake_fmha_super_nvfp4`: uses SM100-only `tcgen05` instructions.
- `flashinfer.experimental.nvfp4_attention` (`cake_nvfp4_attention`): `.cu` source not shipped in FlashInfer `0.7.7` wheel.

## License
Original scripts and helper files are released under Apache-2.0 to match upstream SGLang / FlashInfer. Patches apply to upstream repositories under their respective licenses.
