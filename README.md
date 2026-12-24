# R9700 Dual-AI Appliance (`gfx1201` / RDNA 4)

Reproducible C++/HIP `llama.cpp` kernel patches, hardware ceiling microbenchmark, launch scripts, and zero-dependency FIFO GPU hot-swap proxy for running **two deeply optimized open-weight models (three profiles)** on a single **$1,299 AMD Radeon AI PRO R9700 (32 GB GDDR6)** + 120 GB DDR5 host.

* **Default Daily Coder (`glimmer15`):** `Muse Glimmer 1.5 30B` (`17.9 GB`, 256K lossless `F16` KV + DFlash-2 + Vision) — **`220.0 tok/s`** coding decode, **`1,298–1,356 tok/s`** prefill, **3.6 s hot-swap**.
* **Reversible Uncensored Mode (`glimmer15-uncensored`):** Same `17.9 GB` weights + **`1.36 MB`** orthogonal refusal-direction vector (`LLAMA_CVEC_ORTHO=1`, `KL=0.016`) — **`219.5 tok/s`** (`+0.10 ms/round` overhead), **3.6 s hot-swap**.
* **95B Reasoning Heavyweight (`mistral5`):** `Mistral 5 Nano 95B-A7B` (`51.7 GB` MoE via `23.4 GiB` HIP in-graph VRAM cache + DDR5) — **`41.5 tok/s` cold median / `50.5 tok/s` warm**, **`1,162.6 tok/s`** prefill @ 20K, **37.2 s hot-swap**.

---

## Measured R9700 Hardware Ceilings (`bench/hw_bench.cpp`)

Never trust spec sheets — measure your card first:

```bash
hipcc -O3 --offload-arch=gfx1201 -lhipblas bench/hw_bench.cpp -o hw_bench
./hw_bench
```

Measured on **AMD Radeon AI PRO R9700 (`gfx1201`, ROCm 10.2.0)**:
* **512 MiB GDDR6 read bandwidth (median):** **`630.0 GB/s`** (`98.4%` of 640 GB/s spec; `552.6 GB/s` R+W copy)
* **Sustained `8192³` GEMM compute (median):** **`100.4 TFLOPS` BF16 / `100.1 TFLOPS` FP16** (`123.5 TFLOPS` BF16 @ `4096³`)

---

## Measured Results (Waves 1–5)

| Profile | Model Size | Short Decode | Long-Context | Prefill | Context & KV | Hot-Swap |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **`glimmer15`** | `17.9 GB` (`24.8 GB` peak VRAM) | **`220.0 tok/s`** code / `111.6` cold `temp=1` med (`41.7 ms/rnd`) | `116.4 tok/s` @ 120K · `99.0` @ 32.5K needle PASS | **`1,298–1,356 tok/s`** (`1,231` @ 32.5K) | `256K` 100% lossless `F16` KV + Vision | `3.6 s` |
| **`glimmer15-uncensored`** | Same weights + `1.36 MB` ortho vector | **`219.5 tok/s`** (`42.18 ms/rnd`, `+0.10 ms` vs stock) | Parity w/ `glimmer15` | `1,324.7 tok/s` @ 4K (`0%` drop) | `256K` lossless `F16` KV + `h ← h - dot(h,v̂)·v̂` (`1..51`) | `3.6 s` |
| **`mistral5`** | `51.7 GB` (`23.4 GiB` VRAM cache + DDR5) | **`41.5 tok/s`** cold med / **`50.5 tok/s`** warm (`49.65 ms/rnd`, `k=2`) | `47.8 tok/s` @ 20K needle PASS | **`1,162.6 tok/s`** @ 20K / `1,030` @ 32K | `128K` `Q8_0` KV + lossless `F16` top-2048 indexer | `37.2 s` |

### Bonus Live Comparison: Zero-ROCm CUDA-on-AMD (`cleett/amda 261222.157`) on R9700

Unmodified official NVIDIA CUDA `llama.cpp b13683` (`libggml-cuda.so`, zero `/opt/rocm`) ran coherently on `Muse-Glimmer-1.5-30B-INT4-Q4_K` with `0` KFD faults (`22` CUDA graphs reused):
* `tg32` (`M=1`): `28.02 tok/s` (`80%` of native ROCm `35.17`)
* `pp512`: `1,002.7 tok/s` (`~76%` of native ROCm)
* `pp16` (DFlash-2 verify): `69.06 tok/s` vs **native ROCm Wave 5 `482.7 tok/s` (`7.0×` faster)** because `sm_89` `cp.async`/`mma.sync` few-row kernels are still PTX-emulated on `gfx1201`.

---

## Repository Layout

```text
├── patches/
│   ├── glimmer15/
│   │   ├── 0001-local-add-env-gated-LLAMA_CVEC_ORTHO-orthogonal-cont.patch
│   │   ├── 0002-local-RDNA4-direct-load-Q4_K-Q5_K-Q6_K-in-mmq_few_wm.patch
│   │   ├── 0003-local-RDNA4-mul_mat_q_few_wmma-nwarps-16-17.4-cumula.patch
│   │   └── 0004-local-RDNA4-128-bit-int4-y.qs-packing-in-quantize_mm.patch
│   └── mistral5/
│       ├── 0000-hip-enable-in-graph-MoE-cache-on-gfx1201-32-fill-blo.patch
│       ├── 0001-local-add-LLAMA_MOE_CACHE_SINGLE_PASS-and-GGML_RDNA4.patch
│       ├── 0002-wave4-prefill-GDDR6-cache-sync-shared-MoE-Q8_1-scrat.patch
│       └── 0003-local-port-RDNA4-mmq_few_wmma-direct-load-nwarps-16-.patch
├── proxy/
│   └── gpu-hotswap-proxy.py      # Zero-dependency asyncio FIFO queue + auto hot-swap + 2s SSE keepalive
├── scripts/
│   ├── run-glimmer15.sh          # Launch Muse Glimmer 1.5 (set GLIMMER15_UNCENSORED=1 for ortho CVEC)
│   └── run-mistral5.sh           # Launch Mistral 5 Nano 95B with Wave 4+5 switches and k=2 MTP
└── bench/
    └── hw_bench.cpp              # RDNA 4 real GDDR6 read/copy bandwidth & BF16/FP16 GEMM benchmark
```

---

## What Each Patch Does (All Verified `418/418 test-backend-ops` + `25/25 test-moe-cache-ops`)

### `patches/glimmer15/` (applied over `llama.cpp` master + PRs `#35153`, `#35154`, `#35190`, `#33992`, `#35195`, `#35191`, `#35189`)
1. **`0001` (`LLAMA_CVEC_ORTHO=1`):** Env-gated exact orthogonal refusal-direction projection (`h ← h - scale · dot(h, v̂) · v̂`, layers `1..51`). Unit-normalizes vectors on load; default OFF so stock `glimmer15` is 100% untouched.
2. **`0002` (RDNA 4 direct-load `Q4_K`/`Q5_K`/`Q6_K`):** Eliminates **`224× v_cndmask_b32`** per 256-value block caused by runtime `b + i0` array indexing on RDNA 4 (`MMQ_FEW_WMMA_NE == 2`), halving per-lane `qs` loads (`1,210 → 884` ISA lines, **`+9.2%`** across `M=4..16`).
3. **`0003` (`MMQ_FEW_WMMA_NWARPS = 16`):** 16 warps per WGP stream 16 consecutive `144 B` blocks (`2,304 B` = 18 exact 128 B cachelines, **`+17.2%`** cumulative).
4. **`0004` (128-bit `int4` `y.qs` packing):** Packs RDNA 4 activation fragments in `quantize_mmq_few_wmma` so `mmq_few_wmma_load_y` issues `8× global_load_b128` instead of `16× global_load_b64` (`pp16: 406.3 → 482.7 tok/s`, **`+18.8%`** cumulative, **`534 GB/s` effective**).

### `patches/mistral5/` (applied over `llama.cpp` HIP MoE cache branch + PRs `#35025`, `#35190`, `#35176`, `#35124`)
0. **`0000` (HIP in-graph MoE cache on `gfx1201` + `CUDA_CACHE_FILL_BLOCKS=32`):** Lifts PCIe 5.0 x16 expert fill from `10.45 → 46.17 GiB/s` (**4.4×**).
1. **`0001` (`GGML_RDNA4_Q6K_MIN_COLS=4`):** Aligns RDNA 4 `Q6_K` few-column WMMA crossover with 4-token verification (`+5.6%`).
2. **`0002` (Wave 4 HIP/precision bundle):** Shared `quantize_row_q8_1` scratch across two-pass MoE (`+3.1%`), 4 rows/block MXFP4 MoE MMVQ (`+3.6%` @ 20K), lossless `F16` top-2048 sparse indexer KV (`+4.2%`), and pre-prefill LRU sync (`+3.6%`).
3. **`0003` (Wave 5 RDNA 4 `mmq_few_wmma` port):** Ports patches `0002–0004` above for `Q6_K` (`+3.7%`), paired with **`--spec-draft-n-max 2`** (`+15.1%` cold median: `36.05 → 41.48 tok/s`).

---

## Rejected Experiments (Save Yourself the Re-Runs)

Every item below lost in deterministic `temp=0` benchmarks on R9700 (`gfx1201`):
* **Row-split `mul_mat_q_few_wmma`** (0 LDS, 0 sync): `-10.7%` (`443.5 → 396.2 tok/s`) — cutting concurrent waves exposed GDDR6 latency.
* **Tree reduction for `nwarps=16/32`:** `8× __syncthreads()` lost `0.76 ms` vs single-barrier linear reduction.
* **Quantized KV (`q4_1`, `q8_0`, `f8_e4m3`) on Glimmer 1.5:** `-24.8%` to `-41.5%` slower than lossless `F16` KV on RDNA 4 (even at 120K).
* **`--backend-sampling` + `--spec-draft-p-min 0.35` on `mistral5`:** `+2.9 ms/round` regression from variable-shape HIP graph breaks; `GGML_RDNA4_Q6K_MIN_COLS=3` at `k=2` lost `+0.92 ms/round`.
* **Draft LM head pruning on `mistral5`:** Theoretical ceiling `<6.6%` at `k=2`, and a `<64K` Tekken prefix drops 18% of Czech tokens.
* **Pinning MTP `blk.40` to VRAM (`-3.0 tok/s`)**, **global single-pass MoE (`27.2 tok/s` post-prefill stall)**, and **`GGML_CUDA_GRAPH_CHUNK_SIZE=1024 + GPU_MAX_HW_QUEUES=8` (`44.9 → 13.2 tok/s`)**.

---

## Build Flags (ROCm 10.2.0 / `gfx1201`)

```bash
cmake -B build \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1201 \
  -DGGML_HIP_GRAPHS=ON \
  -DGGML_HIP_NO_VMM=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-bench test-backend-ops -j16
```

## License

MIT — see [LICENSE](LICENSE). Upstream `llama.cpp` is MIT; model weights follow their respective licenses (`Muse Glimmer 1.5 30B`: Apache 2.0; `Mistral 5 Nano 95B-A7B`: Mistral preview license).
