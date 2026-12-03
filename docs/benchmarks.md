# Benchmarks

The [README](../README.md#benchmarks) has the short version. This page has every table, the setup, and how to run the
benchmarks yourself.

- [Generation speed with version 1.0](#generation-speed-with-version-10): decoding and serving on two machines
- [Accuracy with Nenya 1](#accuracy-with-nenya-1): what training recorded against what the plugin gives
- [vLLM benchmarks](#vllm-benchmarks): version 0.1 against Qwen3-0.6B and Qwen3.5-2B, speed and accuracy
- [How to run the benchmarks](#how-to-run-the-benchmarks)

## Generation speed with version 1.0

Two rented machines, each with one RTX 5090 (capped by its host at 550 W on the server and at 500 W on the desktop):
a server with two EPYC 7B12 CPUs (2.25 GHz) and a desktop with a Ryzen 7 7800X3D. vLLM 0.33.0, bf16 weights, the
base model. Measured on 2026-11-30. The README's table is the server column.

**Decoding.** Greedy, 512-token prompts, 256 new tokens per request. Output tokens per second of the generation
steps:

| Streams | Server (2 × EPYC 7B12) | Desktop (Ryzen 7 7800X3D) |
|---|---|---|
| 1 | 642 | 621 |
| 4 | 1,711 | 1,727 |
| 8 | 3,348 | 3,406 |
| 16 | 4,945 | 4,865 |
| 32 | 7,685 | 7,595 |
| 64 | 11,442 | 11,238 |
| 128 | 16,341 | 15,727 |
| 256 | 21,147 | 20,299 |

**Served over HTTP.** `vllm serve`, driven by `vllm bench serve`: 1,024-token prompts, 256 output tokens. Output
tokens per second, and the mean time to first token:

| Requests at once | Server (2 × EPYC 7B12) | Desktop (Ryzen 7 7800X3D) |
|---|---|---|
| 1 | 500 tok/s, 74 ms | 570 tok/s, 33 ms |
| 16 | 3,844 tok/s, 240 ms | 4,045 tok/s, 158 ms |
| 64 | 7,393 tok/s, 527 ms | 7,481 tok/s, 358 ms |
| 256 | 10,001 tok/s, 1,677 ms | 10,536 tok/s, 963 ms |

The 256 row starts with 256 prompts arriving at once, and half of all its requests belong to that burst: their wait
dominates the time to first token there. Version 0.1 on the same two machines is in
[the changelog](../CHANGELOG.md).

## Accuracy with Nenya 1

Nenya 1 served by this plugin gives what training recorded for the same weights. Measured on the released files, on
an RTX 5060 Ti (BFCL, the 13 × 300 UncheatableEval) and an RTX 5070 (the other two rows):

| Check | Recorded in training | Through this plugin |
|---|---|---|
| BFCL v4, 13 single-turn categories, 3,641 entries (mean of the categories, %) | 75.43 | 75.26 |
| UncheatableEval 2026-07, 13 English categories × 300 documents (bits per byte) | 0.6918 | 0.6918 |
| UncheatableEval 2026-07, 13 English categories × 500 documents (bits per byte) | 0.6896 | 0.6896 |
| 11 lm-eval tasks (mean, %) | 57.00 | 57.03 |

- **BFCL.** 2,732 entries right against 2,728 in training's run; 98.3% of the entries score the same in both runs, and
  no category differs by more than 3 entries. Two runs of one checkpoint differ on about 1.5% of entries, in both
  directions (other runs of these weights gave 75.18, 75.39 and 75.66).
- **UncheatableEval.** The training code itself scores 0.69178 on the 13 × 300 set; through the plugin it is 0.6918,
  and no category differs by more than 0.001. Through transformers the same files give 0.69179.
- `pytest -q tests/test_kernels.py` checks each fused kernel against its PyTorch or fp64 reference on your GPU.

## vLLM benchmarks

Nenya-2.5B-A0.5B on this plugin, against Qwen3-0.6B and Qwen3.5-2B on vLLM's own implementations. All three models ran
on one machine, back to back, with the same settings. These charts and tables were measured with version 0.1 on the
base model, on a fast desktop CPU; what 1.0 changes is in [the changelog](../CHANGELOG.md).

#### Setup

| | |
|---|---|
| GPU | 1 × NVIDIA GeForce RTX 5090 (32 GB), power-limited to 400 W by the host (stock limit 575 W) |
| Host | AMD Ryzen 9 9950X3D (vast.ai) |
| Software | Python 3.12, vLLM 0.33.0, torch 2.14.0+cu130 (CUDA 13.0 wheels), flash-linear-attention 0.5.2, transformers 5.22.2 |
| Models | `contrastivelabs/Nenya-2.5B-A0.5B-Base` @ `8b7bb965`, `Qwen/Qwen3-0.6B-Base` @ `da87bfb6`, `Qwen/Qwen3.5-2B-Base` @ `b1485b2f` (vision encoder off) |
| Settings, every model | bf16; `max_model_len` 16,384; `gpu_memory_utilization` 0.85; up to 256 sequences offline; step budget (`max_num_batched_tokens`) 16,384 offline, 8,192 online; greedy, `ignore_eos`; each model's default compilation and CUDA graphs |
| Prefix caching | off offline; vLLM's default (on) online |
| Runs | two rounds, models in alternating order; every number is the mean of the two runs. Throughput differs by at most 1.5% between runs. |
| Nenya engine | the plugin's defaults (no `NENYA_*` overrides): fused decode kernels, breakable CUDA graphs, no torch.compile; Triton and fla autotuning results kept on disk (`TRITON_CACHE_AUTOTUNING=1`, `FLA_CACHE_RESULTS=1`) |
| Not recorded | the NVIDIA driver version, the container image, and the host RAM and CPU cores given to the container. This repository's own check ran on driver 580.178.04 with the image `vastai/pytorch:cuda-13.0.3-auto`. |

To match the power limit on your own RTX 5090, cap it with `sudo nvidia-smi -pl 400`, where the host allows it.

**Offline workloads** (vLLM's `LLM` class, `benchmarks/compare_offline.py`). The prompts are windows of real text,
tokenized by each model's own tokenizer.

| Workload | What runs | Reported |
|---|---|---|
| Decode, one stream | one request: 256 new tokens after a 128 / 2K / 8K / 16K-token prompt | 256 / (time for 257 tokens − time for 1) |
| Decode, batch *B* | *B* requests of 512 prompt + 256 new tokens, *B* = 1 to 256 | generated tokens per second of decoding |
| Time to first token | one request, `max_tokens=1`, at 128 / 512 / 2K / 8K / 16K prompt tokens | median latency of at least 3 runs |
| Batched prefill | 64 × 2,048 and 16 × 8,192 prompt tokens at once, `max_tokens=1` | prompt tokens per second |
| Offline batch | 256 requests × (1,024 in, 256 out) at once | output tokens per second, prefill included |

**Online workloads** (`vllm serve`, driven by `vllm bench serve` on `/v1/completions`, `benchmarks/compare_serve.sh`).
Random-token prompts, greedy, `ignore_eos`, a closed loop at a fixed concurrency.

| Scenario | Prompt / output tokens | Concurrency | Requests |
|---|---|---|---|
| Chat | 1,024 / 256 | 1, 16, 64, 256 | 32, 128, 128, 512 |
| Long prompt | 8,192 / 256 | 1, 16 | 12, 64 |
| Shared prefixes | one of 4 shared 4,096-token prefixes + 256 tokens / 128 | 32 | 256 |

#### Speed

![Generation speed on one RTX 5090: where Nenya leads](../images/generation_speed.png)

![Where Nenya trails on one RTX 5090](../images/where_nenya_trails.png)

**Offline** (best of each row in bold; tok/s: higher is better, ms: lower is better)

| Workload | Nenya-2.5B-A0.5B | Qwen3-0.6B | Qwen3.5-2B |
|---|---|---|---|
| Decode, one stream, 128-token context (tok/s) | **632** | 618 | 322 |
| Decode, one stream, 2K context (tok/s) | **615** | 580 | 320 |
| Decode, one stream, 8K context (tok/s) | **579** | 426 | 316 |
| Decode, one stream, 16K context (tok/s) | **542** | 368 | 311 |
| Decode, batch 1 (tok/s) | **630** | 613 | 321 |
| Decode, batch 8 (tok/s) | 3,266 | **3,553** | 2,053 |
| Decode, batch 32 (tok/s) | 7,455 | **9,898** | 7,950 |
| Decode, batch 64 (tok/s) | 10,302 | **13,426** | 12,976 |
| Decode, batch 128 (tok/s) | 14,198 | 15,177 | **15,276** |
| Decode, batch 256 (tok/s) | **17,071** | 16,378 | 16,928 |
| Time to first token, 128-token prompt (ms) | 8.6 | **3.9** | 9.1 |
| Time to first token, 512-token prompt (ms) | 13.9 | **6.1** | 13.2 |
| Time to first token, 2K-token prompt (ms) | 27.9 | **18.0** | 40.2 |
| Time to first token, 8K-token prompt (ms) | 110 | **95.6** | 152 |
| Time to first token, 16K-token prompt (ms) | **232** | 264 | 321 |
| Batched prefill, 64 × 2K-token prompts (tok/s) | 82,136 | **138,163** | 57,024 |
| Batched prefill, 16 × 8K-token prompts (tok/s) | 76,194 | **88,680** | 53,272 |
| Offline batch, 256 × (1,024 in, 256 out), output (tok/s) | **8,801** | 7,136 | 7,377 |

**Online, output tokens per second**

| Scenario | Nenya-2.5B-A0.5B | Qwen3-0.6B | Qwen3.5-2B |
|---|---|---|---|
| Chat, 1,024 in / 256 out, 1 concurrent | **588** | 584 | 305 |
| Chat, 1,024 in / 256 out, 16 concurrent | 4,047 | **4,258** | 3,109 |
| Chat, 1,024 in / 256 out, 64 concurrent | 7,076 | 8,561 | **8,882** |
| Chat, 1,024 in / 256 out, 256 concurrent | **8,512** | 7,348 | 8,036 |
| Long prompt, 8,192 in / 256 out, 1 concurrent | **446** | 360 | 260 |
| Long prompt, 8,192 in / 256 out, 16 concurrent | **1,669** | 947 | 1,235 |
| Shared prefixes, 4 × 4,096 + 256 in / 128 out, 32 concurrent | **4,821** | 3,153 | 4,707 |

**Online, median time to first token (ms)**

| Scenario | Nenya-2.5B-A0.5B | Qwen3-0.6B | Qwen3.5-2B |
|---|---|---|---|
| Chat, 1,024 in / 256 out, 1 concurrent | 24.8 | **14.6** | 28.5 |
| Chat, 1,024 in / 256 out, 16 concurrent | 175 | **39.3** | 160 |
| Chat, 1,024 in / 256 out, 64 concurrent | 351 | **38.7** | 309 |
| Chat, 1,024 in / 256 out, 256 concurrent | **491** | 883 | 1,604 |
| Long prompt, 8,192 in / 256 out, 1 concurrent | 132 | **114** | 172 |
| Long prompt, 8,192 in / 256 out, 16 concurrent | 713 | **272** | 406 |
| Shared prefixes, 4 × 4,096 + 256 in / 128 out, 32 concurrent | 213 | **63.9** | 111 |

**Online, median time per output token after the first (ms)**

| Scenario | Nenya-2.5B-A0.5B | Qwen3-0.6B | Qwen3.5-2B |
|---|---|---|---|
| Chat, 1,024 in / 256 out, 1 concurrent | **1.6** | 1.7 | 3.1 |
| Chat, 1,024 in / 256 out, 16 concurrent | **3.3** | 3.6 | 4.5 |
| Chat, 1,024 in / 256 out, 64 concurrent | 7.7 | 7.2 | **6.0** |
| Chat, 1,024 in / 256 out, 256 concurrent | 27.6 | **27.1** | 27.2 |
| Long prompt, 8,192 in / 256 out, 1 concurrent | **1.7** | 2.3 | 3.2 |
| Long prompt, 8,192 in / 256 out, 16 concurrent | **7.5** | 16.3 | 12.4 |
| Shared prefixes, 4 × 4,096 + 256 in / 128 out, 32 concurrent | **4.8** | 9.6 | 5.7 |

- **Where Nenya leads:**
  - single-stream decode, at every context length;
  - long contexts: its decode speed drops 14% from a 128-token to a 16K context, against 40% for Qwen3-0.6B;
  - long prompts under load;
  - batch 256.
- **Where it trails:**
  - decode at batch 8 to 128 (at batch 64, 0.77× Qwen3-0.6B);
  - time to first token on short prompts (8.6 vs 3.9 ms at 128 tokens);
  - batched prefill of 2K-token prompts (0.59× Qwen3-0.6B).
- **Prefix caching in the online runs.** The online runs kept vLLM's default prefix caching. During the chat
  scenarios the server logged prefix-cache hit rates of up to 55% for Qwen3-0.6B and up to 31% for Qwen3.5-2B, and
  none for Nenya. Nenya's hybrid
  cache aligns to 1,280-token blocks, so a 1,024-token prompt never fills one. This flatters the Qwen models' chat
  time to first token. In a separate session on the same machine with `--no-enable-prefix-caching`, Nenya against
  Qwen3-0.6B gave:
  - 16 concurrent chats: 4,113 vs 4,156 output tok/s, median time to first token 200 vs 81 ms;
  - 64 concurrent chats: 7,157 vs 7,216 output tok/s, median time to first token 453 vs 217 ms.
- **Power limit.** The host caps the GPU at 400 W, so from batch 32 up every model runs power-limited. An uncapped
  RTX 5090 gives higher absolute numbers. Qwen3.5-2B reached 18,440 tok/s at batch 256 on an uncapped card, against
  16,928 here.

#### Accuracy

vLLM scores the same token sequences as reference outputs of the HF release code, in bf16 and in fp32 (the exact
model). Measured with this repository on an RTX 5090:

| Against the HF release in fp32 | Mean \|Δ log-prob\| | Top-1 agreement | Mean NLL Δ |
|---|---|---|---|
| This plugin, 16 sequences of 1,024 tokens | 0.0237 | 97.66% | +0.00035 |
| HF release in bf16, the same sequences | 0.0253 | 97.60% | +0.00068 |
| This plugin, 2 sequences of 16,000 tokens | 0.0216 | 98.39% | +0.00000 |
| HF release in bf16, the same sequences | 0.0230 | 98.41% | +0.00023 |

- The plugin is as close to the exact model as the HF release's own bf16 build.
- Through vLLM, the model card's 12-task lm-eval suite averages 58.26 (card: 58.28), and UncheatableEval's 13
  categories average 0.6928 bits per byte (card: 0.6925). These two come from an earlier validation of the same engine
  build; the table above is from this repository's own check.
- `pytest -q tests/test_kernels.py` checks each fused kernel against its PyTorch or fp64 reference (152 tests in
  version 0.1, where these numbers were measured).

## How to run the benchmarks

Everything runs on one Linux machine with an NVIDIA GPU. It was tested on an RTX 5090 with a CUDA 13 driver, using
the vast.ai image `vastai/pytorch:cuda-13.0.3-auto`. Compare models only on the same machine: the host CPU, the GPU's
power limit and its clocks move absolute numbers by more than the differences between models.

**1. Set up** (about 35 minutes on a fresh machine, most of it FlashInfer's one-time build of its fused-MoE kernels):

```bash
git clone https://github.com/contrastivelabs/nenya-vllm && cd nenya-vllm
WITH_QWEN=1 bash benchmarks/setup_box.sh > setup.log 2>&1      # ends with SETUP_DONE
source /root/vllm_env/bin/activate
```

`setup_box.sh` does five things:
- creates a virtual environment (`VENV`, default `/root/vllm_env`);
- installs vLLM 0.33.0 and this plugin;
- downloads the checkpoints into `MODELS_DIR` (default `/root/models`);
- patches Nenya's local copy once (`export-hf`);
- generates a few tokens to build the JIT kernels.

It installs CUDA 13 wheels by default, which Blackwell GPUs need. On other GPUs, set `TORCH_BACKEND=auto`. Without
`WITH_QWEN=1` it downloads Nenya only. `MAX_JOBS` (default 6) sets how many compiler jobs FlashInfer's build runs at
once; raise it on a machine with plenty of RAM.

**2. Run the comparison** (about 5 minutes per model and round on the machine above, so about 30 minutes for three
models × two rounds; 8–9 minutes per model and round on a slower host):

```bash
benchmarks/compare_models.sh 2>&1 | tee compare.log
python benchmarks/summarize.py          # the tables above, from results/
```

- `MODELS="nenya" ROUNDS=1 benchmarks/compare_models.sh` runs a subset.
- Each run writes `results/<model>_r<round>/`:
  - `offline.json` and `offline.log`;
  - `serve/<scenario>.json` and `.log`;
  - `serve/server.log`;
  - `serve/nvsmi.csv`: power and utilisation every 200 ms.
- `summarize.py` prints the offline and online tables, each value the mean of the rounds.

**3. One model, one part:**

```bash
python benchmarks/compare_offline.py --model /root/models/nenya-base --name nenya_test         # --quick: fewer sizes
bash benchmarks/compare_serve.sh /root/models/nenya-base nenya_test                            # starts vllm serve itself
python benchmarks/summarize.py
```

- `compare_offline.py`:
  - `--text FILE` changes the text the prompts are cut from;
  - `--extra '{...}'` passes extra `LLM(...)` arguments.
- `compare_serve.sh`:
  - takes extra `vllm serve` arguments after the name;
  - uses `PORT` (default 8000).

**4. Your own load** against a running server (`serve/serve.sh /root/models/nenya-base &`):

```bash
vllm bench serve --backend vllm --endpoint /v1/completions --port 8000 --model nenya \
    --tokenizer /root/models/nenya-base --trust-remote-code --dataset-name random \
    --random-input-len 1024 --random-output-len 256 --random-range-ratio 0 --ignore-eos --temperature 0 \
    --max-concurrency 64 --num-prompts 128
```

**5. Kernels.** These are microbenchmarks of single kernels, timed as CUDA-graph replays like vLLM's decode step:

```bash
python benchmarks/bench_kernels.py gemv     # or: chain, boundary, gemm, gemm_tune, gemm_split, boundary_bt, gdn_in,
                                            #     moe_in, gdn_varlen, moe_grouped
pytest -q tests/test_kernels.py             # every fused kernel against its PyTorch / fp64 reference
```

**Notes**
- The offline prompts are windows of `benchmarks/data/origin_of_species.txt`, an excerpt of Charles Darwin's *On
  the Origin of Species* (1859, public domain). The published runs cut
  their prompts from about 64K tokens of other English technical text and code, so a rerun reads different tokens.
- `compare_models.sh` keeps Triton's and fla's autotuning results on disk (`TRITON_CACHE_AUTOTUNING=1`,
  `FLA_CACHE_RESULTS=1`), so every run of a model uses the same kernel configurations. On a fresh machine the
  warm-up of the first run does the autotuning.
- `compare_serve.sh` serves every model with
  `vllm serve MODEL --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.85 --max-num-batched-tokens 8192`.
- Absolute numbers depend on the host CPU. A decode step is one CUDA-graph replay, and vLLM's own work per step
  (scheduling, cache bookkeeping, building the step's inputs) runs on the CPU. With version 0.1 on an RTX 5090 with a
  slower, busy host (AMD EPYC 7R12), this code reached 217 tok/s at one stream and 7,309 tok/s at batch 256, with
  the GPU at 40–55% SM utilisation; the Ryzen 9 9950X3D machine above reached 632 and 17,071. Version 1.0 removes
  most of that gap ([the changelog](../CHANGELOG.md)).
