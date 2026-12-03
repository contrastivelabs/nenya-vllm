# Changelog

## 1.0.0

Changes since version 0.1, the first public version (the base model on vLLM 0.33.0).

- **Nenya 1.** The plugin serves the post-trained model with its chat format and tool calls. Through this plugin
  Nenya 1 reproduces its training evals (see [Accuracy with Nenya 1](README.md#accuracy-with-nenya-1)).
- **Faster on server CPUs.** In 0.1 vLLM's own CPU work per step was the limit on server-class CPUs. 1.0 cuts it
  (4 cache groups instead of 18, fewer host operations per step), picks prefill kernels by batch shape, keeps the
  fused decode kernels up to 56 and 80 sequences, and writes the recurrent state every 4th step. Decode, greedy,
  512-token prompts, 256 new tokens per request, RTX 5090, tokens per second:

  | Streams | 2 × EPYC 7B12: 0.1 | 1.0 | Ryzen 7 7800X3D: 0.1 | 1.0 |
  |---|---|---|---|---|
  | 1 | 353 | **642** | 602 | 621 |
  | 8 | 2,317 | **3,348** | 3,179 | 3,406 |
  | 32 | 6,223 | **7,685** | 7,625 | 7,595 |
  | 64 | 8,538 | **11,442** | 9,837 | **11,238** |
  | 128 | 10,334 | **16,341** | 13,796 | **15,727** |
  | 256 | 11,571 | **21,147** | 16,932 | **20,299** |

  Served over HTTP on the EPYC machine (closed loop): 291 → 500 tok/s at 1 client, 4,306 → 7,393 at 64, 5,158 →
  10,001 at 256. A fast desktop CPU was already at the GPU's limit up to 32 streams, so it gains only above that.
- **A race fixed.** In 0.1 the fused mHC kernel could read scratch memory another program had overwritten. On GPUs
  that can't run all of its programs at once (an RTX 5060 Ti, an RTX 5070) it gave wrong mixing coefficients in 0.3–5%
  of launches from 64 simultaneous sequences. 1.0 gives the kernel its own scratch row; the kernel tests now repeat
  the launch enough to catch it.
- **The call guard** for tool requests ([README](README.md#quickstart)).
- **`pip install nenya-vllm`** and the `nenya-vllm` command.
- Numerics are unchanged: outputs match the fp32 model as closely as 0.1's did.
