# Serving

`nenya-vllm serve MODEL` starts the server ([Quickstart](../README.md#quickstart)). These are the notes behind it:
the `vllm serve` command it runs, the base model, your own fine-tune, and how the plugin is loaded.

- `nenya-vllm serve MODEL` takes a Hub id or a local folder and executes the `vllm serve` below. `nenya-vllm serve
  --help` lists its options; every option also reads an environment variable (`PORT`, `SERVED_MODEL_NAME`, ...), and
  arguments it doesn't know go to `vllm serve` unchanged.
  ```bash
  vllm serve contrastivelabs/Nenya-1 --served-model-name nenya \
      --chat-template "$(nenya-vllm chat-template)" \
      --enable-auto-tool-choice --tool-call-parser nenya --generation-config auto \
      --max-model-len 16384 --max-num-batched-tokens 8192 --host 0.0.0.0 --port 8000 \
      --middleware nenya_vllm.serving.NenyaServingMiddleware
  ```
  `--max-num-batched-tokens 8192` is important. vLLM's default 2048 for < 70 GB GPU has 2.5x throughput drop on
  RTX 5090.
- **Tool calls are greedy by default.** The middleware carries a call guard: a request with tools that sets no
  sampling is decoded greedily, one without `max_tokens` is capped at 2,048 tokens, and a non-streamed reply whose
  call block doesn't parse is generated once more. Chat without tools keeps the model's sampling (temperature 0.9,
  top-k 20). `--no-call-guard` switches it off.
- **The first start is slow.** vLLM compiles FlashInfer's kernels for your GPU on its first forward pass (20 minutes
  or more, once per machine), and the plugin's Triton kernels compile and autotune on their first use (a few
  minutes). Later starts take seconds.
- **The base model** is a continuation model: serve `contrastivelabs/Nenya-2.5B-A0.5B-Base` the same way and use
  `/v1/completions`.
  ```python
  r = client.completions.create(model="nenya", prompt="The mitochondrion is the organelle responsible for",
                                max_tokens=40)            # samples: temperature 0.9, top-k 20 (the model's defaults)
  ```
- **Your own fine-tune**, converted from training into the release's folder format, needs a one-off patch of its
  tokenizer and generation config: `nenya-vllm export-hf /models/my-nenya`. The published models don't.
- From a clone of this repository, `pip install ./nenya-vllm` and `serve/serve.sh MODEL` do the same.
- Here is how the plugin gets loaded. vLLM uses the `vllm.general_plugins` entry point to call the plugin. The plugin
  registers the model (MLA, GDN-2, MoE, Engram, mHC layers on top of vLLM building blocks) and fused decode kernels
  (`nenya_vllm/ops/`) and tool parser. Nenya is executed using breakable CUDA graphs. There's no torch.compile.
- In the `serve/Dockerfile` I added the plugin to `vllm/vllm-openai:v0.33.0`. It hasn't been built yet.
