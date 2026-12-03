# SPDX-License-Identifier: Apache-2.0
"""The `nenya-vllm` command: serve a Nenya checkpoint with vLLM's OpenAI-compatible server.

    nenya-vllm serve MODEL [options] [extra `vllm serve` arguments]
    nenya-vllm preflight MODEL [--generation-config auto|packaged|vllm|DIR]
    nenya-vllm export-hf MODEL_DIR
    nenya-vllm chat-template

`serve` starts `vllm serve` with what Nenya needs: its chat template and tool parser, the generation config's stop
ids, a 16,384-token context, 8,192 tokens per engine step, and the middleware (with the call guard). MODEL is a Hub
id or a local folder. Every option also reads the environment variable of the same meaning, so a deployment can set
them once; arguments this command does not know go to `vllm serve` unchanged. It does what serve/serve.sh of the
repository does, for an installed package.

`preflight` checks a local checkpoint before a server starts (stop ids, the two code-argument tokens). `export-hf`
patches a local checkpoint folder once (a fine-tune converted from training: names the code-argument tokens, sets the
stop ids, writes the chat template); the published chat models need no patching. `chat-template` prints the path of
the packaged template.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import sys

MIDDLEWARE = "nenya_vllm.serving.NenyaServingMiddleware"


def packaged_generation_config() -> str:
    """The folder of the packaged generation config (the stop ids <|im_end|> and <|endoftext|>, Nenya's sampling
    defaults): for a checkpoint whose own generation_config.json lacks the chat stop ids."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "generation_config")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _vllm_executable(strict: bool = True) -> str:
    """`vllm` of the environment this command runs in, else the one on PATH (not strict: the bare name when there
    is none, for --dry-run)."""
    beside = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "vllm")
    if os.path.exists(beside):
        return beside
    found = shutil.which("vllm")
    if not found:
        if not strict:
            return "vllm"
        raise SystemExit("nenya-vllm: no `vllm` executable in this environment (pip install nenya-vllm brings it)")
    return found


def serve_command(model: str, opts: argparse.Namespace, extra: list[str]) -> tuple[list[str], dict[str, str]]:
    """The `vllm serve` argument list and the environment variables for it."""
    from . import chat_template_path

    generation_config = packaged_generation_config() if opts.generation_config == "packaged" else opts.generation_config
    cmd = [
        _vllm_executable(strict=not opts.dry_run), "serve", model,
        "--served-model-name", opts.served_model_name,
        "--chat-template", opts.chat_template or chat_template_path(),
        "--enable-auto-tool-choice", "--tool-call-parser", "nenya",
        "--generation-config", generation_config,
        "--max-model-len", str(opts.max_model_len),
        "--max-num-batched-tokens", str(opts.max_num_batched_tokens),
        "--host", opts.host, "--port", str(opts.port),
    ]
    if not opts.no_middleware:
        cmd += ["--middleware", MIDDLEWARE]
    env = {
        # the tool parser and the middleware both read these
        "NENYA_CALL_GUARD": "0" if opts.no_call_guard else "1",
        "NENYA_TOOL_MAX_TOKENS": str(opts.tool_max_tokens),
    }
    return cmd + list(extra), env


def _serve(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="nenya-vllm serve",
        description="Serve a Nenya checkpoint: /v1/chat/completions (tools, streaming), /v1/completions, /v1/models.",
        epilog="Arguments not listed here go to `vllm serve` unchanged (for example --gpu-memory-utilization 0.85).")
    ap.add_argument("model", help="a Hub id (contrastivelabs/Nenya-1) or a local checkpoint folder")
    ap.add_argument("--served-model-name", default=_env("SERVED_MODEL_NAME", "nenya"),
                    help="the model name clients send (default: nenya; env SERVED_MODEL_NAME)")
    ap.add_argument("--host", default=_env("HOST", "0.0.0.0"), help="default: 0.0.0.0 (env HOST)")
    ap.add_argument("--port", type=int, default=int(_env("PORT", "8000")), help="default: 8000 (env PORT)")
    ap.add_argument("--max-model-len", type=int, default=int(_env("MAX_MODEL_LEN", "16384")),
                    help="context length served (default: 16384, Nenya's trained length; env MAX_MODEL_LEN)")
    ap.add_argument("--max-num-batched-tokens", type=int, default=int(_env("MAX_NUM_BATCHED_TOKENS", "8192")),
                    help="tokens per engine step (default: 8192; vLLM's own default on GPUs under 70 GB is 2048, "
                         "which costs Nenya throughput under load; env MAX_NUM_BATCHED_TOKENS)")
    ap.add_argument("--generation-config", default=_env("GENERATION_CONFIG", "auto"),
                    help="auto: the checkpoint's generation_config.json (default); packaged: the one in this "
                         "package; or a folder holding one. vLLM takes the stop ids and the default sampling from "
                         "it (env GENERATION_CONFIG)")
    ap.add_argument("--chat-template", default=os.environ.get("CHAT_TEMPLATE") or None,
                    help="a chat template file (default: the one packaged with nenya_vllm; env CHAT_TEMPLATE)")
    ap.add_argument("--no-preflight", action="store_true", default=_env("NENYA_PREFLIGHT", "1") == "0",
                    help="skip the check of a local checkpoint before vLLM starts (env NENYA_PREFLIGHT=0)")
    ap.add_argument("--no-middleware", action="store_true", default=_env("NENYA_MIDDLEWARE", "1") == "0",
                    help="leave out the middleware: it unescapes replies to requests without tools, refuses a "
                         "conversation that ends with an assistant message, and carries the call guard "
                         "(env NENYA_MIDDLEWARE=0)")
    ap.add_argument("--no-call-guard", action="store_true", default=_env("NENYA_CALL_GUARD", "1") == "0",
                    help="switch off the call guard: with it, a request with tools that sets no sampling is decoded "
                         "greedily, one without max_tokens is capped, and a non-streamed reply whose call block "
                         "does not parse is generated once more (env NENYA_CALL_GUARD=0)")
    ap.add_argument("--tool-max-tokens", type=int, default=int(_env("NENYA_TOOL_MAX_TOKENS", "2048")),
                    help="the cap for tool requests without max_tokens (default: 2048; 0 = none; "
                         "env NENYA_TOOL_MAX_TOKENS)")
    ap.add_argument("--dry-run", action="store_true", help="print the `vllm serve` command and exit")
    opts, extra = ap.parse_known_args(argv)

    if not opts.no_preflight and not opts.dry_run:
        from . import preflight
        generation_config = packaged_generation_config() if opts.generation_config == "packaged" \
            else opts.generation_config
        if preflight.main([opts.model, "--generation-config", generation_config]):
            print("nenya-vllm: preflight failed (--no-preflight starts the server anyway)", file=sys.stderr)
            return 1
    cmd, env = serve_command(opts.model, opts, extra)
    if opts.dry_run:
        print(" ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()), " ".join(shlex.quote(c) for c in cmd))
        return 0
    os.environ.update(env)
    os.execv(cmd[0], cmd)
    return 0        # not reached


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "serve":
        return _serve(rest)
    if cmd == "preflight":
        from . import preflight
        if "--generation-config" in rest:       # "packaged" is this command's word for the packaged folder
            i = rest.index("--generation-config")
            if i + 1 < len(rest) and rest[i + 1] == "packaged":
                rest[i + 1] = packaged_generation_config()
        return preflight.main(rest)
    if cmd == "export-hf":
        from . import olmo3_chat
        return olmo3_chat._main(["export-hf"] + rest) or 0
    if cmd == "chat-template":
        from . import chat_template_path
        print(chat_template_path())
        return 0
    if cmd in ("-V", "--version", "version"):
        from . import __version__
        print(__version__)
        return 0
    print(f"nenya-vllm: unknown command {cmd!r}\n\n{__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
