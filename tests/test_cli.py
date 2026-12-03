"""The `nenya-vllm` command: the `vllm serve` line it builds (no server is started)."""
import os

import pytest

import nenya_vllm
from nenya_vllm import cli


def _dry(capsys, *argv, env=None):
    saved = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        assert cli.main(["serve", *argv, "--dry-run"]) == 0
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return capsys.readouterr().out.strip()


def test_serve_defaults_match_serve_sh(capsys):
    line = _dry(capsys, "contrastivelabs/Nenya-1")
    assert " serve contrastivelabs/Nenya-1 " in line
    for part in ("--served-model-name nenya", f"--chat-template {nenya_vllm.chat_template_path()}",
                 "--enable-auto-tool-choice --tool-call-parser nenya", "--generation-config auto",
                 "--max-model-len 16384", "--max-num-batched-tokens 8192", "--host 0.0.0.0 --port 8000",
                 "--middleware nenya_vllm.serving.NenyaServingMiddleware"):
        assert part in line, part
    assert line.startswith("NENYA_CALL_GUARD=1 NENYA_TOOL_MAX_TOKENS=2048 ")


def test_serve_options_and_extra_arguments(capsys):
    line = _dry(capsys, "/models/x", "--port", "9000", "--no-call-guard", "--no-middleware", "--tool-max-tokens", "0",
                "--generation-config", "packaged", "--gpu-memory-utilization", "0.85")
    assert "--port 9000" in line and "--middleware" not in line
    assert line.startswith("NENYA_CALL_GUARD=0 NENYA_TOOL_MAX_TOKENS=0 ")
    assert f"--generation-config {cli.packaged_generation_config()}" in line
    assert line.endswith("--gpu-memory-utilization 0.85")          # unknown arguments go to vllm serve, last


def test_serve_reads_the_environment(capsys):
    line = _dry(capsys, "m", env={"PORT": "8123", "SERVED_MODEL_NAME": "nenya-1", "NENYA_CALL_GUARD": "0",
                                   "MAX_NUM_BATCHED_TOKENS": "4096"})
    assert "--port 8123" in line and "--served-model-name nenya-1" in line and "--max-num-batched-tokens 4096" in line
    assert line.startswith("NENYA_CALL_GUARD=0 ")


def test_packaged_generation_config_has_the_chat_stop_ids():
    import json
    with open(os.path.join(cli.packaged_generation_config(), "generation_config.json")) as f:
        cfg = json.load(f)
    assert cfg["eos_token_id"] == [100265, 100257]


def test_other_commands(capsys):
    assert cli.main(["chat-template"]) == 0
    assert capsys.readouterr().out.strip() == nenya_vllm.chat_template_path()
    assert cli.main(["version"]) == 0
    assert capsys.readouterr().out.strip() == nenya_vllm.__version__
    assert cli.main(["nonsense"]) == 2
