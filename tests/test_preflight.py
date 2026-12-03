"""nenya_vllm/preflight.py and serve/serve.sh's start-up path (CPU; a stand-in `vllm` executable records the command
serve.sh would run).

    pytest -q tests/test_preflight.py
"""

import json
import os
import shutil
import stat
import subprocess
import sys

import pytest

from nenya_vllm import olmo3_chat as oc
from nenya_vllm import preflight as pf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def make_model(path, eos=(100265, 100257), raw_names=True, vocab=True, gen=True):
    os.makedirs(path, exist_ok=True)
    if gen:
        json.dump({"eos_token_id": list(eos) if isinstance(eos, tuple) else eos},
                  open(os.path.join(path, "generation_config.json"), "w"))
    names = ("<raw_code>", "</raw_code>") if raw_names else ("<|extra_id_1|>", "<|extra_id_2|>")
    tok = {"added_tokens": [{"id": 100257, "content": "<|endoftext|>"}, {"id": oc.RAW_BEGIN, "content": names[0]},
                            {"id": oc.RAW_END, "content": names[1]}],
           "model": {"vocab": {"a": 64, names[0]: oc.RAW_BEGIN, names[1]: oc.RAW_END} if vocab else {}}}
    json.dump(tok, open(os.path.join(path, "tokenizer.json"), "w"))
    return path


def test_ok_and_after_export_hf(tmp_path):
    good = make_model(str(tmp_path / "good"))
    assert pf.check(good) == ([], [])
    bad = make_model(str(tmp_path / "bad"), eos=100257, raw_names=False)
    problems, _ = pf.check(bad)
    assert len(problems) == 3 and "<|im_end|> (100265)" in problems[0]
    oc.export_hf(bad, write_template=False)              # the documented fix
    assert pf.check(bad) == ([], [])


def test_generation_config_choices(tmp_path):
    model = make_model(str(tmp_path / "m"), eos=100257)
    assert pf.check(model, "auto")[0]
    serve_dir = os.path.join(ROOT, "serve", "generation_config")
    assert pf.check(model, serve_dir) == ([], [])       # the folder serve.sh's README example passes
    problems, _ = pf.check(model, "vllm")
    assert "reads no generation config" in problems[0]
    problems, _ = pf.check(model, str(tmp_path / "missing"))
    assert "no " in problems[0] and "generation_config.json" in problems[0]
    nogen = make_model(str(tmp_path / "nogen"), gen=False)
    assert "no " in pf.check(nogen)[0][0]


def test_renamed_only_in_added_tokens(tmp_path):
    """The vocabulary still names the ids the old way: tokenizers would give <raw_code> a new id."""
    model = make_model(str(tmp_path / "m"))
    tj = os.path.join(model, "tokenizer.json")
    data = json.load(open(tj))
    data["model"]["vocab"] = {"a": 64, "<|extra_id_1|>": oc.RAW_BEGIN, "<|extra_id_2|>": oc.RAW_END}
    json.dump(data, open(tj, "w"))
    assert len(pf.check(model)[0]) == 2


def test_special_raw_code_tokens(tmp_path):
    """Named right but special (renamed by hand, flag kept): vLLM's default skip_special_tokens would drop the tags
    from replies. Checked in tokenizer.json and in tokenizer_config.json; export-hf clears both."""
    model = make_model(str(tmp_path / "m"))
    tj = os.path.join(model, "tokenizer.json")
    data = json.load(open(tj))
    for t in data["added_tokens"]:
        t["special"] = True
    json.dump(data, open(tj, "w"))
    problems, _ = pf.check(model)
    assert len(problems) == 2 and all("special token" in p and "skip_special_tokens" in p for p in problems)
    oc.export_hf(model, write_template=False)
    assert pf.check(model) == ([], [])
    tc = os.path.join(model, "tokenizer_config.json")
    json.dump({"added_tokens_decoder": {str(oc.RAW_BEGIN): {"content": "<raw_code>", "special": True},
                                        "100257": {"content": "<|endoftext|>", "special": True}}}, open(tc, "w"))
    problems, _ = pf.check(model)
    assert len(problems) == 1 and "tokenizer_config.json" in problems[0] and "special token" in problems[0]
    oc.export_hf(model, write_template=False)
    assert pf.check(model) == ([], [])


def test_published_base(tmp_path):
    """The base as published (OLMo 3's names in both tokenizer files): one problem per id, not one per file, and the
    serve folder's generation config fixes only the stop ids."""
    model = make_model(str(tmp_path / "m"), eos=100257, raw_names=False)
    names = {oc.RAW_BEGIN: "<|extra_id_1|>", oc.RAW_END: "<|extra_id_2|>"}
    json.dump({"added_tokens_decoder": {str(i): {"content": n, "special": False} for i, n in names.items()}},
              open(os.path.join(model, "tokenizer_config.json"), "w"))
    problems, _ = pf.check(model, os.path.join(ROOT, "serve", "generation_config"))
    assert len(problems) == 2 and all("export-hf" in p and "tokenizer.json" in p for p in problems)
    oc.export_hf(model, write_template=False)
    assert pf.check(model) == ([], [])


def test_hub_id_and_main(tmp_path, capsys):
    problems, notes = pf.check("contrastivelabs/Nenya-2.5B-A0.5B-Base")
    assert problems == [] and "not a local directory" in notes[0]
    assert pf.main([make_model(str(tmp_path / "m"))]) == 0
    assert pf.main([make_model(str(tmp_path / "b"), eos=[100257])]) == 1
    assert "FAIL" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------- serve/serve.sh
def _serve(tmp_path, model, env=None):
    """Run serve/serve.sh with a stand-in `vllm` (prints its arguments) and `python3` (this interpreter)."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "vllm").write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$VLLM_ARGS_OUT\"\n")
    (bindir / "python3").write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
    for f in ("vllm", "python3"):
        os.chmod(bindir / f, os.stat(bindir / f).st_mode | stat.S_IEXEC)
    out = tmp_path / "vllm_args.txt"
    if out.exists():
        out.unlink()
    e = {"PATH": f"{bindir}:{os.environ.get('PATH', '')}", "PYTHONPATH": ROOT, "VLLM_ARGS_OUT": str(out),
         "HOME": os.environ.get("HOME", "/tmp")}
    e.update(env or {})
    r = subprocess.run(["bash", os.path.join(ROOT, "serve", "serve.sh"), model, "--seed", "1"], env=e,
                       capture_output=True, text=True, timeout=60)
    return r, (out.read_text().splitlines() if out.exists() else None)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_serve_sh(tmp_path):
    good = make_model(str(tmp_path / "good"))
    r, args = _serve(tmp_path, good)
    assert r.returncode == 0, r.stderr
    assert args[:2] == ["serve", good] and args[-2:] == ["--seed", "1"]
    i = args.index("--middleware")
    assert args[i + 1] == "nenya_vllm.serving.NenyaServingMiddleware"
    assert args[args.index("--tool-call-parser") + 1] == "nenya"
    assert args[args.index("--chat-template") + 1].endswith("olmo3_chat_template.jinja")
    # a checkpoint that was never export-hf'd does not start
    bad = make_model(str(tmp_path / "bad"), eos=[100257])
    r, args = _serve(tmp_path, bad)
    assert r.returncode == 1 and args is None and "preflight failed" in r.stderr and "100265" in r.stderr
    # ... unless asked, or the serve folder's generation config is used; no middleware on request
    r, args = _serve(tmp_path, bad, {"NENYA_PREFLIGHT": "0", "NENYA_MIDDLEWARE": "0"})
    assert r.returncode == 0 and "--middleware" not in args
    r, args = _serve(tmp_path, bad, {"GENERATION_CONFIG": os.path.join(ROOT, "serve", "generation_config")})
    assert r.returncode == 0, r.stderr
