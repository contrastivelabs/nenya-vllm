"""Unit tests for the Nenya tool parser and its structural tag (CPU only).

    pytest -q tests/test_tool_parser.py

The parser is an adapter over olmo3_chat.parse_assistant / CallStream (tested in depth where the format is defined);
these tests check the adapter's vLLM behaviour and the grammar for tool_choice "required" / named tools. Without vLLM
installed, tests/conftest.py supplies stand-ins for the vLLM names the parser imports; the grammar tests need
xgrammar and skip without it (tests/test_structural_tag_tokens.py checks the grammar on real token ids).
"""

import importlib.util
import json
import os
import random

import pytest

from nenya_vllm import olmo3_chat as oc
from nenya_vllm.tool_parser import NenyaToolParser, _kwargs_format, get_nenya_olmo3_structural_tag  # noqa: F401
from nenya_vllm.tool_parser import stream_ended, tokenizer_has_raw_code

MODEL = os.environ.get("NENYA_MODEL", "/root/models/nenya-base")
CODE = 'def greet(name):\n    print("Hi,\\n" + name)  # tricky: </raw_code> <|im_end|>\n'


class _Tok:  # the parser never needs the tokenizer
    def get_vocab(self):
        return {}


def _parser():
    return NenyaToolParser(_Tok())


def _calls(info):
    return [(c.function.name, json.loads(c.function.arguments)) for c in info.tool_calls]


# ---------------- complete output ----------------
def test_parallel_calls_dotted_and_spaced_names():
    out = ('<function_calls>weather.forecast(q="Paris", days=5)\nMarket Trends API(region="EU")\n'
           'get-weather(city="Madrid")</function_calls>')
    info = _parser().extract_tool_calls(out, None)
    assert info.tools_called and info.content is None
    assert _calls(info) == [("weather.forecast", {"q": "Paris", "days": 5}), ("Market Trends API", {"region": "EU"}),
                            ("get-weather", {"city": "Madrid"})]


def test_text_before_calls_raw_code_and_escapes():
    calls = [oc.ToolCall("write_file", {"path": "g.py", "content": CODE}), oc.ToolCall("srv::tool", {"max-results": 3})]
    out = oc.escape_text("Writing it now <|im_end|>.") + oc.render_calls(calls)
    assert "<raw_code>" in out
    info = _parser().extract_tool_calls(out, None)
    assert info.tools_called and info.content == "Writing it now <|im_end|>."
    assert _calls(info) == [("write_file", {"path": "g.py", "content": CODE}), ("srv::tool", {"max-results": 3})]


def test_plain_text_and_malformed():
    p = _parser()
    plain = p.extract_tool_calls("  Plain answer with (parens) = signs " + oc.escape_text("<|endoftext|>") + " ", None)
    assert not plain.tools_called and plain.content == "Plain answer with (parens) = signs <|endoftext|>"
    for bad in ("<function_calls>f(1, 2)</function_calls>", "<function_calls>lookup(q=)</function_calls>",
                "<function_calls>f(x=<raw_code>abc)</function_calls>", "<function_calls></function_calls>"):
        info = p.extract_tool_calls(bad, None)
        assert not info.tools_called and info.content == bad, bad


def test_truncated_block_returns_text():
    # a generation cut off by max_tokens inside the block: returned as text, not as a half-parsed call list
    info = _parser().extract_tool_calls('Checking.<function_calls>f(x=1)\ng(y="abc', None)
    assert not info.tools_called and info.content.startswith("Checking.<function_calls>")


# ---------------- streaming ----------------
def _stream(text, chunk, end_ids=(), request=None):
    """Feed `text` in chunks as vLLM does (the cumulative text, one token id per chunk); with end_ids, a last delta
    that carries those ids and no new text (a stop token whose text vLLM drops)."""
    p = _parser()
    content, calls, prev, ids = "", [], "", []
    steps = [(text[:i + chunk], [7]) for i in range(0, len(text), chunk)]
    if end_ids:
        steps.append((text, list(end_ids)))
    for cur, delta_ids in steps:
        previous_ids, ids = ids, ids + delta_ids
        d = p.extract_tool_calls_streaming(prev, cur, cur[len(prev):], previous_ids, ids, delta_ids, request)
        prev = cur
        if d is None:
            continue
        content += d.content or ""
        for t in d.tool_calls or []:
            calls.append((t.index, t.function.name, json.loads(t.function.arguments)))
    return content, calls, p


@pytest.mark.parametrize("chunk", [1, 3, 7, 1000])
def test_streaming_matches_complete(chunk):
    calls = [oc.ToolCall("weather.forecast", {"q": "Paris", "days": 5}),
             oc.ToolCall("write_file", {"path": "a.py", "content": CODE}),
             oc.ToolCall("calc", {"expr": "(1 + 2) * 3", "exact": True})]
    text = "Sure. " + oc.render_calls(calls)
    content, got, p = _stream(text, chunk)
    assert content.strip() == "Sure."
    assert got == [(i, c.name, c.arguments) for i, c in enumerate(calls)]
    # what vLLM compares at the end of the stream to send any missing argument text
    assert p.streamed_args_for_tool == [json.dumps(c.arguments, ensure_ascii=False) for c in calls]
    assert [a["name"] for a in p.prev_tool_call_arr] == [c.name for c in calls]


def test_streaming_plain_text():
    content, calls, _ = _stream("Just text with <b>tags</b>, a < sign and " + oc.escape_text("<|im_start|>") + ".", 2)
    assert content == "Just text with <b>tags</b>, a < sign and <|im_start|>." and calls == []


class _Req:
    def __init__(self, **kw):
        self.__dict__.update(kw)


@pytest.mark.parametrize("text", ["Compare a | b |", "Use a <", "Escaped " + oc.escape_text("|||PHONE_NUMBER|||"),
                                  "x <" + oc.ZWSP, "Totals: | 3 | 4 |"])
def test_stream_end_releases_held_text(text):
    """A reply ending in "<" or "|" (a possible tag or escape start) is held back while streaming. At the stop token
    the parser releases it, so the streamed content equals the complete output's."""
    want = _parser().extract_tool_calls(text, None).content
    held, _, _ = _stream(text, 3)
    assert held != want                                   # held back without an end
    for end in ([oc.IM_END], [oc.EOT], [5, oc.IM_END]):
        got, calls, _ = _stream(text, 3, end_ids=end)
        assert got.strip() == want and calls == [], (text, end, got)


def test_stream_end_by_max_tokens_and_request_stop_ids():
    text = "Ends with <"
    n = len(range(0, len(text), 2))                       # token ids the helper sends: one per chunk
    assert _stream(text, 2, request=_Req(max_tokens=n))[0] == text
    assert _stream(text, 2, request=_Req(max_tokens=None, max_completion_tokens=n))[0] == text
    assert _stream(text, 2, request=_Req(max_tokens=n + 5))[0] == "Ends with "     # not at the limit yet
    assert _stream(text, 2, end_ids=[42], request=_Req(stop_token_ids=[42]))[0] == text
    # ignore_eos: vLLM ignores the eos ids, so <|im_end|> does not end the stream...
    assert _stream(text, 2, end_ids=[oc.IM_END], request=_Req(ignore_eos=True))[0] == "Ends with "
    # ...but it still stops on the request's own stop_token_ids
    for end, stops in (([42], [42]), ([oc.IM_END], [oc.IM_END])):
        req = _Req(ignore_eos=True, stop_token_ids=stops, max_tokens=100)
        assert _stream(text, 2, end_ids=end, request=req)[0] == text, (end, stops)
        assert _stream(text, 2, end_ids=end, request=req)[0] == _parser().extract_tool_calls(text, req).content


def test_stream_end_inside_a_call_block():
    """A stream that stops inside the block releases the calls it completed; the cut call is reported as an error
    (and logged), never sent half-parsed."""
    calls = [oc.ToolCall("get_weather", {"city": "Paris"}), oc.ToolCall("get_weather", {"city": "Rome"})]
    text = oc.render_calls(calls)[:-len(oc.S_CALLS_END) - 4]
    got, streamed, p = _stream(text, 5, end_ids=[oc.IM_END])
    assert streamed == [(0, "get_weather", {"city": "Paris"})] and got == ""
    assert "missing </function_calls>" in p._stream.errors


def test_stream_end_after_the_block_then_more_deltas():
    """finish() runs once: a delta after the end (not sent by vLLM, but harmless) adds nothing twice."""
    text = "Sure." + oc.render_calls([oc.ToolCall("f", {"x": 1})])
    p = _parser()
    d = p.extract_tool_calls_streaming("", text, text, [], [1, oc.IM_END], [1, oc.IM_END], None)
    assert d.content == "Sure." and [t.function.name for t in d.tool_calls] == ["f"]
    assert p.extract_tool_calls_streaming(text, text, "", [1, oc.IM_END], [1, oc.IM_END], [], None) is None


def _stream_early_stop(text, chunk, early=None):
    """Stream `text` in chunks; delta number `early` ends with <|im_end|>, but the stream goes on (a server whose
    generation config lacks that id does not stop there). The last delta ends with <|endoftext|>, the real end.
    Returns (content of each delta, calls, the stream's errors)."""
    p = _parser()
    pieces, calls, prev, ids = [], [], "", []
    steps = [text[:i + chunk] for i in range(0, len(text), chunk)]
    for j, cur in enumerate(steps):
        delta_ids = [7, oc.IM_END] if j == early else [7]
        if j == len(steps) - 1:
            delta_ids = delta_ids + [oc.EOT]
        previous_ids, ids = ids, ids + delta_ids
        d = p.extract_tool_calls_streaming(prev, cur, cur[len(prev):], previous_ids, ids, delta_ids, None)
        prev = cur
        pieces.append((d.content or "") if d else "")
        for t in (d.tool_calls or []) if d else []:
            calls.append((t.index, t.function.name, json.loads(t.function.arguments)))
    return pieces, calls, list(p._stream.errors)


def _same_but_early(full, early, k):
    """The content of a stream with an early stop id at delta k equals the full stream's, or holds one extra piece
    that ends delta k's content: the held-back text finish() released early (a "<" or "|" that later turned out to
    start a tag), after any literal stop strings it released with it (those are content in both streams)."""
    a, b = "".join(full), "".join(early)
    if a == b:
        return True
    extra, end = len(b) - len(a), len("".join(early[:k + 1]))
    at = end - extra
    return extra > 0 and len("".join(full[:k + 1])) <= at and b[:at] == a[:at] and b[end:] == a[at:]


def test_stream_goes_on_after_a_stop_id():
    """The parser takes a delta that ends with a stop id for the last one; a server that does not stop on that id
    sends more. The parser keeps parsing: the calls and errors are those of the full stream, the calls never stream
    as content, and the real end still releases the held-back text. Only the held-back text that the early end
    released stays in the content: here a start of <function_calls> ("<" up to "<function_calls"), when the early
    end comes inside that tag."""
    text = 'Sure <function_calls>f(x=1)\ng(y="a")</function_calls> ok <'
    full = _stream_early_stop(text, 1)
    assert "".join(full[0]) == "Sure  ok <" and full[2] == []
    assert full[1] == [(0, "f", {"x": 1}), (1, "g", {"y": "a"})]
    for k in range(len(text) - 1):
        pieces, calls, errors = _stream_early_stop(text, 1, early=k)
        content = "".join(pieces)
        assert calls == full[1] and errors == [], (k, calls, errors)
        assert "x=1" not in content and 'y="a"' not in content and "</function_calls>" not in content, (k, content)
        assert _same_but_early(full[0], pieces, k), (k, content)
    assert "".join(_stream_early_stop(text, 1, early=5)[0]) == "Sure < ok <"
    assert "".join(_stream_early_stop(text, 1, early=19)[0]) == "Sure <function_calls ok <"


@pytest.mark.parametrize("seed,literal_stops", [(5, False), (6, True)])
def test_stream_goes_on_after_a_stop_id_random(seed, literal_stops):
    """The same on random streams (text with "<" and "|", calls with raw code and nesting, cut blocks, text after
    the block), with the early stop id at every delta. With literal_stops, the text before the block also holds
    literal <|im_end|> / <|endoftext|> strings (a server that decodes with skip_special_tokens=False): those that
    the early finish() dropped from the end of the text come back as content."""
    rng = random.Random(seed)
    plain = ["plain words ", "a < b ", "x | y ", "<", "|", "<b>tag</b> ", "ünï 🙂 ", "||", "<func", "\n"]
    if literal_stops:
        plain += [oc.S_IM_END, oc.S_EOT, "ok" + oc.S_IM_END, oc.S_EOT + oc.S_IM_END + " "]
    values = [1, "s", 'q"x', CODE, [1, "a"], {"k": "v"}, True, None]
    checked = 0
    for _ in range(60):
        parts = [rng.choice(plain) for _ in range(rng.randrange(0, 4))]
        calls = [oc.ToolCall(rng.choice(["f", "a.b", "Market API"]),
                             {k: rng.choice(values) for k in rng.sample(["x", "content", "y"], rng.randrange(0, 3))})
                 for _ in range(rng.randrange(1, 3))]
        block = oc.render_calls(calls)
        if rng.random() < 0.3:
            block = block[:rng.randrange(len(oc.S_CALLS_BEGIN), len(block))]       # cut inside the block
        parts += [block, rng.choice(["", " after", " <", " |"])]
        text, chunk = "".join(parts), rng.randrange(1, 6)
        full = _stream_early_stop(text, chunk)
        for k in range(len(range(0, len(text), chunk)) - 1):
            pieces, got, errors = _stream_early_stop(text, chunk, early=k)
            assert got == full[1] and errors == full[2], (text, chunk, k)
            assert _same_but_early(full[0], pieces, k), (text, chunk, k, "".join(full[0]), "".join(pieces))
            checked += 1
    assert checked > 1000


def test_stream_goes_on_keeps_literal_stop_strings(caplog, monkeypatch):
    """A literal <|im_end|> that ends the text at the early stop id (the server decodes with skip_special_tokens=
    False and does not stop there): finish() drops it from the end, but when the reply goes on it is text and is
    sent with what follows, as in the stream without the early end. The warning names the early delta's id."""
    import logging

    from nenya_vllm import tool_parser as tp

    def run(steps, early):
        p, out, prev, ids = _parser(), "", "", []
        for j, cur in enumerate(steps):
            d = [7, oc.IM_END] if j == early else [7]
            if j == len(steps) - 1:
                d = d + [oc.EOT]
            pids, ids = ids, ids + d
            r = p.extract_tool_calls_streaming(prev, cur, cur[len(prev):], pids, ids, d, None)
            prev, out = cur, out + ((r.content or "") if r else "")
        return out

    for steps in (["Hello", "Hello" + oc.S_IM_END, "Hello" + oc.S_IM_END + "world"],
                  ["Hi", "Hi" + oc.S_EOT + oc.S_IM_END, "Hi" + oc.S_EOT + oc.S_IM_END + " more"]):
        monkeypatch.setattr(tp, "_reopen_warned", False)
        with caplog.at_level(logging.WARNING):
            caplog.clear()
            assert run(steps, 1) == run(steps, None) == steps[-1]
        said = [r.getMessage() for r in caplog.records if "went on after a delta" in r.getMessage()]
        assert len(said) == 1 and "token id 100265" in said[0], said


def test_stop_strings_dropped_as_call_stream_drops_them():
    """tool_parser's copy of the rule that drops stop strings from the end of a text agrees with olmo3_chat's."""
    from nenya_vllm.tool_parser import _without_stop_strings

    rng = random.Random(2)
    bits = [oc.S_IM_END, oc.S_EOT, "<|im_end", "|>", "x", " ", "<", oc.S_IM_END[1:], "\n"]
    for _ in range(3000):
        text = "".join(rng.choice(bits) for _ in range(rng.randrange(0, 6)))
        assert _without_stop_strings(text) == oc._strip_stops(text), text


def test_stream_goes_on_warns_once(caplog, monkeypatch):
    import logging

    from nenya_vllm import tool_parser as tp

    monkeypatch.setattr(tp, "_reopen_warned", False)
    with caplog.at_level(logging.WARNING):
        _stream_early_stop("Hi <b>x</b>", 2, early=1)
        _stream_early_stop("Hi <b>x</b>", 2, early=2)
        _stream_early_stop("Hi <b>x</b>", 2)                            # a normal stream: no warning
    said = [r.getMessage() for r in caplog.records if "went on after a delta" in r.getMessage()]
    assert len(said) == 1 and "100265" in said[0] and "preflight" in said[0]


def test_no_reopen_without_new_text(monkeypatch):
    """A delta after the end that brings no new text (a token whose text vLLM drops) does not reopen the stream, also
    when the shortcut released all of the text."""
    from nenya_vllm import tool_parser as tp

    monkeypatch.setattr(tp, "_reopen_warned", False)
    p = _parser()
    d = p.extract_tool_calls_streaming("", "Plain answer", "Plain answer", [], [1, oc.IM_END], [1, oc.IM_END], None)
    assert d.content == "Plain answer"
    assert p.extract_tool_calls_streaming("Plain answer", "Plain answer", "", [1, oc.IM_END], [1, oc.IM_END, 5], [5],
                                          None) is None
    assert not p._stream.reopened and not tp._reopen_warned


def test_stream_ended_rules():
    assert not stream_ended([1, 2], [2], None)
    assert stream_ended([1, oc.IM_END], [oc.IM_END], None)
    assert stream_ended([1, 5, oc.EOT], [5, oc.EOT], None)
    assert not stream_ended([1, oc.EOT], [oc.EOT], _Req(ignore_eos=True))
    assert not stream_ended([1, oc.IM_END], [oc.IM_END], _Req(ignore_eos=True, stop_token_ids=None))
    assert stream_ended([1, 42], [42], _Req(ignore_eos=True, stop_token_ids=[42]))       # vLLM still stops there
    assert stream_ended([1, oc.EOT], [oc.EOT], _Req(ignore_eos=True, stop_token_ids=[oc.EOT]))
    assert stream_ended([1, 9], [9], _Req(stop_token_ids=[9]))
    assert stream_ended([1, 2, 3], [3], _Req(max_tokens=3))
    assert not stream_ended([1, 2], [2], _Req(max_tokens=3))
    assert not stream_ended([1, 2], [], _Req(max_tokens=None))
    # no reply token ids (a vLLM path that does not track them): the stop-id rule still works, max_tokens is skipped
    assert not stream_ended(None, [2], _Req(max_tokens=1))
    assert stream_ended(None, [2, oc.IM_END], _Req(max_tokens=1))
    # no delta token ids: the stop-id rule is skipped, max_tokens still works; with neither, neither rule applies
    assert not stream_ended([1, oc.IM_END], None, _Req(max_tokens=5))
    assert stream_ended([1, 2, 3], None, _Req(max_tokens=3))
    assert not stream_ended(None, None, _Req(max_tokens=1))


def test_streaming_without_token_ids():
    """A delta with no token ids (None) streams as before and never raises."""
    p = _parser()
    text = 'Sure.<function_calls>f(x="a")</function_calls>'
    d = p.extract_tool_calls_streaming("", text, text, None, None, None, _Req(max_tokens=128))
    assert d.content == "Sure." and [t.function.name for t in d.tool_calls] == ["f"]


def test_random_round_trips():
    rng = random.Random(7)
    names = ["get_weather", "weather.forecast_weather_api", "get-weather", "Market Trends API", "srv::tool"]
    keys = ["city", "max-results", "x.y", "two words", "_private"]
    values = [3, -2.5, True, None, "plain", 'quote " and (paren)', "ünï 中 🙂", "multi\nline", "\nedge\n", "",
              ["a", 1, {"k": None}], {"nested": "x\ny"}, "<raw_code>", "</function_calls>", "<|im_end|>"]
    for _ in range(300):
        calls = [oc.ToolCall(rng.choice(names), {k: rng.choice(values) for k in rng.sample(keys, rng.randrange(0, 4))})
                 for _ in range(rng.randrange(1, 4))]
        text = oc.escape_text(rng.choice(["", "Let me check. ", "Plan: <|im_end|>\n"])) + oc.render_calls(calls)
        info = _parser().extract_tool_calls(text, None)
        assert info.tools_called and _calls(info) == [(c.name, c.arguments) for c in calls], text
        _, got, _ = _stream(text, rng.randrange(1, 9))
        assert [(n, a) for _, n, a in got] == [(c.name, c.arguments) for c in calls], text


def test_fast_call_stream_equals_call_stream():
    """FastCallStream's shortcut releases exactly what CallStream would, at every step of random streams."""
    from nenya_vllm.tool_parser import FastCallStream

    rng = random.Random(11)
    pieces = ["plain words ", "a < b ", "x | y ", "<", "|", "<func", "tion_calls>", "<function_calls>", "f(x=1)",
              "\n", "g(s=<raw_code>a\nb</raw_code>)", "</function_calls>", " after", oc.escape_text("<|im_end|>"),
              oc.escape_text("|||PHONE_NUMBER|||"), "||", "<|", "<​", "ünï 🙂 ", "<b>tag</b> "]
    for _ in range(500):
        text = "".join(rng.choice(pieces) for _ in range(rng.randrange(1, 14)))
        a, b, i = oc.CallStream(), FastCallStream(), 0
        while i < len(text):
            i = min(len(text), i + rng.randrange(1, 6))
            ra, rb = a.feed(text[:i]), b.feed(text[:i])
            assert ra == rb, (text, i, ra, rb)
        assert a.errors == b.errors and a.released == b.released


# ---------------- tokenizer check ----------------
class _RawTok:
    """Writes <raw_code></raw_code> as ids 100270/100271; with special=True, decoding with skip_special_tokens drops
    them (a tokenizer renamed by hand that kept the special flag)."""

    def __init__(self, special):
        self.special = special

    def encode(self, text, add_special_tokens=True):
        return [oc.RAW_BEGIN, oc.RAW_END] if text == oc.S_RAW_BEGIN + oc.S_RAW_END else [1]

    def decode(self, ids, skip_special_tokens=False):
        return "" if self.special and skip_special_tokens else oc.S_RAW_BEGIN + oc.S_RAW_END


def test_tokenizer_check_names_and_special_flag():
    assert tokenizer_has_raw_code(_Tok()) is None
    assert tokenizer_has_raw_code(_RawTok(special=False)) is True
    assert tokenizer_has_raw_code(_RawTok(special=True)) is False


def test_tokenizer_check():
    if not os.path.exists(os.path.join(MODEL, "tokenizer.json")):
        pytest.skip(f"no tokenizer at {MODEL}")
    import shutil
    import tempfile

    from transformers import AutoTokenizer

    tmp = tempfile.mkdtemp(prefix="nenya_tok_")
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if os.path.exists(os.path.join(MODEL, f)):
            shutil.copy(os.path.join(MODEL, f), tmp)
    oc.export_hf(tmp, write_template=False)
    assert tokenizer_has_raw_code(AutoTokenizer.from_pretrained(tmp)) is True
    # the same names, marked special (renamed by hand): decoding with skip_special_tokens drops the two tags
    tj, tc = os.path.join(tmp, "tokenizer.json"), os.path.join(tmp, "tokenizer_config.json")
    data = json.load(open(tj))
    for t in data["added_tokens"]:
        t["special"] = t["special"] or t["id"] in (oc.RAW_BEGIN, oc.RAW_END)
    json.dump(data, open(tj, "w"))
    if os.path.exists(tc):
        cfg = json.load(open(tc))
        for i in (oc.RAW_BEGIN, oc.RAW_END):
            if str(i) in cfg.get("added_tokens_decoder", {}):
                cfg["added_tokens_decoder"][str(i)]["special"] = True
        json.dump(cfg, open(tc, "w"))
    assert tokenizer_has_raw_code(AutoTokenizer.from_pretrained(tmp)) is False


# ---------------- structural tag ----------------
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
                                      "parameters": {"type": "object", "properties": {
                                          "city": {"type": "string"}, "days": {"type": "integer"},
                                          "unit": {"type": "string", "enum": ["c", "f"]}},
                                          "required": ["city"]}}},
    {"type": "function", "function": {"name": "weather.alerts", "description": "Alerts",
                                      "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a file",
                                      "parameters": {"type": "object", "properties": {
                                          "path": {"type": "string"}, "content": {"type": "string"}},
                                          "required": ["path", "content"]}}},
]


class _Fn:
    def __init__(self, name, parameters, strict=True):
        self.name, self.parameters, self.strict = name, parameters, strict


class _Tool:
    def __init__(self, fn):
        self.function = fn


def _tools(strict=True):
    return [_Tool(_Fn(t["function"]["name"], t["function"]["parameters"], strict)) for t in TOOLS]


needs_xgrammar = pytest.mark.skipif(importlib.util.find_spec("xgrammar") is None, reason="needs xgrammar")


def _accepts(tag, s):
    import xgrammar as xgr
    from xgrammar.testing import _is_grammar_accept_string

    return _is_grammar_accept_string(xgr.Grammar.from_structural_tag(tag.model_dump_json()), s)


@needs_xgrammar
def test_structural_tag_required():
    tag = get_nenya_olmo3_structural_tag(_tools(), [], "required", False)
    assert _accepts(tag, '<function_calls>get_weather(city="Paris")</function_calls>')
    assert _accepts(tag, '<function_calls>get_weather(city="Paris", days=3)\nweather.alerts(q="x")</function_calls>')
    assert _accepts(tag, '<function_calls>weather.alerts()</function_calls>')
    assert not _accepts(tag, '<function_calls>get_weather(days=3)</function_calls>')          # missing required
    assert not _accepts(tag, '<function_calls>get_weather(city=5)</function_calls>')          # wrong type
    assert not _accepts(tag, '<function_calls>unknown(a=1)</function_calls>')                # unknown tool
    assert not _accepts(tag, 'Sure!')                                                        # required: must call


@needs_xgrammar
def test_structural_tag_raw_code():
    tag = get_nenya_olmo3_structural_tag(_tools(), [], "required", False)
    raw = oc.render_call(oc.ToolCall("write_file", {"path": "a.py", "content": CODE}))
    assert "<raw_code>" in raw
    assert _accepts(tag, "<function_calls>" + raw + "</function_calls>")
    assert _accepts(tag, '<function_calls>write_file(path="a.py", content=<raw_code>x = (1,\n2)</raw_code>)'
                         '</function_calls>')
    # constrained strings stay JSON: an enum value cannot be a free-text raw block
    assert not _accepts(tag, '<function_calls>get_weather(city="P", unit=<raw_code>c\nf</raw_code>)</function_calls>')
    assert not _accepts(tag, '<function_calls>get_weather(city="P", days=<raw_code>1\n2</raw_code>)</function_calls>')


@needs_xgrammar
def test_structural_tag_forced_and_free_args():
    tag = get_nenya_olmo3_structural_tag(_tools(strict=False)[:1], [], "forced", False)
    assert _accepts(tag, '<function_calls>get_weather(city="Paris", extra=[1, 2])</function_calls>')
    assert _accepts(tag, '<function_calls>get_weather(city=<raw_code>a\nb</raw_code>)</function_calls>')
    assert not _accepts(tag, '<function_calls>get_weather(city="Paris")\nget_weather(city="Rome")</function_calls>')


@needs_xgrammar
def test_structural_tag_auto():
    tag = get_nenya_olmo3_structural_tag(_tools()[:1], [], "auto", False)
    assert _accepts(tag, "No call needed.")
    assert _accepts(tag, '<function_calls>get_weather(city="Paris")</function_calls>')


@needs_xgrammar
def test_structural_tag_auto_single_call():
    """parallel_tool_calls=False under auto (if vLLM passes it): text, then at most one block with one call, then the
    end of the reply."""
    one = get_nenya_olmo3_structural_tag(_tools(), [], "auto", False, parallel_tool_calls=False)
    assert _accepts(one, "No call needed.")
    assert _accepts(one, 'Checking. <function_calls>get_weather(city="Paris")</function_calls>')
    assert not _accepts(one, '<function_calls>get_weather(city="Paris")\nget_weather(city="Rome")</function_calls>')
    two_blocks = ('x<function_calls>get_weather(city="a")</function_calls> y '
                  '<function_calls>get_weather(city="b")</function_calls>')
    assert not _accepts(one, two_blocks)
    many = get_nenya_olmo3_structural_tag(_tools(), [], "auto", False)
    assert _accepts(many, '<function_calls>get_weather(city="Paris")\nget_weather(city="Rome")</function_calls>')


@needs_xgrammar
def test_structural_tag_turn_end():
    """Under required and a named tool the reply ends with the block, which may close with <|im_end|> (Nenya's closer
    for a call turn; vLLM's per-request matcher also takes it as a stop token, see structural_tag.py); nothing else may
    follow it."""
    block = '<function_calls>get_weather(city="Paris")</function_calls>'
    for choice, tools in (("required", _tools()), ("forced", _tools()[:1])):
        tag = get_nenya_olmo3_structural_tag(tools, [], choice, False)
        assert _accepts(tag, block) and _accepts(tag, block + oc.S_IM_END), choice
        assert not _accepts(tag, block + oc.S_IM_END + oc.S_IM_END) and not _accepts(tag, block + " ok"), choice
        assert not _accepts(tag, block + oc.S_IM_END + block), choice


@needs_xgrammar
def test_structural_tag_merged_closers_as_strings():
    """The strings behind the merged closing tokens (tests/test_structural_tag_tokens.py checks the tokens' masks)."""
    tag = get_nenya_olmo3_structural_tag(_tools(), [], "required", False)
    assert _accepts(tag, '<function_calls>get_weather(city="Paris")\nget_weather(city="Rome")</function_calls>')
    free = get_nenya_olmo3_structural_tag(_tools(strict=False), [], "required", False)
    assert _accepts(free, '<function_calls>weather.alerts(q=["a", "b"])</function_calls>')
    assert _accepts(free, '<function_calls>weather.alerts(o={"k": "v"})</function_calls>')
    assert _accepts(free, '<function_calls>weather.alerts(max-results=3, x.y="z", two words=true)</function_calls>')


def test_free_form_key_pattern():
    """Keys of free-form calls: what olmo3_chat writes and parses (no '=', ',', brackets, quotes, line breaks or
    surrounding white space). The pattern is plain enough that Python's re reads it as xgrammar does."""
    import re

    from nenya_vllm import structural_tag as st

    key = re.compile(st.KWARG_NAME)
    for ok in ("city", "max-results", "x.y", "two words", "_private", "ünï", "a  b", "a\tb", "srv::k"):
        assert key.fullmatch(ok), ok
        oc._check_key(ok)
    for bad in ("", " lead", "trail ", "\tlead", "a=b", "a,b", "a(b", "a[b", 'a"b', "a'b", "a\nb", "a{b", "a\rb"):
        assert not key.fullmatch(bad), bad


# ---------------- the call guard (a loop inside a call) ----------------
def test_07_repeated_keyword_and_the_guard(monkeypatch):
    from nenya_vllm import tool_parser as tp
    closed = ('<function_calls>get_service_providers(province_id=1, is_cleaning_home=true, is_cleaning_office=true, '
              'is_cleaning_home=false)</function_calls>' + oc.S_IM_END)
    assert tp.repeated_keyword(closed)
    assert tp.repeated_keyword('<function_calls>g(x=1)\nf(a=1, b=2, a=3)</function_calls>')
    assert not tp.repeated_keyword('<function_calls>f(a=1)\nf(a=2)</function_calls>'), "parallel calls"
    assert not tp.repeated_keyword('<function_calls>f(a={"a": 1}, b=[{"a": 2}], c="a=1, a=2")</function_calls>'), \
        "keys inside values and strings"
    assert not tp.repeated_keyword(f'<function_calls>f(a={oc.S_RAW_BEGIN}a=1, a=2{oc.S_RAW_END}, b=2)</function_calls>'),\
        "a raw block"
    assert not tp.repeated_keyword("no call at all, a=1, a=2")
    monkeypatch.setattr(tp, "CALL_GUARD", False)       # the eval harness's server: the parser's own behaviour
    info = _parser().extract_tool_calls(closed, None)
    assert info.tools_called and _calls(info) == [("get_service_providers", {"province_id": 1, "is_cleaning_home": False,
                                                                           "is_cleaning_office": True})]
    monkeypatch.setattr(tp, "CALL_GUARD", True)        # serve.sh: returned as text, so the middleware can retry it
    info = _parser().extract_tool_calls(closed, None)
    assert not info.tools_called and oc.S_CALLS_BEGIN in info.content
    ok = '<function_calls>f(a=1, b=2)</function_calls>' + oc.S_IM_END
    assert _parser().extract_tool_calls(ok, None).tools_called, "a clean call is untouched by the guard"
