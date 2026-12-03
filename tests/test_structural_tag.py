"""The structural tag builder (nenya_vllm/structural_tag.py) on CPU, without xgrammar: a small stand-in records what
the builder asks xgrammar for, so these tests check how the tag is put together (every JSON value a GrammarFormat
without lookahead assertions, raw blocks only where any string is allowed, call counts per mode, the optional
<|im_end|> after the call block, the fallbacks).
tests/test_structural_tag_tokens.py checks the real grammar on real token ids (on a box with xgrammar).

    pytest -q tests/test_structural_tag.py
"""

import json
import logging
import sys
import types

import pytest

from nenya_vllm import olmo3_chat as oc
from nenya_vllm import structural_tag as st

# What xgrammar 0.1.x prints for a JSON-schema grammar (Grammar.__str__): one rule per line, the string rule with its
# lookahead assertion. Quotes, backslashes and brackets inside literals and classes are escaped as xgrammar does.
PRINTED = r'''basic_escape ::= (([\"\\/bfnrt]) | ("u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]))
basic_string_sub ::= (("\"") | ([^\0-\x1f\"\\\r\n] basic_string_sub) | ("\\" basic_escape basic_string_sub)) (=([ \n\t]* [,}\]:]))
basic_integer ::= (("0") | (basic_integer_1 [1-9] [0-9]*))
basic_string ::= (("\"" basic_string_sub))
root ::= ((basic_string) | (basic_integer))
basic_integer_1 ::= ("" | ("-"))
'''


def test_strip_lookaheads_printed_grammar():
    out = st.strip_lookaheads(PRINTED)
    assert "(=" not in out
    want = PRINTED.replace(r" (=([ \n\t]* [,}\]:]))", "")
    assert out == want and out.count("\n") == PRINTED.count("\n")


def test_strip_lookaheads_literals_and_nesting():
    # "(=" and parentheses inside string literals and character classes are content, not assertions
    src = 'r ::= ("(=" ")" [(=)] "\\"(=") (= ("a)" | [)(\\]] | (b c)) )\ns ::= x #(= a comment\nt ::= y ( = "z")\n'
    out = st.strip_lookaheads(src)
    assert out == 'r ::= ("(=" ")" [(=)] "\\"(=")\ns ::= x #(= a comment\nt ::= y\n'
    assert st.strip_lookaheads("root ::= \"a\"") == "root ::= \"a\""
    with pytest.raises(ValueError):
        st.strip_lookaheads('r ::= "open')
    with pytest.raises(ValueError):
        st.strip_lookaheads("r ::= a (= (b)")


# ------------------------------------------------------------------------------------------- stand-in xgrammar
class _Format:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return f"{type(self).__name__}({self.__dict__})"

    def model_dump_json(self):
        return json.dumps(self, default=lambda o: {"type": type(o).__name__, **o.__dict__})


_FORMATS = ("ConstStringFormat", "JSONSchemaFormat", "GrammarFormat", "AnyTextFormat", "RegexFormat",
            "SequenceFormat", "OrFormat", "OptionalFormat", "StarFormat", "TagFormat", "TagsWithSeparatorFormat",
            "TriggeredTagsFormat")


@pytest.fixture
def fake_xgr(monkeypatch):
    """Stand-in xgrammar modules for the duration of a test (also where the real xgrammar is installed)."""
    calls = {"from_json_schema": [], "from_ebnf": [], "fail": False, "tags": [], "tag_fail": False, "reject": None}

    class Grammar:
        @staticmethod
        def from_json_schema(schema, any_whitespace=True, strict_mode=True):
            calls["from_json_schema"].append((schema, any_whitespace, strict_mode))
            if calls["fail"]:
                raise RuntimeError("cannot convert")
            return PRINTED                                  # str(grammar) is the printed EBNF

        @staticmethod
        def from_ebnf(text):
            calls["from_ebnf"].append(text)
            if "(=" in text:
                raise AssertionError("lookahead left in")

        @staticmethod
        def from_structural_tag(spec):
            calls["tags"].append(spec)
            if calls["tag_fail"] and "GrammarFormat" in spec:
                raise RuntimeError("rule redefined")
            if calls["reject"] and calls["reject"](json.loads(spec)):
                raise RuntimeError("an unlimited format must be the last element of a sequence")

    xgr = types.ModuleType("xgrammar")
    xgr.Grammar = Grammar
    xgr.StructuralTag = type("StructuralTag", (_Format,), {})
    stmod = types.ModuleType("xgrammar.structural_tag")
    for name in _FORMATS:
        setattr(stmod, name, type(name, (_Format,), {}))
    xgr.structural_tag = stmod
    monkeypatch.setitem(sys.modules, "xgrammar", xgr)
    monkeypatch.setitem(sys.modules, "xgrammar.structural_tag", stmod)
    st.value_ebnf.cache_clear()
    monkeypatch.setattr(st, "_warned", set())
    monkeypatch.setattr(st, "_built", {})
    yield calls
    st.value_ebnf.cache_clear()


class _Fn:
    def __init__(self, name, parameters, strict=True):
        self.name, self.parameters, self.strict = name, parameters, strict


class _Tool:
    def __init__(self, name, parameters, strict=True):
        self.function = _Fn(name, parameters, strict)


def _params_of(fn):
    return fn.parameters if fn.strict else None


WEATHER = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                            "unit": {"type": "string", "enum": ["c", "f"]}},
           "required": ["city"]}
WRITE = {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
         "required": ["path", "content"]}


def _walk(fmt):
    yield fmt
    for attr in ("elements", "tags"):
        for child in getattr(fmt, attr, None) or []:
            yield from _walk(child)
    for attr in ("content", "format"):
        child = getattr(fmt, attr, None)
        if isinstance(child, _Format):
            yield from _walk(child)


def _kind(f):
    return type(f).__name__


def _parts(tag):
    """(the format before the optional turn end, whether an optional <|im_end|> follows it)."""
    top = tag.format
    if _kind(top) == "SequenceFormat" and len(top.elements) == 2 and _kind(top.elements[1]) == "OptionalFormat":
        end = top.elements[1].content
        if _kind(end) == "ConstStringFormat" and end.value == oc.S_IM_END:
            return top.elements[0], True
    return top, False


def _triggered_then_more(spec):
    """A sequence with something after triggered tags (in the stand-in's JSON): free text with no end of its own
    followed by more, which an xgrammar may refuse."""
    if isinstance(spec, dict):
        els = spec.get("elements") if spec.get("type") == "SequenceFormat" else None
        if els and any(isinstance(e, dict) and e.get("type") == "TriggeredTagsFormat" for e in els[:-1]):
            return True
        return any(_triggered_then_more(v) for v in spec.values())
    if isinstance(spec, list):
        return any(_triggered_then_more(v) for v in spec)
    return False


def test_values_are_grammar_formats_without_lookaheads(fake_xgr):
    tag = st.build([_Tool("get_weather", WEATHER), _Tool("write_file", WRITE)], "required", _params_of)
    nodes = list(_walk(tag))
    grammars = [n for n in nodes if _kind(n) == "GrammarFormat"]
    assert grammars and not [n for n in nodes if _kind(n) == "JSONSchemaFormat"]
    assert all("(=" not in g.grammar and "root ::=" in g.grammar for g in grammars)
    # one conversion per distinct schema (cached), in the schema's own key order, xgrammar's defaults
    schemas = [json.loads(s) for s, _, _ in fake_xgr["from_json_schema"]]
    assert schemas == [{"type": "string"}, {"type": "integer"}, {"type": "string", "enum": ["c", "f"]}]
    assert all(ws is st.JSON_ANY_WHITESPACE and strict for _, ws, strict in fake_xgr["from_json_schema"])
    assert fake_xgr["from_ebnf"] and all("(=" not in t for t in fake_xgr["from_ebnf"])


def test_raw_blocks_only_where_any_string_is_allowed(fake_xgr):
    tag = st.build([_Tool("get_weather", WEATHER)], "required", _params_of)
    raw_tags = [n for n in _walk(tag) if _kind(n) == "TagFormat" and n.begin == oc.S_RAW_BEGIN]
    assert len(raw_tags) == 1 and raw_tags[0].end == oc.S_RAW_END   # city only: not the integer, not the enum
    assert st.raw_allowed(True) and st.raw_allowed({}) and st.raw_allowed({"type": ["string", "null"]})
    assert not st.raw_allowed({"type": "string", "enum": ["a"]}) and not st.raw_allowed({"type": "integer"})


def test_free_form_arguments(fake_xgr):
    tag = st.build([_Tool("srv.tool-name v2", WEATHER, strict=False)], "required", _params_of)
    nodes = list(_walk(tag))
    assert {n.pattern for n in nodes if _kind(n) == "RegexFormat"} == {st.KWARG_NAME}  # first and later keys
    assert [json.loads(s) for s, _, _ in fake_xgr["from_json_schema"]] == [{}]       # any JSON value
    assert any(_kind(n) == "TagFormat" and n.begin == oc.S_RAW_BEGIN for n in nodes)
    call = next(n for n in nodes if _kind(n) == "TagFormat" and n.begin == "srv.tool-name v2(")
    assert call.end == ")"


@pytest.mark.parametrize("choice,single,stop_after_first", [("required", False, False), ("forced", False, True),
                                                           ("required", True, True), ("auto", True, True),
                                                           ("auto", False, False)])
def test_call_count_per_mode(fake_xgr, choice, single, stop_after_first):
    tag = st.build([_Tool("get_weather", WEATHER)], choice, _params_of, single_call=single)
    seps = [n for n in _walk(tag) if _kind(n) == "TagsWithSeparatorFormat"]
    assert len(seps) == 1 and seps[0].stop_after_first is stop_after_first and seps[0].separator == "\n"
    main, turn_end = _parts(tag)
    if choice == "auto":
        assert _kind(main) == "TriggeredTagsFormat" and main.triggers == [oc.S_CALLS_BEGIN]
        assert getattr(main, "stop_after_first", False) is single  # one call: no second block after the first
        assert turn_end is single           # with several calls allowed, free text follows the block anyway
    else:
        assert _kind(main) == "TagFormat" and (main.begin, main.end) == (oc.S_CALLS_BEGIN, oc.S_CALLS_END)
        assert turn_end                     # the call turn can close with <|im_end|>, as the format writes it


def test_hook_parallel_tool_calls(fake_xgr):
    """vLLM's hook: parallel_tool_calls=False, when vLLM passes it, allows one call (one per block, and under "auto"
    no second block); other keyword arguments are accepted and ignored."""
    if not getattr(sys.modules.get("vllm"), "__nenya_stand_in__", False):
        pytest.skip("vLLM is installed: test_tool_parser.py's xgrammar test checks the hook there")
    from nenya_vllm.tool_parser import get_nenya_olmo3_structural_tag as hook

    tools = [_Tool("get_weather", WEATHER)]
    for kwargs, one in (({}, False), ({"parallel_tool_calls": True}, False), ({"parallel_tool_calls": None}, False),
                        ({"parallel_tool_calls": False}, True), ({"parallel_tool_calls": False, "new_arg": 1}, True)):
        for choice in ("auto", "required"):
            tag = hook(tools, [], choice, False, **kwargs)
            sep, = [n for n in _walk(tag) if _kind(n) == "TagsWithSeparatorFormat"]
            assert sep.stop_after_first is one, (choice, kwargs)
            if choice == "auto":
                assert getattr(_parts(tag)[0], "stop_after_first", False) is one, kwargs


def test_no_tools_any_text(fake_xgr):
    assert _kind(st.build([], "required", _params_of).format) == "AnyTextFormat"


def test_fallback_to_json_schema_format_warns_once(fake_xgr, caplog):
    fake_xgr["fail"] = True
    with caplog.at_level(logging.WARNING, logger=st.__name__):
        tag = st.build([_Tool("get_weather", WEATHER), _Tool("write_file", WRITE)], "required", _params_of)
    nodes = list(_walk(tag))
    assert not [n for n in nodes if _kind(n) == "GrammarFormat"]
    assert {json.dumps(n.json_schema) for n in nodes if _kind(n) == "JSONSchemaFormat"} >= {'{"type": "string"}'}
    warnings = [r for r in caplog.records if "fall back to JSONSchemaFormat" in r.getMessage()]
    assert len(warnings) == 1


def test_defs_travel_with_each_value(fake_xgr):
    params = {"type": "object", "properties": {"where": {"$ref": "#/$defs/Place"}},
              "$defs": {"Place": {"type": "object", "properties": {"city": {"type": "string"}}}},
              "required": ["where"]}
    st.build([_Tool("go", params)], "forced", _params_of)
    (schema, _, _), = fake_xgr["from_json_schema"]
    assert json.loads(schema) == {"$ref": "#/$defs/Place", "$defs": params["$defs"]}


def test_legacy_tag_is_the_old_one(fake_xgr):
    tag = st.build([_Tool("get_weather", WEATHER), _Tool("f", WEATHER, strict=False)], "required", _params_of,
                   legacy=True)
    nodes = list(_walk(tag))
    assert not [n for n in nodes if _kind(n) == "GrammarFormat"] and not fake_xgr["from_json_schema"]
    assert {n.pattern for n in nodes if _kind(n) == "RegexFormat"} == {st.LEGACY_KWARG_NAME}
    assert {json.dumps(n.json_schema) for n in nodes if _kind(n) == "JSONSchemaFormat"} >= {"true"}
    assert not fake_xgr["tags"]                          # served as is, no build check


def test_turn_end_fallback(fake_xgr, caplog):
    """An xgrammar that refuses a format after triggered tags gets the single-call auto tag without the optional
    <|im_end|> (the new values kept, not the old tag), with one warning; the other modes keep the turn end."""
    fake_xgr["reject"] = _triggered_then_more
    tools = [_Tool("get_weather", WEATHER)]
    with caplog.at_level(logging.WARNING, logger=st.__name__):
        one = st.build(tools, "auto", _params_of, single_call=True)
        again = st.build(tools, "auto", _params_of, single_call=True)
        required, forced = st.build(tools, "required", _params_of), st.build(tools, "forced", _params_of)
    for t in (one, again):
        main, turn_end = _parts(t)
        assert _kind(main) == "TriggeredTagsFormat" and main.stop_after_first and not turn_end
        assert any(_kind(n) == "GrammarFormat" for n in _walk(t))
    assert _parts(required)[1] and _parts(forced)[1]
    said = [r.getMessage() for r in caplog.records]
    assert len([m for m in said if "rejects an optional '<|im_end|>'" in m]) == 1
    assert not [m for m in said if "legacy tag" in m]


def test_whole_tag_fallback(fake_xgr, caplog):
    tools = [_Tool("get_weather", WEATHER), _Tool("f", WEATHER, strict=False)]
    tag = st.build(tools, "required", _params_of)
    assert any(_kind(n) == "GrammarFormat" for n in _walk(tag)) and len(fake_xgr["tags"]) == 1
    assert json.loads(fake_xgr["tags"][0])["type"] == "StructuralTag"
    st.build(tools, "required", _params_of)
    assert len(fake_xgr["tags"]) == 1                    # remembered per tag
    fake_xgr["tag_fail"] = True
    with caplog.at_level(logging.WARNING, logger=st.__name__):
        tag = st.build(tools, "auto", _params_of)
        tag2 = st.build(tools, "auto", _params_of)
    for t in (tag, tag2):
        nodes = list(_walk(t))
        assert not [n for n in nodes if _kind(n) == "GrammarFormat"]
        assert {n.pattern for n in nodes if _kind(n) == "RegexFormat"} == {st.LEGACY_KWARG_NAME}
    assert len([r for r in caplog.records if "cannot build the tag" in r.getMessage()]) == 1
