"""The gold calls of tests/gold_calls.py (CPU): they render in Nenya's format, parse back unchanged, follow their
schemas the way xgrammar's strict mode reads them, and hold the merged tokens the grammar tests rely on.

    pytest -q tests/test_gold_calls.py
"""

import gold_calls as gc

from nenya_vllm import olmo3_chat as oc


def _valid(value, schema):
    """value matches schema the way xgrammar's strict mode reads it (properties in schema order, no extra keys)."""
    if schema is True or schema == {}:
        return True
    if "enum" in schema:
        return value in schema["enum"]
    types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    checks = {"string": lambda v: isinstance(v, str), "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
              "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
              "boolean": lambda v: isinstance(v, bool), "null": lambda v: v is None,
              "array": lambda v: isinstance(v, list) and all(_valid(x, schema.get("items", True)) for x in v),
              "object": lambda v: isinstance(v, dict) and _valid_args(v, schema)}
    return any(checks[t](value) for t in types)


def _valid_args(args, params):
    props = params.get("properties") or {}
    order = [k for k in props if k in args]
    return (list(args) == order and set(params.get("required", [])) <= set(args)
            and all(_valid(v, props[k]) for k, v in args.items()))


def test_synthetic_blocks_round_trip_and_follow_schemas():
    blocks = gc.synth_blocks()
    assert sum(len(b["calls"]) for b in blocks) >= 3000
    assert {(b["mode"], b["strict"]) for b in blocks} == {(m, s) for m in ("required", "forced", "auto")
                                                          for s in (True, False)}
    tools = gc.tools_by_name()
    seen_raw = seen_escape = 0
    for b in blocks:
        text = oc.escape_text(b["prefix"]) + oc.render_calls(b["calls"])
        turn = oc.parse_assistant(text)
        assert not turn.errors and [(c.name, c.arguments) for c in turn.tool_calls] == \
            [(c.name, c.arguments) for c in b["calls"]], text
        assert turn.content == b["prefix"].strip()
        if b["mode"] == "forced":
            assert len(b["calls"]) == 1 and [t["function"]["name"] for t in b["tools"]] == [b["calls"][0].name]
        for c in b["calls"]:
            params = tools[c.name]["function"]["parameters"]
            if b["strict"]:
                assert _valid_args(c.arguments, params), (c.name, c.arguments)
        ids = gc.block_ids(b)
        assert ids[-1] == oc.IM_END and oc.CALLS_BEGIN in ids and ids.count(oc.CALLS_END) == 1
        seen_raw += oc.RAW_BEGIN in ids
        seen_escape += 16067 in ids                     # the zero-width space of an escaped special-token string
    assert seen_raw > 100 and seen_escape > 100


def test_closer_blocks_hold_their_tokens():
    blocks = gc.closer_blocks()
    assert {b["mode"] for b, _ in blocks} == {"required", "forced", "auto"}
    for b, want in blocks:
        ids = gc.block_ids(b)
        assert set(want) <= set(ids), (b["calls"], want)
        assert not oc.parse_assistant(oc.decode(ids)).errors
    all_ids = set().union(*(set(gc.block_ids(b)) for b, _ in blocks))
    assert {909, 1158, 14340, 81254, 44602, 429, 11516, 29065, 16160, oc.RAW_BEGIN, oc.RAW_END} <= all_ids


def test_nestful_blocks():
    blocks = gc.nestful_blocks(limit=50)
    if not blocks:
        return                                          # the eval data is not next to this repo
    assert len(blocks) >= 45
    for b in blocks:
        names = {t["function"]["name"] for t in b["tools"]}
        assert all(c.name in names for c in b["calls"])
        turn = oc.parse_assistant(oc.render_calls(b["calls"]))
        assert not turn.errors and [c.arguments for c in turn.tool_calls] == [c.arguments for c in b["calls"]]
