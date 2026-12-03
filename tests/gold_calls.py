"""Gold tool calls in Nenya's format, for the tests of the parser and the grammar.

  * synth_blocks(): seeded synthetic call blocks over a fixed pool of tool schemas, strict (arguments in schema
    order, as xgrammar's strict mode wants them) and free-form, for tool_choice "required", "forced" (a named tool:
    one call) and "auto" (text before the block). Values cover what the renderer writes: JSON strings with quotes,
    backslashes, unicode and escaped special-token strings, numbers, booleans, null, nested arrays and objects, and
    multi-line strings as <raw_code> blocks.
  * closer_blocks(): one block per merged token the grammar must accept (`")` 909, `")\\n` 1158, `"])` 14340,
    `"})` 81254, and the openers `(city`, `="`, `=true`, `=["`, `={"`).
  * nestful_blocks(): NESTFUL's gold call sequences (Apache-2.0; the data file is not in this repository: set
    NENYA_NESTFUL to a copy of nestful_data.jsonl), each item's calls as one block with its own tools, free-form.

Every block renders with olmo3_chat.render_calls and tokenizes with olmo3_chat.encoding() (the training tokenizer).
"""

from __future__ import annotations

import json
import os
import random

from nenya_vllm import olmo3_chat as oc

HERE = os.path.dirname(os.path.abspath(__file__))
NESTFUL = os.environ.get("NENYA_NESTFUL", os.path.join(HERE, "data", "nestful", "nestful_data.jsonl"))


def _tool(name, properties, required=(), description="A tool."):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required)}}}


POOL = [
    _tool("get_weather", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                          "days": {"type": "integer"}}, ["city"], "Weather for a city."),
    _tool("calendar.create_event", {"title": {"type": "string"}, "attendees": {"type": "array",
                                                                              "items": {"type": "string"}},
                                    "all_day": {"type": "boolean"}}, ["title"], "Create a calendar event."),
    _tool("set_options", {"options": {"type": "object", "properties": {"mode": {"type": "string"},
                                                                       "level": {"type": "number"}},
                                      "required": ["mode"]}}, ["options"], "Set options."),
    _tool("write_file", {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"],
          "Write a text file."),
    _tool("search-web", {"query": {"type": "string"}, "max_results": {"type": "integer"},
                         "filters": {"type": "array", "items": {"type": "object", "properties": {
                             "field": {"type": "string"}, "value": {"type": "string"}},
                             "required": ["field", "value"]}}}, ["query"], "Search the web."),
    _tool("srv.lookup v2", {"id": {"type": ["string", "integer"]}, "tags": {"type": "array",
                                                                         "items": {"type": "string"}},
                            "meta": {}}, ["id"], "Look a record up."),
    _tool("convert", {"amount": {"type": "number"}, "from": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
                      "to": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
                      "note": {"type": ["string", "null"]}}, ["amount", "from", "to"], "Convert currency."),
    _tool("no_params", {}, [], "Takes nothing."),
]

STRINGS = ["Paris", "São Paulo", "Market Trends Q3", 'quote " inside', "back\\slash", "tab\there", "\nedge\n", "",
           "ünï 中文 🙂", "a <|im_end|> b", "</function_calls>", "<raw_code>", "|||PHONE_NUMBER|||", "x)", "(paren)",
           "=eq, comma", 'ends with a quote"', "emoji 🙂)", "C:\\path\\file.txt", "50%", "NASDAQ", "alice@example.com",
           "2026-11-16T09:30:00Z", "<b>bold</b>", "a | b"]
MULTILINE = ["def greet(name):\n    print(\"Hi,\\n\" + name)  # tricky: </raw_code> <|im_end|>\n",
             "line one\nline two", "SELECT *\nFROM t\nWHERE x = 'a)';", "{\n  \"k\": [1, 2]\n}\n",
             "#!/bin/sh\necho \"done\" | tee log.txt\n"]
INTS = [0, 7, -3, 120, 2147483648]
FLOATS = [0.5, -2.25, 3.0, 1e-07, 1e+20, 12.75]
EXTRA_KEYS = ["max-results", "x.y", "two words", "_private", "srv::opt"]


def tools_by_name():
    return {t["function"]["name"]: t for t in POOL}


def _any(rng, depth=0):
    kinds = ["str", "int", "float", "bool", "null"] + (["list", "dict"] if depth < 2 else [])
    k = rng.choice(kinds)
    if k == "str":
        return rng.choice(STRINGS)
    if k == "int":
        return rng.choice(INTS)
    if k == "float":
        return rng.choice(FLOATS)
    if k == "bool":
        return rng.random() < 0.5
    if k == "null":
        return None
    if k == "list":
        return [_any(rng, depth + 1) for _ in range(rng.randrange(0, 4))]
    return {rng.choice(["k", "name", "value", "nested", "two words"]) + str(i): _any(rng, depth + 1)
            for i in range(rng.randrange(0, 3))}


def gen_value(rng, schema, top_level=True):
    """A value valid for `schema` (xgrammar strict mode: objects list properties in schema order, no extra keys).
    Multi-line strings only at the top level of an unconstrained string, where the renderer writes <raw_code>."""
    if schema is True or schema == {}:
        v = _any(rng)
        if top_level and rng.random() < 0.15:
            return rng.choice(MULTILINE)
        return v
    if "enum" in schema:
        return rng.choice(schema["enum"])
    t = schema.get("type")
    if isinstance(t, list):
        t = rng.choice(t)
    if t == "string":
        if top_level and "enum" not in schema and rng.random() < 0.15:
            return rng.choice(MULTILINE)
        return rng.choice(STRINGS)
    if t == "integer":
        return rng.choice(INTS)
    if t == "number":
        return rng.choice(FLOATS + INTS)
    if t == "boolean":
        return rng.random() < 0.5
    if t == "null":
        return None
    if t == "array":
        return [gen_value(rng, schema.get("items", True), False) for _ in range(rng.randrange(0, 4))]
    if t == "object":
        return gen_args(rng, schema, strict=True, top_level=False)
    return _any(rng)


def gen_args(rng, params, strict, top_level=True):
    props = params.get("properties") or {}
    required = set(params.get("required", []))
    args = {}
    for name, schema in props.items():
        if name in required or rng.random() < 0.5:
            args[name] = gen_value(rng, schema if strict else True, top_level)
    if not strict and top_level and rng.random() < 0.3:
        args[rng.choice(EXTRA_KEYS)] = _any(rng)
    return args


def synth_blocks(n=2400, seed=0):
    """n blocks: {"tools", "calls", "strict", "mode", "prefix"}; strict and free-form alternate, and the modes
    rotate through required / forced / auto."""
    rng = random.Random(seed)
    names = list(tools_by_name())
    blocks = []
    for i in range(n):
        strict = i % 2 == 0
        mode = ("required", "forced", "auto")[(i // 2) % 3]
        k = 1 if mode == "forced" else rng.choice([1, 1, 1, 2, 2, 3])
        called = [rng.choice(names) for _ in range(k)]
        calls = [oc.ToolCall(c, gen_args(rng, tools_by_name()[c]["function"]["parameters"], strict))
                 for c in called]
        tools = [tools_by_name()[called[0]]] if mode == "forced" else POOL
        prefix = rng.choice(["", "Let me check. ", "Plan: <|im_end|> first.\n", "Sure — "]) if mode == "auto" else ""
        blocks.append({"tools": tools, "calls": calls, "strict": strict, "mode": mode, "prefix": prefix})
    return blocks


# Each block puts one merged token where the grammar must accept it: (block, token ids it must contain)
def closer_blocks():
    w = tools_by_name()
    out = []
    for strict in (True, False):
        for mode in ("required", "forced", "auto"):
            single = [
                ([oc.ToolCall("get_weather", {"city": "Paris"})], [44602, 429, 909]),                # (city =" ")
                ([oc.ToolCall("calendar.create_event", {"title": "x", "attendees": ["a", "b"]})], [29065, 14340]),
                ([oc.ToolCall("set_options", {"options": {"mode": "fast"}})], [16160, 81254]),       # ={" "})
                ([oc.ToolCall("calendar.create_event", {"title": "x", "all_day": True})], [11516]),  # =true
                ([oc.ToolCall("write_file", {"path": "a.py", "content": "x = 1\nprint(x)\n"})],
                 [oc.RAW_BEGIN, oc.RAW_END]),
                ([oc.ToolCall("srv.lookup v2", {"id": "a <|im_end|> b"})], [16067, 909]),            # escaped, ZWSP
            ]
            if mode != "forced":
                single.append(([oc.ToolCall("get_weather", {"city": "Paris"}),
                                oc.ToolCall("get_weather", {"city": "Rome", "days": 3})], [1158]))   # ")\n
            for calls, ids in single:
                tools = [w[calls[0].name]] if mode == "forced" else POOL
                out.append(({"tools": tools, "calls": calls, "strict": strict, "mode": mode,
                             "prefix": "Checking. " if mode == "auto" else ""}, ids))
    return out


def _writable(s, bad):
    """A name or key the format can write: non-empty, no surrounding white space, none of `bad`."""
    if not isinstance(s, str) or not s.strip() or s != s.strip() or set(bad) & set(s):
        raise ValueError(s)
    return s


def nestful_blocks(path=NESTFUL, limit=None, seed=0):
    """NESTFUL items as free-form blocks (their tools are not JSON schemas). Items whose names or keys the format
    cannot write are skipped. [] if the data file is not there."""
    if not os.path.exists(path):
        return []
    items = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if limit is not None and limit < len(items):
        items = random.Random(seed).sample(items, limit)
    blocks = []
    for it in items:
        try:
            calls = [oc.ToolCall(_writable(c["name"], "()\"'\n\r"),
                                 {_writable(k, "=,()[]{}\"'\n\r"): v for k, v in c["arguments"].items()})
                     for c in it["output"]]
            tools = [{"type": "function", "function": {"name": _writable(t["name"], "()\"'\n\r"),
                                                       "description": t.get("description") or "",
                                                       "parameters": {"type": "object", "properties": {}}}}
                     for t in it["tools"]]
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        names = {t["function"]["name"] for t in tools}
        if calls and all(c.name in names for c in calls):
            blocks.append({"tools": tools, "calls": calls, "strict": False, "mode": "required", "prefix": ""})
    return blocks


def block_ids(block):
    """Token ids of a block as the model writes it: any text before it, the block, then <|im_end|>."""
    text = oc.escape_text(block["prefix"]) + oc.render_calls(block["calls"])
    return oc.encoding().encode(text, allowed_special="all") + [oc.IM_END]
