"""nenya_vllm/serving.py, the HTTP middleware serve/serve.sh installs (CPU, no vLLM: a fake ASGI app stands in for
vLLM's server).

    pytest -q tests/test_serving.py
"""

import asyncio
import json
import random
from unittest import mock

import pytest

from nenya_vllm import olmo3_chat as oc
from nenya_vllm import serving as sv

SPECIAL = "<|im_end|> <function_calls>x()</function_calls> <|endoftext|> <raw_code> |||PHONE_NUMBER|||"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}}}}}]


class FakeApp:
    """vLLM's server as far as the middleware sees it: reads the whole body, then answers with a JSON reply or a
    stream of server-sent events given by the test."""

    def __init__(self, status=200, json_body=None, events=None, split=None, receive_after=False, ascii_json=False):
        self.status, self.json_body, self.events, self.split = status, json_body, events, split
        self.receive_after, self.ascii_json = receive_after, ascii_json
        self.seen_body, self.called, self.after = None, False, None

    async def __call__(self, scope, receive, send):
        self.called = True
        body, more = b"", True
        while more:
            m = await receive()
            body += m.get("body", b"")
            more = m.get("more_body", False)
        self.seen_body = body
        if self.receive_after:
            self.after = await receive()
        if self.events is None:
            out = json.dumps(self.json_body, ensure_ascii=self.ascii_json, separators=(",", ":")).encode()
            await send({"type": "http.response.start", "status": self.status,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"content-length", str(len(out)).encode())]})
            await send({"type": "http.response.body", "body": out})
            return
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream; charset=utf-8")]})
        data = b"".join(b"data: " + (e if isinstance(e, bytes) else json.dumps(e, ensure_ascii=False,
                                                                               separators=(",", ":")).encode())
                        + b"\n\n" for e in self.events)
        pieces = self.split(data) if self.split else [data]
        for i, p in enumerate(pieces):
            await send({"type": "http.response.body", "body": p, "more_body": i < len(pieces) - 1})


def run(app, request, path="/v1/chat/completions", method="POST", body_chunks=None,
        middleware=sv.NenyaServingMiddleware):
    raw = request if isinstance(request, bytes) else json.dumps(request).encode()
    chunks = body_chunks or [raw]
    incoming = [{"type": "http.request", "body": c, "more_body": i < len(chunks) - 1} for i, c in enumerate(chunks)]
    incoming.append({"type": "http.disconnect"})
    sent = []

    async def receive():
        return incoming.pop(0)

    async def send(m):
        sent.append(m)

    scope = {"type": "http", "method": method, "path": path, "headers": []}
    asyncio.run(middleware(app)(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start, body, sent


def chat_reply(*contents):
    return {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "nenya", "choices": [
        {"index": i, "message": {"role": "assistant", "content": c}, "finish_reason": "stop"}
        for i, c in enumerate(contents)]}


def chunk(content=None, index=0, finish=None, role=None):
    delta = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "nenya",
            "choices": [{"index": index, "delta": delta, "logprobs": None, "finish_reason": finish}]}


def stream_content(body, index=0):
    out = ""
    for event in body.split(b"\n\n"):
        if event.startswith(b"data: ") and event[6:] != b"[DONE]":
            for c in json.loads(event[6:]).get("choices", []):
                if c.get("index", 0) == index:
                    out += (c.get("delta") or {}).get("content") or ""
    return out


ESCAPED = oc.escape_text("Use " + SPECIAL + " here.")
assert ESCAPED != "Use " + SPECIAL + " here."


# ---------------------------------------------------------------------------------------------- trailing assistant
def test_trailing_assistant_refused():
    app = FakeApp(json_body=chat_reply("x"))
    start, body, _ = run(app, {"messages": [{"role": "user", "content": "Hi"},
                                            {"role": "assistant", "content": "Hello"}]})
    assert start["status"] == 400 and not app.called
    err = json.loads(body)["error"]
    assert "continue_final_message" in err["message"] and err["code"] == 400 and err["param"] == "messages"
    start, body, _ = run(app, {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}], "tools": TOOLS})
    assert start["status"] == 400 and "tool message" in json.loads(body)["error"]["message"]


REMINDER = {"role": "system", "content": "Reminder: be brief."}
CALL_TURN = {"role": "assistant", "content": None, "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}}]}


@pytest.mark.parametrize("tail", [[REMINDER], [dict(REMINDER, role="developer")], [REMINDER, REMINDER]])
def test_trailing_assistant_before_system_messages_refused(tail):
    """System and developer messages after the last assistant message go into the system turn, so the assistant turn
    still renders last (closed with <|endoftext|>, or a call turn without results): refused like [user, assistant]."""
    user, answer = {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}
    for turn, says in ((answer, "continue_final_message"), (CALL_TURN, "tool message")):
        app = FakeApp(json_body=chat_reply("x"))
        start, body, _ = run(app, {"messages": [user, turn] + tail, "tools": TOOLS})
        message = json.loads(body)["error"]["message"]
        assert start["status"] == 400 and not app.called and says in message and "system turn" in message
        assert sv.trailing_assistant_problem({"messages": [user, turn] + tail, "continue_final_message": True}) is None


def test_trailing_rule_follows_the_rendering():
    """The rule against the template: a conversation is refused exactly when its rendering puts <|endoftext|> after
    the last user/tool turn (a closed final answer) or closes a call turn that has no results, with system and
    developer messages anywhere."""
    pytest.importorskip("jinja2")
    import jinja2

    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    template = env.from_string(open(oc.TEMPLATE_PATH, encoding="utf-8").read())
    user, answer, tool = ({"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                          {"role": "tool", "content": "ok"})
    pool = [user, answer, CALL_TURN, tool, REMINDER]
    rng = random.Random(3)
    for _ in range(400):
        msgs = [user] + [rng.choice(pool) for _ in range(rng.randrange(0, 5))]
        # vLLM converts developer messages to system ones before the template; the middleware sees them raw
        rendered = template.render(messages=msgs, tools=TOOLS, add_generation_prompt=True)
        turns = [m for m in msgs if m["role"] != "system"]
        ends_closed = rendered.endswith(oc.S_EOT + oc.S_IM_START + "assistant\n")
        open_calls = turns[-1] is CALL_TURN and rendered.endswith(oc.S_CALLS_END + oc.S_IM_END + oc.S_IM_START
                                                                  + "assistant\n")
        problem = sv.trailing_assistant_problem({"messages": msgs})
        assert (problem is not None) == (ends_closed or open_calls), (msgs, rendered[-80:])
        if rng.random() < 0.5:   # the same with the system messages sent as developer messages
            dev = [dict(m, role="developer") if m["role"] == "system" else m for m in msgs]
            assert (sv.trailing_assistant_problem({"messages": dev}) is None) == (problem is None)


@pytest.mark.parametrize("request_body,path", [
    ({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hel"}],
      "continue_final_message": True, "add_generation_prompt": False}, "/v1/chat/completions"),
    ({"messages": [{"role": "user", "content": "Hi"}]}, "/v1/chat/completions"),
    ({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                   {"role": "user", "content": "More"}, {"role": "system", "content": "Be brief."}]},
     "/v1/chat/completions"),                                    # a system message after a user turn: fine
    ({"messages": [{"role": "system", "content": "Be brief."}]}, "/v1/chat/completions"),
    ({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
      "add_generation_prompt": False}, "/tokenize"),              # rendering a finished conversation is fine
    ({"messages": []}, "/v1/chat/completions"),
])
def test_allowed_requests_reach_the_app(request_body, path):
    app = FakeApp(json_body=chat_reply("ok"))
    start, _, _ = run(app, request_body, path=path)
    assert app.called and start["status"] == 200 and app.seen_body == json.dumps(request_body).encode()


def test_body_in_pieces_and_bad_json_pass_through():
    req = json.dumps({"messages": [{"role": "user", "content": "Hi " * 50}], "tools": TOOLS}).encode()
    app = FakeApp(json_body=chat_reply("ok"))
    run(app, req, body_chunks=[req[:7], req[7:100], req[100:]])
    assert app.seen_body == req
    app = FakeApp(status=400, json_body={"error": {"message": "bad json"}})
    start, body, _ = run(app, b"{not json")
    assert app.called and start["status"] == 400 and json.loads(body)["error"]["message"] == "bad json"


def test_disconnect_reaches_the_app():
    app = FakeApp(json_body=chat_reply("ok"), receive_after=True)
    run(app, {"messages": [{"role": "user", "content": "Hi"}]})
    assert app.after == {"type": "http.disconnect"}


# ---------------------------------------------------------------------------------------------- unescaping, JSON
def test_json_reply_unescaped_without_tools():
    app = FakeApp(json_body=chat_reply(ESCAPED, "plain"))
    start, body, _ = run(app, {"messages": [{"role": "user", "content": "Hi"}]})
    data = json.loads(body)
    assert [c["message"]["content"] for c in data["choices"]] == ["Use " + SPECIAL + " here.", "plain"]
    assert dict(start["headers"])[b"content-length"] == str(len(body)).encode()
    # tool_choice "none" with tools: the parser does not run either
    _, body, _ = run(FakeApp(json_body=chat_reply(ESCAPED)), {"messages": [{"role": "user", "content": "Hi"}],
                                                              "tools": TOOLS, "tool_choice": "none"})
    assert json.loads(body)["choices"][0]["message"]["content"] == "Use " + SPECIAL + " here."
    # a server that writes JSON escapes (​) instead of UTF-8
    start, body, _ = run(FakeApp(json_body=chat_reply(ESCAPED), ascii_json=True),
                         {"messages": [{"role": "user", "content": "Hi"}], "tools": []})
    assert json.loads(body)["choices"][0]["message"]["content"] == "Use " + SPECIAL + " here."


def test_json_reply_untouched_with_tools_or_errors():
    reply = chat_reply(ESCAPED)
    raw = json.dumps(reply, ensure_ascii=False, separators=(",", ":")).encode()
    _, body, _ = run(FakeApp(json_body=reply), {"messages": [{"role": "user", "content": "Hi"}], "tools": TOOLS})
    assert body == raw                                   # the tool parser unescapes these itself
    _, body, _ = run(FakeApp(json_body=chat_reply("no escapes")), {"messages": [{"role": "user", "content": "Hi"}]})
    assert body == json.dumps(chat_reply("no escapes"), separators=(",", ":")).encode()
    err = {"error": {"message": "x " + ESCAPED}}
    _, body, _ = run(FakeApp(status=400, json_body=err), {"messages": [{"role": "user", "content": "Hi"}]})
    assert json.loads(body) == err
    _, body, _ = run(FakeApp(json_body=[1, 2]), {"messages": [{"role": "user", "content": "Hi"}]})
    assert json.loads(body) == [1, 2]


# ---------------------------------------------------------------------------------------------- unescaping, streams
def test_stream_escape_split_across_chunks():
    pieces = ["Use <", oc.ZWSP, "|im_", "end|> and |", oc.ZWSP + "||PHONE_NUMBER|||", " done <"]
    events = [chunk(role="assistant", content="")] + [chunk(p) for p in pieces] + [chunk(finish="stop"), b"[DONE]"]
    _, body, _ = run(FakeApp(events=events), {"messages": [{"role": "user", "content": "Hi"}], "stream": True})
    assert stream_content(body) == oc.unescape_text("".join(pieces)) == "Use <|im_end|> and |||PHONE_NUMBER||| done <"
    assert body.endswith(b"data: [DONE]\n\n")


def test_stream_untouched_events_stay_byte_identical():
    events = [chunk(role="assistant", content=""), chunk("Hello"), chunk(" world"), chunk(finish="stop"), b"[DONE]"]
    app = FakeApp(events=events)
    _, body, _ = run(app, {"messages": [{"role": "user", "content": "Hi"}], "stream": True})
    want = b"".join(b"data: " + (e if isinstance(e, bytes) else json.dumps(e, separators=(",", ":")).encode())
                    + b"\n\n" for e in events)
    assert body == want
    # with tools the stream is not touched at all
    events = [chunk("<" + oc.ZWSP + "|im_end|>"), chunk(finish="stop"), b"[DONE]"]
    _, body, _ = run(FakeApp(events=events), {"messages": [{"role": "user", "content": "Hi"}], "tools": TOOLS,
                                              "stream": True})
    assert oc.ZWSP in stream_content(body)


def test_stream_two_choices_and_flush_without_finish_chunk():
    events = [chunk("a <", index=0), chunk("b |", index=1), chunk(oc.ZWSP + "|im_end|>", index=0),
              chunk(oc.ZWSP + "||EMAIL_ADDRESS|||", index=1), chunk(" <", index=0), b"[DONE]"]
    _, body, _ = run(FakeApp(events=events), {"messages": [{"role": "user", "content": "Hi"}], "n": 2,
                                              "stream": True})
    assert stream_content(body, 0) == "a <|im_end|> <"     # the trailing "<" comes in a chunk before [DONE]
    assert stream_content(body, 1) == "b |||EMAIL_ADDRESS|||"


@pytest.mark.parametrize("seed", range(4))
def test_stream_random_chunking(seed):
    """Any text, any chunking of the deltas and of the byte stream: the client gets unescape(full text)."""
    rng = random.Random(seed)
    words = ["plain ", "a < b ", "x | y ", "<", "|", "ünï 🙂 ", oc.escape_text("<|im_end|>"),
             oc.escape_text("|||PHONE_NUMBER|||"), oc.escape_text("</function_calls>"), "||", "<|", oc.ZWSP]
    for _ in range(40):
        text = "".join(rng.choice(words) for _ in range(rng.randrange(1, 15)))
        cuts = sorted(rng.sample(range(1, len(text)), min(len(text) - 1, rng.randrange(0, 8)))) if len(text) > 1 \
            else []
        deltas = [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]
        events = [chunk(d) for d in deltas] + [chunk(finish="length"), b"[DONE]"]

        def split(data):
            k = sorted(rng.sample(range(1, len(data)), min(len(data) - 1, 5)))
            return [data[a:b] for a, b in zip([0] + k, k + [len(data)])]

        _, body, _ = run(FakeApp(events=events, split=split), {"messages": [{"role": "user", "content": "Hi"}],
                                                               "stream": True})
        assert stream_content(body) == oc.unescape_text(text), (text, deltas)


def test_held_escape():
    assert sv.held_escape("plain") == 0 and sv.held_escape("") == 0
    assert sv.held_escape("a <") == 1 and sv.held_escape("a <" + oc.ZWSP + "|im") == 5
    assert sv.held_escape("a |") == 1
    phone = oc.escape_text("|||PHONE_NUMBER|||")
    assert sv.held_escape("x " + phone) == len(phone)    # its last "|" could start another escape: keep it whole
    assert sv.held_escape("x " + oc.escape_text("<|im_end|>")) == 0


def _held_full(text):
    """held_escape without its shortcut: the longest escape prefix at the end, widened over any whole escape that
    the cut would split."""
    best = 0
    for esc in sv.ESCAPES:
        for k in range(min(len(esc) - 1, len(text)), best, -1):
            if text.endswith(esc[:k]):
                best = k
                break
    b = len(text) - best
    moved = best > 0
    while moved:
        moved = False
        for esc in sv.ESCAPES:
            s = text.find(esc, max(0, b - len(esc) + 1))
            if 0 <= s < b < s + len(esc):
                b, moved = s, True
    return len(text) - b


_PIECES = ["a", " ", "<", "|", ">", oc.ZWSP, '"', "\\", "\n", "é🙂", "<\"", "|\"", oc.escape_text("<|im_end|>"),
           oc.escape_text("|||PHONE_NUMBER|||"), oc.escape_text("<raw_code>"), oc.escape_text("<|im_end|>")[:4],
           oc.escape_text("|||EMAIL_ADDRESS|||")[:6], " | 3 | 4 |\n", "if a < b:"]


def test_held_escape_shortcut():
    rng = random.Random(3)
    for _ in range(5000):
        text = "".join(rng.choice(_PIECES) for _ in range(rng.randrange(0, 12)))
        assert sv.held_escape(text) == _held_full(text), repr(text)


def test_stream_shortcut_same_bytes():
    """Events that cannot change pass without a parse (a "<" or "|" inside the text, not at a string's end); the
    bytes equal those of the full path (every event parsed) for random streams, chunkings and two choices."""
    rng = random.Random(4)

    def sse(obj, ascii_json):
        return b"data: " + json.dumps(obj, ensure_ascii=ascii_json, separators=(",", ":")).encode() + b"\n\n"

    def feed_all(msgs):
        u = sv.StreamUnescaper()
        return b"".join(u.feed(m, i < len(msgs) - 1) for i, m in enumerate(msgs))

    for _ in range(300):
        ascii_json = rng.random() < 0.3
        events = []
        for _ in range(rng.randrange(1, 12)):
            ch = {"index": rng.randrange(2), "delta": {"content": "".join(rng.choice(_PIECES) for _ in range(
                rng.randrange(0, 4)))}, "logprobs": None, "finish_reason": rng.choice([None, None, None, "stop"])}
            events.append(sse({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                               "choices": [ch]}, ascii_json))
        events.append(b"data: [DONE]\n\n")
        data = b"".join(events)
        if rng.random() < 0.5:
            msgs = events
        else:
            k = sorted(rng.sample(range(1, len(data)), min(len(data) - 1, rng.randrange(1, 8))))
            msgs = [data[a:b] for a, b in zip([0] + k, k + [len(data)])]
        fast = feed_all(msgs)
        with mock.patch.object(sv, "_may_change", lambda data: True):
            assert feed_all(msgs) == fast, msgs
    # the common case: a "<" or "|" inside a chunk's text is left as it is, byte for byte
    plain = [sse(chunk(t), False) for t in ("if a < b:", " | 3 | 4 |\n", "x || y")]
    assert all(not sv._may_change(e) for e in plain)
    assert sv._may_change(sse(chunk("a <"), False)) and sv._may_change(sse(chunk("b |"), False))
    assert sv._may_change(sse(chunk(oc.escape_text("<|im_end|>")), True))      # the space as a JSON escape


# ---------------------------------------------------------------------------------------------- the call guard
BROKEN = ("<function_calls>get_service_providers(province_id=1, is_cleaning_home=true, is_cleaning_office=true, "
          "is_cleaning_home=true, is_cleaning_off")
CALLED = {"id": "chatcmpl-2", "object": "chat.completion", "created": 1, "model": "nenya", "choices": [
    {"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
     "finish_reason": "tool_calls"}]}


class SeqApp(FakeApp):
    """Answers each call with the next reply of `replies`; records every request body it read."""

    def __init__(self, replies, **kw):
        super().__init__(**kw)
        self.replies, self.bodies = list(replies), []

    async def __call__(self, scope, receive, send):
        self.json_body = self.replies.pop(0)
        await super().__call__(scope, receive, send)
        self.bodies.append(json.loads(self.seen_body))
        assert dict(scope["headers"])[b"content-length"] == str(len(self.seen_body)).encode()


def guarded(app, request, **kw):
    return run(app, request, middleware=lambda a: sv.NenyaServingMiddleware(a, call_guard=True, **kw))


def test_07_guard_request_settings():
    base = {"messages": [{"role": "user", "content": "Hi"}], "tools": TOOLS}
    assert sv.guard_request(base) == dict(base, temperature=0.0, max_tokens=2048)
    assert sv.guard_request(dict(base, temperature=0.8))["temperature"] == 0.8      # the client's settings are kept
    assert "temperature" not in sv.guard_request(dict(base, top_p=0.9))
    assert sv.guard_request(dict(base, max_tokens=100))["max_tokens"] == 100
    assert "max_tokens" not in sv.guard_request(dict(base, max_completion_tokens=50))
    assert "max_tokens" not in sv.guard_request(base, max_tokens=0)
    assert sv.guard_request({"messages": base["messages"]}) is None                  # no tools: chat stays sampled
    assert sv.guard_request(dict(base, tool_choice="none")) is None
    assert sv.broken_call(chat_reply(BROKEN)) and not sv.broken_call(CALLED)
    assert not sv.broken_call(chat_reply("It is sunny in Paris.")) and not sv.broken_call(None)


def test_07_guard_retries_a_broken_call_once():
    req = {"messages": [{"role": "user", "content": "Find cleaners"}], "tools": TOOLS}
    app = SeqApp([chat_reply(BROKEN), CALLED])
    start, body, _ = guarded(app, req)
    assert json.loads(body) == CALLED and dict(start["headers"])[b"x-nenya-call-guard"] == b"retried-ok"
    assert app.bodies[0]["temperature"] == 0.0 and app.bodies[0]["max_tokens"] == 2048
    assert app.bodies[1]["temperature"] == 0.7 and app.bodies[1]["top_k"] == 20 and app.bodies[1]["max_tokens"] == 2048
    assert dict(start["headers"])[b"content-length"] == str(len(body)).encode()
    # the retry is broken too: the first reply goes out
    app = SeqApp([chat_reply(BROKEN), chat_reply(BROKEN + "x")])
    start, body, _ = guarded(app, req)
    assert json.loads(body) == chat_reply(BROKEN)
    assert dict(start["headers"])[b"x-nenya-call-guard"] == b"retried-kept-first"
    # a clean first reply: no retry, no header
    app = SeqApp([CALLED])
    start, body, _ = guarded(app, req)
    assert json.loads(body) == CALLED and len(app.bodies) == 1 and b"x-nenya-call-guard" not in dict(start["headers"])
    # an error reply passes through, no retry
    app = SeqApp([{"error": {"message": "bad"}}], status=400)
    start, body, _ = guarded(app, req)
    assert start["status"] == 400 and len(app.bodies) == 1


def test_07_guard_streams_and_switch():
    req = {"messages": [{"role": "user", "content": "Find cleaners"}], "tools": TOOLS, "stream": True}
    app = FakeApp(events=[chunk(BROKEN, finish="length"), b"[DONE]"])
    start, body, _ = guarded(app, req)
    sent = json.loads(app.seen_body)
    assert sent["temperature"] == 0.0 and sent["max_tokens"] == 2048 and stream_content(body) == BROKEN   # no retry
    # the guard off (the default without NENYA_CALL_GUARD=1): the request and reply pass byte for byte
    raw = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "tools": TOOLS}).encode()
    app = FakeApp(json_body=chat_reply(BROKEN))
    start, body, _ = run(app, raw)
    assert app.seen_body == raw and json.loads(body) == chat_reply(BROKEN)
    # requests without tools are not guarded: the generation config's sampling stays
    app = FakeApp(json_body=chat_reply("hello"))
    raw = json.dumps({"messages": [{"role": "user", "content": "Hi"}]}).encode()
    guarded(app, raw)
    assert app.seen_body == raw
