"""Tests for thinking-tags plugin argument passthrough and llmcore compatibility."""
from __future__ import annotations

import importlib.util
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import main as thinking_tags  # noqa: E402

REAL_LLMCORE_PATH = Path("E:/Work/GenericAgent/llmcore.py")


def _drain(gen) -> tuple[list[Any], Any]:
    chunks: list[Any] = []
    try:
        while True:
            chunks.append(next(gen))
    except StopIteration as exc:
        return chunks, exc.value


class _FakeCtx:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.handlers: list[tuple[str, Any, int]] = []
        self.cleanups: list[Any] = []

    def on(self, event: str, fn: Any, priority: int = 0) -> None:
        self.handlers.append((event, fn, priority))

    def scope(self, fn: Any) -> None:
        self.cleanups.append(fn)

    def cleanup(self) -> None:
        for fn in reversed(self.cleanups):
            fn()
        self.cleanups.clear()


# ---------------------------------------------------------------------------
# OpenAI SSE wrapper tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enabled", [True, False])
def test_openai_sse_forwards_gemini_positional_keyword_and_extra_args(enabled: bool):
    calls: list[tuple[Any, ...]] = []

    def orig(resp_lines, api_mode="chat_completions", gemini=False, *extra, **kw):
        calls.append((api_mode, gemini, extra, kw))
        text = ""
        reasoning = ""
        sig = None
        for raw in resp_lines:
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            evt = json.loads(body)
            delta = (evt.get("choices") or [{}])[0].get("delta") or {}
            if rc := delta.get("reasoning_content"):
                reasoning += rc
                yield rc
            if c := delta.get("content"):
                text += c
                yield c
            for tc in delta.get("tool_calls") or []:
                s = ((tc.get("extra_content") or {}).get("google") or {}).get(
                    "thought_signature"
                )
                if gemini and s:
                    sig = s
        blocks: list[dict[str, Any]] = []
        if reasoning:
            blocks.append({"type": "thinking", "thinking": reasoning})
        if text:
            blocks.append({"type": "text", "text": text})
        tool_block: dict[str, Any] = {
            "type": "tool_use",
            "id": "call_1",
            "name": "ping",
            "input": {"ok": True},
        }
        if sig:
            tool_block["_gemini_signature"] = sig
        blocks.append(tool_block)
        return blocks

    wrapped = thinking_tags._make_parse_openai_sse(orig, lambda: enabled)
    assert inspect.signature(wrapped) == inspect.signature(orig)
    assert wrapped.__wrapped__ is orig

    sse_lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"plan "}}]}',
        'data: {"choices":[{"delta":{"reasoning_content":"step"}}]}',
        'data: {"choices":[{"delta":{"content":"hi"}}]}',
        (
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
            '"function":{"name":"ping","arguments":"{\\"ok\\":true}"},'
            '"extra_content":{"google":{"thought_signature":"sig-sse-1"}}}]}}]}'
        ),
        "data: [DONE]",
    ]

    # 1. Positional gemini=True + extra positional & keyword args
    chunks, blocks = _drain(
        wrapped(sse_lines, "chat_completions", True, "extra_pos", trace="t1")
    )
    assert calls[-1] == ("chat_completions", True, ("extra_pos",), {"trace": "t1"})
    if enabled:
        assert "".join(chunks) == "<thinking>plan step</thinking>hi"
    else:
        assert "".join(chunks) == "plan stephi"
    assert blocks == [
        {"type": "thinking", "thinking": "plan step"},
        {"type": "text", "text": "hi"},
        {
            "type": "tool_use",
            "id": "call_1",
            "name": "ping",
            "input": {"ok": True},
            "_gemini_signature": "sig-sse-1",
        },
    ]

    # 2. Keyword gemini=True (with explicit api_mode)
    chunks2, blocks2 = _drain(
        wrapped(sse_lines, "chat_completions", gemini=True, extra_kw=42)
    )
    assert calls[-1] == ("chat_completions", True, (), {"extra_kw": 42})
    assert blocks2[-1]["_gemini_signature"] == "sig-sse-1"
    if enabled:
        assert "".join(chunks2) == "<thinking>plan step</thinking>hi"

    # 3. Keyword gemini=True (with default api_mode)
    chunks3, blocks3 = _drain(wrapped(sse_lines, gemini=True))
    assert calls[-1] == ("chat_completions", True, (), {})
    assert blocks3[-1]["_gemini_signature"] == "sig-sse-1"
    if enabled:
        assert "".join(chunks3) == "<thinking>plan step</thinking>hi"


def test_openai_sse_native_passthrough_forwards_args():
    seen: list[tuple[Any, ...]] = []

    def native_orig(resp_lines, api_mode="chat_completions", gemini=False, *extra, **kw):
        seen.append((api_mode, gemini, extra, kw))
        yield "<thinking>already</thinking>ok"
        return [{"type": "tool_use", "id": "c1", "name": "f", "input": {}, "_gemini_signature": "sig-n"}]

    wrapped = thinking_tags._make_parse_openai_sse(native_orig, lambda: True)
    chunks, blocks = _drain(wrapped([], "chat_completions", True, "p", k=1))
    assert seen == [("chat_completions", True, ("p",), {"k": 1})]
    assert chunks == ["<thinking>already</thinking>ok"]
    assert blocks[0]["_gemini_signature"] == "sig-n"


def test_openai_sse_legacy_two_arg_orig_compat():
    seen: list[str] = []

    def legacy_orig(resp_lines, api_mode="chat_completions"):
        seen.append(api_mode)
        for raw in resp_lines:
            evt = json.loads(raw[5:].strip())
            delta = evt["choices"][0]["delta"]
            if "reasoning_content" in delta:
                yield delta["reasoning_content"]
            if "content" in delta:
                yield delta["content"]
        return [{"type": "text", "text": "done"}]

    wrapped = thinking_tags._make_parse_openai_sse(legacy_orig, lambda: True)
    assert inspect.signature(wrapped) == inspect.signature(legacy_orig)
    lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"r"}}]}',
        'data: {"choices":[{"delta":{"content":"done"}}]}',
    ]
    chunks1, blocks1 = _drain(wrapped(lines))
    chunks2, blocks2 = _drain(wrapped(lines, "chat_completions"))
    assert seen == ["chat_completions", "chat_completions"]
    assert "".join(chunks1) == "<thinking>r</thinking>done"
    assert "".join(chunks2) == "<thinking>r</thinking>done"
    assert blocks1 == blocks2 == [{"type": "text", "text": "done"}]


# ---------------------------------------------------------------------------
# OpenAI JSON wrapper tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enabled", [True, False])
def test_openai_json_forwards_gemini_positional_keyword_and_extra_args(enabled: bool):
    calls: list[tuple[Any, ...]] = []

    def orig(data, api_mode="chat_completions", gemini=False, *extra, **kw):
        calls.append((api_mode, gemini, extra, kw))
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        blocks: list[dict[str, Any]] = []
        if rc := msg.get("reasoning_content"):
            blocks.append({"type": "thinking", "thinking": rc})
        if content := msg.get("content"):
            blocks.append({"type": "text", "text": content})
            yield content
        for tc in msg.get("tool_calls") or []:
            tb: dict[str, Any] = {
                "type": "tool_use",
                "id": tc["id"],
                "name": tc["function"]["name"],
                "input": json.loads(tc["function"]["arguments"]),
            }
            sig = ((tc.get("extra_content") or {}).get("google") or {}).get(
                "thought_signature"
            )
            if gemini and sig:
                tb["_gemini_signature"] = sig
            blocks.append(tb)
        return blocks

    wrapped = thinking_tags._make_parse_openai_json(orig, lambda: enabled)
    assert inspect.signature(wrapped) == inspect.signature(orig)
    assert wrapped.__wrapped__ is orig

    payload = {
        "choices": [
            {
                "message": {
                    "reasoning_content": "think json",
                    "content": "answer",
                    "tool_calls": [
                        {
                            "id": "call_j1",
                            "function": {"name": "lookup", "arguments": '{"k":"v"}'},
                            "extra_content": {
                                "google": {"thought_signature": "sig-json-1"}
                            },
                        }
                    ],
                }
            }
        ]
    }

    chunks, blocks = _drain(
        wrapped(payload, "chat_completions", True, "pos_extra", flag=True)
    )
    assert calls[-1] == ("chat_completions", True, ("pos_extra",), {"flag": True})
    if enabled:
        assert "".join(chunks) == "<thinking>think json</thinking>answer"
    else:
        assert "".join(chunks) == "answer"
    assert blocks == [
        {"type": "thinking", "thinking": "think json"},
        {"type": "text", "text": "answer"},
        {
            "type": "tool_use",
            "id": "call_j1",
            "name": "lookup",
            "input": {"k": "v"},
            "_gemini_signature": "sig-json-1",
        },
    ]

    # Keyword gemini=True (explicit and default api_mode)
    chunks2, blocks2 = _drain(wrapped(payload, "chat_completions", gemini=True, x=9))
    assert calls[-1] == ("chat_completions", True, (), {"x": 9})
    assert blocks2[-1]["_gemini_signature"] == "sig-json-1"
    if enabled:
        assert "".join(chunks2) == "<thinking>think json</thinking>answer"

    chunks3, blocks3 = _drain(wrapped(payload, gemini=True))
    assert calls[-1] == ("chat_completions", True, (), {})
    assert blocks3[-1]["_gemini_signature"] == "sig-json-1"


def test_openai_json_native_and_nondict_passthrough_forward_args():
    seen: list[tuple[Any, ...]] = []

    def native_orig(data, api_mode="chat_completions", gemini=False, *extra, **kw):
        seen.append(("native", data, api_mode, gemini, extra, kw))
        yield "<thinking>x</thinking>y"
        return [{"type": "text", "text": "y"}]

    def plain_orig(data, api_mode="chat_completions", gemini=False, *extra, **kw):
        seen.append(("plain", data, api_mode, gemini, extra, kw))
        yield "raw"
        return [{"type": "text", "text": "raw"}]

    w_native = thinking_tags._make_parse_openai_json(native_orig, lambda: True)
    c1, b1 = _drain(w_native({}, "chat_completions", True, "e1", k=2))
    assert c1 == ["<thinking>x</thinking>y"]
    assert b1 == [{"type": "text", "text": "y"}]

    w_plain = thinking_tags._make_parse_openai_json(plain_orig, lambda: True)
    c2, b2 = _drain(w_plain(["not-a-dict"], "responses", False, "e2", k=3))
    assert c2 == ["raw"]
    assert b2 == [{"type": "text", "text": "raw"}]

    assert seen == [
        ("native", {}, "chat_completions", True, ("e1",), {"k": 2}),
        ("plain", ["not-a-dict"], "responses", False, ("e2",), {"k": 3}),
    ]


def test_openai_json_legacy_two_arg_orig_compat():
    seen: list[str] = []

    def legacy_orig(data, api_mode="chat_completions"):
        seen.append(api_mode)
        yield data["choices"][0]["message"]["content"]
        return [{"type": "text", "text": "ok"}]

    wrapped = thinking_tags._make_parse_openai_json(legacy_orig, lambda: True)
    assert inspect.signature(wrapped) == inspect.signature(legacy_orig)
    payload = {"choices": [{"message": {"reasoning_content": "r", "content": "ok"}}]}
    chunks1, blocks1 = _drain(wrapped(payload))
    chunks2, blocks2 = _drain(wrapped(payload, "chat_completions"))
    assert seen == ["chat_completions", "chat_completions"]
    assert "".join(chunks1) == "<thinking>r</thinking>ok"
    assert "".join(chunks2) == "<thinking>r</thinking>ok"
    assert blocks1 == blocks2 == [
        {"type": "thinking", "thinking": "r"},
        {"type": "text", "text": "ok"},
    ]


# ---------------------------------------------------------------------------
# Claude SSE / JSON and fast_ask passthrough tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enabled", [True, False])
def test_claude_sse_forwards_extra_args_and_preserves_signature(enabled: bool):
    calls: list[tuple[Any, ...]] = []

    def orig(resp_lines, *extra, **kw):
        calls.append((extra, kw))
        blocks: list[dict[str, Any]] = []
        cur = None
        for raw in resp_lines:
            evt = json.loads(raw[5:].strip())
            et = evt["type"]
            if et == "content_block_start":
                cb = evt["content_block"]
                if cb["type"] == "thinking":
                    cur = {"type": "thinking", "thinking": "", "signature": ""}
                elif cb["type"] == "text":
                    cur = {"type": "text", "text": ""}
            elif et == "content_block_delta":
                d = evt["delta"]
                if d["type"] == "thinking_delta":
                    cur["thinking"] += d["thinking"]
                    yield d["thinking"]
                elif d["type"] == "signature_delta":
                    cur["signature"] += d["signature"]
                elif d["type"] == "text_delta":
                    cur["text"] += d["text"]
                    yield d["text"]
            elif et == "content_block_stop" and cur is not None:
                blocks.append(cur)
                cur = None
        return blocks

    wrapped = thinking_tags._make_parse_claude_sse(orig, lambda: enabled)
    assert inspect.signature(wrapped) == inspect.signature(orig)
    sse = [
        'data: {"type":"content_block_start","content_block":{"type":"thinking"}}',
        'data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"ponder"}}',
        'data: {"type":"content_block_delta","delta":{"type":"signature_delta","signature":"sig-claude-sse"}}',
        'data: {"type":"content_block_stop"}',
        'data: {"type":"content_block_start","content_block":{"type":"text"}}',
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"final"}}',
        'data: {"type":"content_block_stop"}',
    ]

    chunks, blocks = _drain(wrapped(sse, "pos1", opt="val"))
    assert calls == [(("pos1",), {"opt": "val"})]
    if enabled:
        assert "".join(chunks) == "<thinking>ponder</thinking>final"
    else:
        assert "".join(chunks) == "ponderfinal"
    assert blocks == [
        {"type": "thinking", "thinking": "ponder", "signature": "sig-claude-sse"},
        {"type": "text", "text": "final"},
    ]


@pytest.mark.parametrize("enabled", [True, False])
def test_claude_json_forwards_extra_args_and_preserves_signature(enabled: bool):
    calls: list[tuple[Any, ...]] = []

    def orig(data, *extra, **kw):
        calls.append((extra, kw))
        if not isinstance(data, dict):
            yield "nondict"
            return [{"type": "text", "text": "nondict"}]
        if data.get("type") == "error":
            yield "err"
            return [{"type": "text", "text": "err"}]
        for b in data.get("content", []):
            if b["type"] == "thinking":
                yield ""
            elif b["type"] == "text":
                yield b["text"]
        return data.get("content", [])

    wrapped = thinking_tags._make_parse_claude_json(orig, lambda: enabled)
    assert inspect.signature(wrapped) == inspect.signature(orig)

    data = {
        "content": [
            {"type": "thinking", "thinking": "deep", "signature": "sig-claude-json"},
            {"type": "text", "text": "reply"},
        ]
    }
    chunks, blocks = _drain(wrapped(data, "p1", kw1=True))
    assert calls[-1] == (("p1",), {"kw1": True})
    if enabled:
        assert "".join(chunks) == "<thinking>deep</thinking>reply"
    else:
        assert "".join(chunks) == "reply"
    assert blocks == data["content"]

    # Error / non-dict passthrough branches also forward args
    err_chunks, err_blocks = _drain(wrapped({"type": "error"}, "p2", kw2=2))
    assert calls[-1] == (("p2",), {"kw2": 2})
    assert err_chunks == ["err"]
    assert err_blocks == [{"type": "text", "text": "err"}]

    nd_chunks, nd_blocks = _drain(wrapped("raw", "p3", kw3=3))
    assert calls[-1] == (("p3",), {"kw3": 3})
    assert nd_chunks == ["nondict"]
    assert nd_blocks == [{"type": "text", "text": "nondict"}]


@pytest.mark.parametrize("enabled", [True, False])
def test_fast_ask_forwards_positional_keyword_and_extra_args(enabled: bool):
    calls: list[tuple[Any, ...]] = []

    def orig(prompt, cfg_name, *extra, **kw):
        calls.append((prompt, cfg_name, extra, kw))
        return "<thinking>secret</thinking>\nResult"

    wrapped = thinking_tags._make_fast_ask(orig, lambda: enabled)
    assert inspect.signature(wrapped) == inspect.signature(orig)
    assert wrapped.__wrapped__ is orig

    out1 = wrapped("hi", "cfg1")
    out2 = wrapped("hi", "cfg1", "extra_p", timeout=15)
    out3 = wrapped(prompt="hi", cfg_name="cfg2", retries=2)

    assert calls == [
        ("hi", "cfg1", (), {}),
        ("hi", "cfg1", ("extra_p",), {"timeout": 15}),
        ("hi", "cfg2", (), {"retries": 2}),
    ]
    expected = "Result" if enabled else "<thinking>secret</thinking>\nResult"
    assert out1 == out2 == out3 == expected


# ---------------------------------------------------------------------------
# Real GenericAgent llmcore.py offline verification
# ---------------------------------------------------------------------------


def _load_real_llmcore():
    if not REAL_LLMCORE_PATH.is_file():
        pytest.skip(f"Real llmcore not found at {REAL_LLMCORE_PATH}")
    spec = importlib.util.spec_from_file_location("_real_llmcore_test", REAL_LLMCORE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeHTTPResponse:
    def __init__(self, *, lines: list[bytes] | None = None, json_data: Any = None):
        self.status_code = 200
        self.headers: dict[str, str] = {}
        self.text = ""
        self._lines = lines or []
        self._json = json_data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def iter_lines(self):
        yield from self._lines

    def json(self):
        return self._json


@pytest.fixture()
def patched_real_llmcore(monkeypatch):
    mod = _load_real_llmcore()
    orig_fns = {
        "_parse_claude_json": mod._parse_claude_json,
        "_parse_claude_sse": mod._parse_claude_sse,
        "_parse_openai_json": mod._parse_openai_json,
        "_parse_openai_sse": mod._parse_openai_sse,
        "fast_ask": mod.fast_ask,
        "NativeClaudeSession.ask": mod.NativeClaudeSession.ask,
    }
    monkeypatch.setitem(sys.modules, "llmcore", mod)
    ctx = _FakeCtx()
    thinking_tags.apply(ctx)
    try:
        yield mod, ctx, orig_fns
    finally:
        ctx.cleanup()
        assert mod._parse_claude_json is orig_fns["_parse_claude_json"]
        assert mod._parse_claude_sse is orig_fns["_parse_claude_sse"]
        assert mod._parse_openai_json is orig_fns["_parse_openai_json"]
        assert mod._parse_openai_sse is orig_fns["_parse_openai_sse"]
        assert mod.fast_ask is orig_fns["fast_ask"]
        assert mod.NativeClaudeSession.ask is orig_fns["NativeClaudeSession.ask"]


def _make_oai_sess(mod, *, model: str, stream: bool, api_mode: str = "chat_completions"):
    return mod.NativeOAISession(
        {
            "apikey": "test-key",
            "apibase": "https://example.invalid/v1",
            "model": model,
            "stream": stream,
            "api_mode": api_mode,
            "max_retries": 0,
        }
    )


def test_real_llmcore_openai_stream_gemini_sse_and_signature_roundtrip(
    patched_real_llmcore, monkeypatch
):
    mod, _, _ = patched_real_llmcore
    sse_bytes = [
        b'data: {"choices":[{"delta":{"reasoning_content":"check weather"}}]}',
        b'data: {"choices":[{"delta":{"content":"Calling tool"}}]}',
        (
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_g1",'
            b'"function":{"name":"get_weather","arguments":"{\\"city\\":\\"NYC\\"}"},'
            b'"extra_content":{"google":{"thought_signature":"sig-real-sse"}}}]}}]}'
        ),
        (
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":1,'
            b'"function":{"arguments":"{\\"unit\\":\\"c\\"}"}}]}}]}'
        ),
        b"data: [DONE]",
    ]
    monkeypatch.setattr(
        mod.requests,
        "post",
        lambda *a, **k: _FakeHTTPResponse(lines=sse_bytes),
    )

    sess = _make_oai_sess(mod, model="gemini-2.5-pro", stream=True)
    # Direct _openai_stream path (llmcore.py:599 calls _parse_openai_sse(r.iter_lines(), api_mode, gemini))
    chunks, blocks = _drain(
        mod._openai_stream(sess, [{"role": "user", "content": "hi"}], gemini=True)
    )
    assert "".join(chunks) == "<thinking>check weather</thinking>Calling tool"
    assert blocks == [
        {"type": "thinking", "thinking": "check weather"},
        {"type": "text", "text": "Calling tool"},
        {
            "type": "tool_use",
            "id": "call_g1",
            "name": "get_weather",
            "input": {"city": "NYC"},
            "_gemini_signature": "sig-real-sse",
        },
        {
            "type": "tool_use",
            "id": "",
            "name": "",
            "input": {"unit": "c"},
        },
    ]

    # Full NativeOAISession.ask path + history signature roundtrip via _msgs_claude2oai
    sess2 = _make_oai_sess(mod, model="gemini-2.5-pro", stream=True)
    ask_chunks, resp = _drain(
        sess2.ask({"role": "user", "content": [{"type": "text", "text": "hi"}]})
    )
    assert "".join(ask_chunks) == "<thinking>check weather</thinking>Calling tool"
    assert resp.thinking == "check weather"
    assert resp.content == "Calling tool"
    assert len(resp.tool_calls) == 2
    oai_msgs = mod._msgs_claude2oai(sess2.history, gemini=True)
    assistant_msg = [m for m in oai_msgs if m["role"] == "assistant"][-1]
    assert assistant_msg["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-real-sse"}
    }


def test_real_llmcore_openai_stream_gemini_json(patched_real_llmcore, monkeypatch):
    mod, _, _ = patched_real_llmcore
    json_body = {
        "choices": [
            {
                "message": {
                    "reasoning_content": "plan json",
                    "content": "done json",
                    "tool_calls": [
                        {
                            "id": "call_gj",
                            "function": {"name": "search", "arguments": '{"q":"abc"}'},
                            "extra_content": {
                                "google": {"thought_signature": "sig-real-json"}
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    monkeypatch.setattr(
        mod.requests,
        "post",
        lambda *a, **k: _FakeHTTPResponse(json_data=json_body),
    )

    sess = _make_oai_sess(mod, model="gemini-2.5-pro", stream=False)
    chunks, blocks = _drain(
        mod._openai_stream(sess, [{"role": "user", "content": "hi"}], gemini=True)
    )
    assert "".join(chunks) == "<thinking>plan json</thinking>done json"
    assert blocks == [
        {"type": "thinking", "thinking": "plan json"},
        {"type": "text", "text": "done json"},
        {
            "type": "tool_use",
            "id": "call_gj",
            "name": "search",
            "input": {"q": "abc"},
            "_gemini_signature": "sig-real-json",
        },
    ]


def test_real_llmcore_openai_responses_sse_and_json(patched_real_llmcore, monkeypatch):
    mod, _, _ = patched_real_llmcore
    resp_sse = [
        b'data: {"type":"response.reasoning_text.delta","delta":"think-r"}',
        b'data: {"type":"response.output_item.done","item":{"type":"reasoning"}}',
        b'data: {"type":"response.output_text.delta","delta":"hello-r"}',
        b'data: {"type":"response.completed","response":{"usage":{"input_tokens":1,"output_tokens":2}}}',
    ]
    monkeypatch.setattr(
        mod.requests, "post", lambda *a, **k: _FakeHTTPResponse(lines=resp_sse)
    )
    sess_sse = _make_oai_sess(mod, model="gpt-5", stream=True, api_mode="responses")
    c_sse, b_sse = _drain(
        mod._openai_stream(sess_sse, [{"role": "user", "content": "hi"}], gemini=False)
    )
    assert "".join(c_sse) == "<thinking>think-r</thinking>hello-r"
    assert b_sse == [
        {"type": "thinking", "thinking": "think-r"},
        {"type": "text", "text": "hello-r"},
    ]

    resp_json = {
        "status": "completed",
        "output": [
            {
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": "think-rj"}],
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "hello-rj"}],
            },
        ],
        "usage": {"input_tokens": 1, "output_tokens": 2},
    }
    monkeypatch.setattr(
        mod.requests, "post", lambda *a, **k: _FakeHTTPResponse(json_data=resp_json)
    )
    sess_json = _make_oai_sess(mod, model="gpt-5", stream=False, api_mode="responses")
    c_json, b_json = _drain(
        mod._openai_stream(sess_json, [{"role": "user", "content": "hi"}], gemini=False)
    )
    assert "".join(c_json) == "<thinking>think-rj</thinking>hello-rj"
    assert b_json == [
        {"type": "thinking", "thinking": "think-rj"},
        {"type": "text", "text": "hello-rj"},
    ]


def test_real_llmcore_claude_sse_json_and_fast_ask(patched_real_llmcore, monkeypatch):
    mod, _, _ = patched_real_llmcore

    claude_sse = [
        b'data: {"type":"content_block_start","content_block":{"type":"thinking"}}',
        b'data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"step-c"}}',
        b'data: {"type":"content_block_delta","delta":{"type":"signature_delta","signature":"sig-c-real"}}',
        b'data: {"type":"content_block_stop"}',
        b'data: {"type":"content_block_start","content_block":{"type":"text"}}',
        b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"ans-c"}}',
        b'data: {"type":"content_block_stop"}',
        b'data: {"type":"message_stop"}',
    ]
    c_sse, b_sse = _drain(mod._parse_claude_sse(claude_sse))
    assert "".join(c_sse) == "<thinking>step-c</thinking>ans-c"
    assert b_sse == [
        {"type": "thinking", "thinking": "step-c", "signature": "sig-c-real"},
        {"type": "text", "text": "ans-c"},
    ]

    claude_json = {
        "content": [
            {"type": "thinking", "thinking": "step-cj", "signature": "sig-cj-real"},
            {"type": "text", "text": "ans-cj"},
        ],
        "usage": {"input_tokens": 5},
    }
    c_json, b_json = _drain(mod._parse_claude_json(claude_json))
    assert "".join(c_json) == "<thinking>step-cj</thinking>ans-cj"
    assert b_json == claude_json["content"]

    class _DummySess:
        def raw_ask(self, messages):
            yield "<thinking>hidden</thinking>\nClean Answer"

    monkeypatch.setattr(mod, "resolve_session", lambda cfg_name: _DummySess())
    assert mod.fast_ask("hello", "dummy_cfg") == "Clean Answer"


def test_real_llmcore_openai_stream_disabled_passthrough_preserves_gemini(monkeypatch):
    mod = _load_real_llmcore()
    monkeypatch.setitem(sys.modules, "llmcore", mod)
    ctx = _FakeCtx({"wrap_native_reasoning": False})
    thinking_tags.apply(ctx)
    try:
        sse_bytes = [
            b'data: {"choices":[{"delta":{"reasoning_content":"raw-r"}}]}',
            b'data: {"choices":[{"delta":{"content":"raw-c"}}]}',
            (
                b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_d1",'
                b'"function":{"name":"fn","arguments":"{}"},'
                b'"extra_content":{"google":{"thought_signature":"sig-disabled-sse"}}}]}}]}'
            ),
            b"data: [DONE]",
        ]
        monkeypatch.setattr(
            mod.requests, "post", lambda *a, **k: _FakeHTTPResponse(lines=sse_bytes)
        )
        sess_sse = _make_oai_sess(mod, model="gemini-2.5-pro", stream=True)
        c_sse, b_sse = _drain(
            mod._openai_stream(sess_sse, [{"role": "user", "content": "hi"}], gemini=True)
        )
        assert "".join(c_sse) == "raw-rraw-c"
        assert b_sse[-1]["_gemini_signature"] == "sig-disabled-sse"

        json_body = {
            "choices": [
                {
                    "message": {
                        "reasoning_content": "raw-jr",
                        "content": "raw-jc",
                        "tool_calls": [
                            {
                                "id": "call_d2",
                                "function": {"name": "fn", "arguments": "{}"},
                                "extra_content": {
                                    "google": {"thought_signature": "sig-disabled-json"}
                                },
                            }
                        ],
                    }
                }
            ]
        }
        monkeypatch.setattr(
            mod.requests, "post", lambda *a, **k: _FakeHTTPResponse(json_data=json_body)
        )
        sess_json = _make_oai_sess(mod, model="gemini-2.5-pro", stream=False)
        c_json, b_json = _drain(
            mod._openai_stream(sess_json, [{"role": "user", "content": "hi"}], gemini=True)
        )
        assert "".join(c_json) == "raw-jc"
        assert b_json[-1]["_gemini_signature"] == "sig-disabled-json"
    finally:
        ctx.cleanup()
