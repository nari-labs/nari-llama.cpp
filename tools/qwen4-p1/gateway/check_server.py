"""Unscored smoke checks for an idle, local P1 server. No models or servers are started."""

import argparse
from http.client import HTTPConnection
import json
import time
import uuid


def check(port: int) -> None:
    def request(path, body=None, headers=None, status=200):
        conn = HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                conn.request("POST", path, data, {"Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            result = json.loads(response.read())
            if response.status != status:
                raise AssertionError(f"{path} expected {status}, got {response.status}: {str(result)[:300]}")
            return result
        finally:
            conn.close()

    slots = request("/slots")
    if not slots or any(slot["is_processing"] for slot in slots):
        raise RuntimeError("Run only on an idle server")
    capacity = slots[0]["n_ctx"]
    chat = "/v1/chat/completions"
    messages = "/v1/messages"
    model = request("/props")["model_alias"]
    tag = uuid.uuid4().hex
    affinity = {"X-P1-Session": tag}
    question = {"role": "user", "content": "Remember the label JADE-537. Reply with READY only."}
    body = {"model": model, "messages": [question], "max_tokens": 96, "temperature": 0, "reasoning_effort": "off"}

    # No session hints are needed for OpenAI clients.
    response = request(chat, body)
    assert response["usage"]["completion_tokens"] > 0
    first = request(chat, body, affinity)["choices"][0]["message"]
    follow = {"role": "user", "content": "What was the label? Answer with just the label."}
    second = request(chat, {**body, "messages": [question, first, follow]}, affinity)
    answer = second["choices"][0]["message"]["content"]
    assert "JADE-537" in answer and second["timings"]["cache_n"] > 0
    print("Multi-turn reply", repr(answer), "cached tokens", second["timings"]["cache_n"], flush=True)

    simple = {"prompt": "The capital of France is", "n_predict": 2}
    request("/completion", {**simple, "prompt": {"prompt_string": simple["prompt"]}}, affinity)
    first_id = request("/completion", simple, affinity)["id_slot"]
    other_id = request("/completion", simple, {"X-P1-Session": tag + "-other"})["id_slot"]
    assert first_id != other_id or len(slots) == 1
    reserved = {**affinity, "X-Baseline-Slot": str(other_id)}
    assert request("/completion", simple, reserved)["id_slot"] == first_id

    for malformed in (b"not json", {"messages": []}, {"messages": [{"content": "Hello"}]}):
        request(chat, malformed, status=400)
    for params in (
        {"n": 2},
        {"n_cmpl": 2},
        {"id_slot": len(slots)},
        {"id_slot": -2},
        {"id_slot": 2**32},
        {"n_cache_reuse": 1},
        {"id_slot": True},
    ):
        request(chat, {**body, **params}, status=400)
    for headers in ({"x-p1-session": "a b"}, {**affinity, "x-p1-session": "other"}):
        request(chat, body, headers, status=400)
    request("/completion", {**simple, "id_slot": 0}, affinity, status=400)
    request("/completion", {"prompt": [2**32 + 1]}, status=400)
    request("/completion", {"prompt": ["one", "two"]}, status=400)
    oversized = request("/completion", {"prompt": [1] * capacity}, affinity, status=400)
    assert oversized["error"]["type"] == "exceed_context_size_error"
    assert oversized["error"]["n_ctx"] == capacity
    print(f"Checked malformed requests, slot affinity and {capacity}-token rejection", flush=True)

    compact = {**affinity, "X-Claude-Code-Compaction": "auto"}
    request(messages, body, {"X-Claude-Code-Compaction": "invalid"}, status=400)
    request(messages, {**body, "extra_params": {"echo": False}}, compact, status=400)
    turns = [
        {"role": "user", "content": "Read the label."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "read", "input": {}}]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "JADE-537"},
                {"type": "text", "text": "Summarize the label in one sentence. No tools. End with </summary>."},
            ],
        },
    ]
    summary_body = {
        **body,
        "messages": turns,
        "thinking": {"type": "enabled"},
        "tools": [{"name": "read", "input_schema": {"type": "object", "properties": {}}}],
        "tool_choice": {"type": "any"},
    }
    count = request(messages + "/count_tokens", summary_body, compact)
    summary = request(messages, summary_body, compact)
    assert count["input_tokens"] == summary["usage"]["input_tokens"], (count, summary["usage"])
    print("Summary request and token count agree", count["input_tokens"], flush=True)
    assert summary["content"] and all(block["type"] == "text" for block in summary["content"])
    text = "".join(block["text"] for block in summary["content"])
    assert text.startswith("<analysis>\n\n</analysis>\n\n<summary>\n")
    assert "JADE-537" in text and text.rstrip().endswith("</summary>")
    print("Text-only summary", repr(text), flush=True)

    # A stale stream ID must not turn a disconnected stream into background work.
    conn = HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        stream = {**simple, "n_predict": min(capacity // 2, 2048), "stream": True, "ignore_eos": True}
        conn.request(
            "POST",
            "/completion",
            json.dumps(stream),
            {
                **affinity,
                "Content-Type": "application/json",
                "X-Conversation-Id": tag,
            },
        )
        response = conn.getresponse()
        try:
            assert response.status == 200 and response.readline().startswith(b"data:")
            if len(slots) > 1:
                neighbor = request("/completion", simple, {"x-p1-session": tag + "-other"})
                assert neighbor["id_slot"] != first_id and neighbor["tokens_predicted"] > 0
                assert any(slot["is_processing"] for slot in request("/slots"))
        finally:
            response.close()
    finally:
        conn.close()
    start = time.monotonic()
    while any(slot["is_processing"] for slot in request("/slots")):
        if time.monotonic() - start > 5:
            raise AssertionError("Disconnected stream still occupies a slot")
        time.sleep(0.05)
    assert request("/completion", simple, affinity)["tokens_predicted"] > 0
    print(f"Released disconnected stream and served follow-up in {time.monotonic() - start:.3f}s")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--start", action="store_true", required=True, help="Run requests on the selected local server")
    options = cli.parse_args()
    check(options.port)
