"""Exercise a dedicated, already-running loopback H100 P1 server with the GPU projector."""

import argparse
import base64
import itertools
import json
import re
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from threading import Event
from time import monotonic, monotonic_ns, sleep


def image(rgb):
    """Solid PNG test fixture, 2,808 projected rows at the model's default resolution."""

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    width, height = 1728, 1664
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\0" + bytes(rgb) * width) * height))
        + chunk(b"IEND", b"")
    )
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png).decode()},
    }


def post(conn, path, body):
    conn.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})


def response(conn):
    result = conn.getresponse()
    if result.status != 200:
        raise RuntimeError(f"HTTP {result.status}: {result.read(256)!r}")
    return result


def text(port, slot, count, ready=None):
    prompt = f"Session {slot}. List each integer from 0 to 2048, one per line. Start now.\n"
    body = {"prompt": prompt, "id_slot": slot, "n_predict": count, "ignore_eos": True, "stream": True, "seed": slot}
    times = []
    with closing(HTTPConnection("127.0.0.1", port, timeout=90)) as conn:
        post(conn, "/completion", body)
        for line in response(conn):
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event["stop"]:
                if event["id_slot"] != slot or event["tokens_predicted"] != count or event["truncated"]:
                    raise RuntimeError(f"Incomplete stream on slot {slot}")
                return times
            times.append(monotonic())
            if ready:
                ready.set()
    raise RuntimeError(f"No stop event on slot {slot}")


def request(slot, cancel=False):
    # Ensure a previous run cannot satisfy this check from a cached visual prefix.
    prompt = f"Example {monotonic_ns()}. " + (
        "List all integers from 0 to 2048 before describing the images."
        if cancel
        else "Name the two solid colors in order, separated by one space."
    )
    blocks = [
        {"type": "text", "text": prompt},
        image((255, 0, 0)),
        {"type": "text", "text": "Second:"},
        image((0, 0, 255)),
    ]
    return {
        "model": "Qwen/Qwen4-35B-A3B",
        "id_slot": slot,
        "messages": [{"role": "user", "content": blocks}],
        "max_tokens": 4096 if cancel else 128,
        "thinking": {"type": "disabled"},
        "temperature": 0,
    }


def colors(port, slot):
    with closing(HTTPConnection("127.0.0.1", port, timeout=90)) as conn:
        post(conn, "/v1/messages", request(slot))
        data = json.load(response(conn))
    answer = " ".join(block.get("text", "") for block in data["content"])
    if not re.search(r"\bred\b.*\bblue\b", answer, re.IGNORECASE | re.DOTALL):
        raise RuntimeError(f"Unexpected color reply on slot {slot}: {answer!r}")
    return monotonic()


def wait_log(log, offset, pattern, timeout=30):
    deadline = monotonic() + timeout
    with log.open("rb") as stream:
        stream.seek(offset)
        buf = b""
        while monotonic() < deadline:
            buf += stream.read()
            match = re.search(pattern, buf)
            if match:
                return match
            sleep(0.005)
    raise TimeoutError(f"No server event matching {pattern!r}")


def exercise(port, log):
    # Six decoders, one image session and one session cancelled mid-prompt.
    with ThreadPoolExecutor(max_workers=8) as pool:
        started = [Event() for _ in range(6)]
        active = [pool.submit(text, port, i, 768, gate) for i, gate in enumerate(started, 1)]
        if not all(gate.wait(60) for gate in started):
            for job in active:
                if job.done():
                    job.result()
            raise TimeoutError("Text streams did not start")
        offset = log.stat().st_size
        first = pool.submit(colors, port, 0)
        wait_log(log, offset, rb"id\s+0 \| task \d+ \| encoding mtmd batch")
        begin = monotonic()
        with closing(HTTPConnection("127.0.0.1", port, timeout=90)) as conn:
            post(conn, "/v1/messages", request(7, cancel=True))
            task = wait_log(log, offset, rb"id\s+7 \| task (\d+) \| encoding mtmd batch")[1]
            disconnect = monotonic()
        wait_log(log, offset, rb"cancel task, id_task = " + task + rb"\b")
        wait_log(log, offset, rb"id\s+7 \| task " + task + rb" \| stop processing")
        delay = monotonic() - disconnect
        text(port, 7, 64)
        colors(port, 7)
        end = first.result()
        arrivals = [job.result() for job in active]

    counts = [sum(begin < t < end for t in times) for times in arrivals]
    if min(counts) <= 0:
        raise RuntimeError(f"One or more text streams stalled during the image request: {counts}")
    gaps = [max(b - a for a, b in itertools.pairwise(times)) for times in arrivals]
    return {
        "image_pairs_correct": 2,
        "cancelled_slot_reused": 7,
        "disconnect_to_release_s": round(delay, 3),
        "image_window_s": round(end - begin, 3),
        "text_events_during_image": counts,
        "maximum_stream_gap_s": round(max(gaps), 3),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8080)
    cli.add_argument("--log", type=Path, required=True, help="Current server's redirected stdout and stderr")
    cli.add_argument("--start", action="store_true")
    args = cli.parse_args()
    if not args.start:
        print("Preview only. Add --start to exercise all eight slots of an idle H100 vision server.")
    else:
        if not 0 < args.port < 65536:
            cli.error("Invalid port")
        if not args.log.is_file():
            cli.error("Missing server log")
        print(json.dumps(exercise(args.port, args.log), indent=2))
