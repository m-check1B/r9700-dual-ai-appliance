#!/usr/bin/env python3
"""Strict FIFO GPU inference queue proxy for GPU-Host Local-LLM (llama-server).

Listens on 127.0.0.1:8082 and forwards to 127.0.0.1:8080 with concurrency=1
for inference endpoints (/v1/chat/completions, /v1/completions, /v1/responses,
/completion). Non-inference routes (/health, /v1/models, /metrics, /slots) pass
through immediately without blocking.

For queued streaming requests (stream=true), immediately sends HTTP 200
text/event-stream headers and drips standard W3C SSE comment heartbeats
(': gpu-hotswap-proxy pos=N wait=Xs') every 4s so OpenCode/AI SDK clients never
hit headers/first-byte timeouts while waiting for another session to finish.
Also detects client disconnects immediately to cancel queued or active work
(including during prompt prefill).
"""

import asyncio
import collections
import json
import os
import signal
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

LISTEN_HOST = os.environ.get("LOCAL_LLM_QUEUE_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("LOCAL_LLM_QUEUE_PORT", "8082"))
UPSTREAM_HOST = os.environ.get("LOCAL_LLM_UPSTREAM_HOST", "127.0.0.1")
UPSTREAM_PORT = int(os.environ.get("LOCAL_LLM_UPSTREAM_PORT", "8080"))
HEARTBEAT_SEC = float(os.environ.get("LOCAL_LLM_QUEUE_HEARTBEAT_SEC", "2.0"))
MAX_BODY_BYTES = int(os.environ.get("LOCAL_LLM_QUEUE_MAX_BODY_BYTES", str(64 * 1024 * 1024)))

INFERENCE_PATHS = (
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/completion",
    "/chat/completions",
)

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}

DROPIN_PATH = os.path.expanduser("~/.config/systemd/user/llama-server.service.d/70-gpu-model-switch-override.conf")
LOCAL_LLM_MODEL_BIN = os.path.expanduser("~/bin/gpu-model-switch")
SWITCH_TIMEOUT_SEC = float(os.environ.get("LOCAL_LLM_SWITCH_TIMEOUT_SEC", "120.0"))

MODEL_PROFILE_MAP: Dict[str, str] = {
    "mistral5": "mistral5",
    "mistral-5-nano": "mistral5",
    "mistral-5-nano-95b": "mistral5",
    "mistral5": "mistral5",
    "glimmer15": "glimmer15",
    "muse-glimmer-1.5": "glimmer15",
    "muse-glimmer-1.5-30b": "glimmer15",
    "glimmer15": "glimmer15",
    "glimmer15-uncensored": "glimmer15-uncensored",
    "uncensored-muse": "glimmer15-uncensored",
    "muse-glimmer-1.5-uncensored": "glimmer15-uncensored",
    "glimmer15-uncensored": "glimmer15-uncensored",
    "qwen4": "qwen4",
    "qwen4-35b-a3b": "qwen4",
    "local-llm-qwen4-35b-a3b": "qwen4",
}

ADVERTISED_MODELS = [
    {"id": "glimmer15", "name": "Muse Glimmer 1.5 30B (256K · F16 KV · DFlash-2)", "profile": "glimmer15", "context_length": 262144},
    {"id": "glimmer15-uncensored", "name": "Muse Glimmer 1.5 30B Uncensored (256K · F16 KV · Ortho CVEC)", "profile": "glimmer15-uncensored", "context_length": 262144},
    {"id": "mistral5", "name": "Mistral 5 Nano 95B (128K · Q6K-Q8-MXFP4)", "profile": "mistral5", "context_length": 131072},
    {"id": "local-llm", "name": "Local-LLM (active GPU model)", "profile": "active", "context_length": 262144},
]


def detect_configured_profile() -> str:
    try:
        if not os.path.exists(DROPIN_PATH):
            return "qwen4"
        txt = open(DROPIN_PATH, "r", encoding="utf-8", errors="ignore").read()
        if "run-glimmer-1.5-uncensored.sh" in txt:
            return "glimmer15-uncensored"
        if "run-glimmer-1.5.sh" in txt:
            return "glimmer15"
        if "run-mistral5-nano.sh" in txt:
            return "mistral5"
        if "run-obliteratus-qwen4.sh" in txt:
            return "oblit"
        if "run-swift-qwen4.sh" in txt:
            return "swift"
        if "run-sabi-noema-1.5.sh" in txt:
            return "noema"
    except Exception:
        pass
    return "unknown"


def detect_requested_profile(body: bytes) -> Optional[str]:
    if not body:
        return None
    try:
        obj = json.loads(body)
        raw = str(obj.get("model") or "").strip().lower()
        if not raw or raw == "local-llm":
            return None
        if "/" in raw:
            raw = raw.split("/", 1)[1]
        return MODEL_PROFILE_MAP.get(raw)
    except Exception:
        return None


async def is_upstream_healthy() -> bool:
    try:
        r, w = await asyncio.wait_for(asyncio.open_connection(UPSTREAM_HOST, UPSTREAM_PORT), timeout=2.0)
        try:
            w.write(f"GET /health HTTP/1.1\r\nHost: {UPSTREAM_HOST}:{UPSTREAM_PORT}\r\nConnection: close\r\n\r\n".encode("latin-1"))
            await w.drain()
            raw = await asyncio.wait_for(r.read(4096), timeout=2.0)
            return b"200 OK" in raw and b"ok" in raw.lower()
        finally:
            w.close()
            try:
                await w.wait_closed()
            except Exception:
                pass
    except Exception:
        return False


async def switch_gpu_model(
    target_profile: str,
    send_heartbeat_cb=None,
) -> None:
    QUEUE.switching_to = target_profile
    t0 = time.monotonic()
    try:
        print(f"gpu-hotswap-proxy: switching GPU model -> {target_profile}", flush=True)
        proc = await asyncio.create_subprocess_exec(
            LOCAL_LLM_MODEL_BIN, target_profile,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        wait_proc = asyncio.create_task(proc.communicate())
        while not wait_proc.done():
            done, _ = await asyncio.wait([wait_proc], timeout=HEARTBEAT_SEC)
            if done:
                break
            if send_heartbeat_cb is not None:
                await send_heartbeat_cb(int(time.monotonic() - t0))
        out, err = await wait_proc
        if proc.returncode != 0:
            err_msg = (err or out).decode(errors="replace")[:300]
            raise RuntimeError(f"gpu-model-switch {target_profile} failed (rc={proc.returncode}): {err_msg}")

        deadline = time.monotonic() + SWITCH_TIMEOUT_SEC
        last_hb = time.monotonic()
        while time.monotonic() < deadline:
            if await is_upstream_healthy():
                QUEUE.active_profile = target_profile
                QUEUE.stats["model_switches"] = QUEUE.stats.get("model_switches", 0) + 1
                print(f"gpu-hotswap-proxy: GPU model {target_profile} READY in {time.monotonic() - t0:.1f}s", flush=True)
                return
            if send_heartbeat_cb is not None and (time.monotonic() - last_hb) >= HEARTBEAT_SEC:
                await send_heartbeat_cb(int(time.monotonic() - t0))
                last_hb = time.monotonic()
            await asyncio.sleep(0.15)
        raise TimeoutError(f"Timed out waiting for {target_profile} /health ok after {SWITCH_TIMEOUT_SEC:.0f}s")
    finally:
        QUEUE.switching_to = None



@dataclass
class QueueItem:
    req_id: int
    path: str
    stream: bool
    body_bytes: int
    enqueued_at: float
    event: asyncio.Event = field(default_factory=asyncio.Event)
    started_at: Optional[float] = None
    cancelled: bool = False


class FifoGpuQueue:
    def __init__(self) -> None:
        self._next_id = 1
        self.active: Optional[QueueItem] = None
        self.active_profile: str = detect_configured_profile()
        self.switching_to: Optional[str] = None
        self.waiting: collections.deque[QueueItem] = collections.deque()
        self.stats = {
            "completed": 0,
            "queued_total": 0,
            "cancelled_while_queued": 0,
            "cancelled_while_active": 0,
            "errors": 0,
            "model_switches": 0,
        }

    def enqueue(self, path: str, stream: bool, body_bytes: int) -> Tuple[QueueItem, bool]:
        item = QueueItem(
            req_id=self._next_id,
            path=path,
            stream=stream,
            body_bytes=body_bytes,
            enqueued_at=time.monotonic(),
        )
        self._next_id += 1
        if self.active is None and not self.waiting:
            self.active = item
            item.started_at = time.monotonic()
            item.event.set()
            return item, False
        self.waiting.append(item)
        self.stats["queued_total"] += 1
        return item, True

    def position(self, item: QueueItem) -> int:
        pos = 1
        for w in self.waiting:
            if w is item:
                return pos
            if not w.cancelled:
                pos += 1
        return 0

    def cancel_queued(self, item: QueueItem) -> None:
        if not item.cancelled and self.active is not item:
            item.cancelled = True
            try:
                self.waiting.remove(item)
            except ValueError:
                pass
            self.stats["cancelled_while_queued"] += 1

    def release(self, item: QueueItem, had_error: bool = False, cancelled_active: bool = False) -> None:
        if self.active is item:
            self.active = None
            if cancelled_active:
                self.stats["cancelled_while_active"] += 1
            elif had_error:
                self.stats["errors"] += 1
            else:
                self.stats["completed"] += 1
        while self.waiting:
            nxt = self.waiting.popleft()
            if nxt.cancelled:
                continue
            self.active = nxt
            nxt.started_at = time.monotonic()
            nxt.event.set()
            break

    def snapshot(self) -> dict:
        now = time.monotonic()
        act = None
        if self.active is not None:
            act = {
                "id": self.active.req_id,
                "path": self.active.path,
                "stream": self.active.stream,
                "body_bytes": self.active.body_bytes,
                "wait_s": round((self.active.started_at or now) - self.active.enqueued_at, 2),
                "running_s": round(now - (self.active.started_at or now), 2),
            }
        q = []
        pos = 1
        for w in self.waiting:
            if w.cancelled:
                continue
            q.append({
                "id": w.req_id,
                "pos": pos,
                "path": w.path,
                "stream": w.stream,
                "body_bytes": w.body_bytes,
                "wait_s": round(now - w.enqueued_at, 2),
            })
            pos += 1
        return {
            "status": "ok",
            "concurrency": 1,
            "active_profile": detect_configured_profile(),
            "switching_to": self.switching_to,
            "active": act,
            "queued_count": len(q),
            "queued": q,
            "stats": dict(self.stats),
        }


QUEUE = FifoGpuQueue()


def chunk_encode(data: bytes) -> bytes:
    if not data:
        return b""
    return f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n"


async def read_http_request(reader: asyncio.StreamReader) -> Optional[Tuple[str, str, str, List[Tuple[str, str]], bytes]]:
    try:
        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=30.0)
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ConnectionError):
        return None
    head_text = raw_head[:-4].decode("latin-1")
    lines = head_text.split("\r\n")
    if not lines:
        return None
    parts = lines[0].split(" ", 2)
    if len(parts) != 3:
        return None
    method, target, version = parts
    headers: List[Tuple[str, str]] = []
    hdr_lower: Dict[str, str] = {}
    for ln in lines[1:]:
        if ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        k_s, v_s = k.strip(), v.strip()
        headers.append((k_s, v_s))
        hdr_lower[k_s.lower()] = v_s

    body = b""
    te = hdr_lower.get("transfer-encoding", "").lower()
    if "chunked" in te:
        chunks: List[bytes] = []
        total = 0
        while True:
            size_line = await reader.readline()
            if not size_line:
                return None
            size_str = size_line.split(b";", 1)[0].strip()
            sz = int(size_str, 16)
            if sz == 0:
                while True:
                    tl = await reader.readline()
                    if not tl or tl == b"\r\n":
                        break
                break
            total += sz
            if total > MAX_BODY_BYTES:
                raise ValueError("request body too large")
            data = await reader.readexactly(sz)
            chunks.append(data)
            crlf = await reader.readexactly(2)
            if crlf != b"\r\n":
                raise ValueError("malformed chunked body")
        body = b"".join(chunks)
    elif "content-length" in hdr_lower:
        cl = int(hdr_lower["content-length"])
        if cl > MAX_BODY_BYTES:
            raise ValueError("request body too large")
        if cl > 0:
            body = await reader.readexactly(cl)
    return method, target, version, headers, body


async def read_http_response_head(reader: asyncio.StreamReader) -> Tuple[str, int, List[Tuple[str, str]], Dict[str, str]]:
    raw_head = await reader.readuntil(b"\r\n\r\n")
    lines = raw_head[:-4].decode("latin-1").split("\r\n")
    status_line = lines[0]
    sp = status_line.split(" ", 2)
    status_code = int(sp[1]) if len(sp) >= 2 else 502
    headers: List[Tuple[str, str]] = []
    hdr_lower: Dict[str, str] = {}
    for ln in lines[1:]:
        if ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        k_s, v_s = k.strip(), v.strip()
        headers.append((k_s, v_s))
        hdr_lower[k_s.lower()] = v_s
    return status_line, status_code, headers, hdr_lower


async def open_upstream_with_retry(timeout_s: float = 35.0) -> Tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    deadline = time.monotonic() + timeout_s
    last_err: Optional[Exception] = None
    while time.monotonic() < deadline:
        try:
            return await asyncio.open_connection(UPSTREAM_HOST, UPSTREAM_PORT, limit=8 * 1024 * 1024)
        except OSError as e:
            last_err = e
            await asyncio.sleep(0.15)
    raise ConnectionError(f"upstream {UPSTREAM_HOST}:{UPSTREAM_PORT} unavailable: {last_err}")


def build_upstream_request(
    method: str,
    target: str,
    headers: List[Tuple[str, str]],
    body: bytes,
    force_identity: bool = False,
) -> bytes:
    out = [f"{method} {target} HTTP/1.1"]
    for k, v in headers:
        kl = k.lower()
        if kl in HOP_BY_HOP or kl in ("content-length", "host"):
            continue
        if force_identity and kl == "accept-encoding":
            continue
        out.append(f"{k}: {v}")
    if force_identity:
        out.append("Accept-Encoding: identity")
    out.append(f"Host: {UPSTREAM_HOST}:{UPSTREAM_PORT}")
    out.append("Connection: close")
    if body or method in ("POST", "PUT", "PATCH"):
        out.append(f"Content-Length: {len(body)}")
    return ("\r\n".join(out) + "\r\n\r\n").encode("latin-1") + body


async def send_simple_response(writer: asyncio.StreamWriter, status: str, content_type: str, body: bytes) -> None:
    resp = (
        f"HTTP/1.1 {status}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("latin-1") + body
    writer.write(resp)
    await writer.drain()


async def cancel_task(task: asyncio.Task) -> None:
    if not task.done():
        task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass


async def proxy_passthrough(
    method: str,
    target: str,
    headers: List[Tuple[str, str]],
    body: bytes,
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
) -> Tuple[bool, bool]:
    """Forward request directly and stream raw upstream status+headers+body.
    Returns (had_error, client_cancelled)."""
    up_reader, up_writer = await open_upstream_with_retry()
    client_cancelled = False
    had_error = False

    async def watch_client_close() -> None:
        nonlocal client_cancelled
        try:
            data = await client_reader.read(1)
            if data == b"":
                client_cancelled = True
                up_writer.close()
        except Exception:
            client_cancelled = True
            up_writer.close()

    watcher = asyncio.create_task(watch_client_close())
    try:
        up_writer.write(build_upstream_request(method, target, headers, body))
        await up_writer.drain()

        status_line, status_code, resp_headers, _ = await read_http_response_head(up_reader)
        if status_code >= 500:
            had_error = True

        out_lines = [status_line]
        for k, v in resp_headers:
            if k.lower() in ("connection", "keep-alive"):
                continue
            out_lines.append(f"{k}: {v}")
        out_lines.append("Connection: close")
        client_writer.write(("\r\n".join(out_lines) + "\r\n\r\n").encode("latin-1"))
        await client_writer.drain()

        while True:
            chunk = await up_reader.read(65536)
            if not chunk:
                break
            client_writer.write(chunk)
            await client_writer.drain()
    except (ConnectionError, BrokenPipeError, asyncio.IncompleteReadError):
        if client_cancelled:
            pass
        else:
            raise
    finally:
        await cancel_task(watcher)
        try:
            up_writer.close()
            await up_writer.wait_closed()
        except Exception:
            pass
    return had_error, client_cancelled


async def proxy_into_open_sse(
    method: str,
    target: str,
    headers: List[Tuple[str, str]],
    body: bytes,
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
) -> Tuple[bool, bool]:
    """Pipe upstream SSE stream into a client connection where HTTP 200
    chunked text/event-stream headers were ALREADY sent during queue wait."""
    up_reader, up_writer = await open_upstream_with_retry()
    client_cancelled = False
    had_error = False

    async def watch_client_close() -> None:
        nonlocal client_cancelled
        try:
            data = await client_reader.read(1)
            if data == b"":
                client_cancelled = True
                up_writer.close()
        except Exception:
            client_cancelled = True
            up_writer.close()

    watcher = asyncio.create_task(watch_client_close())
    try:
        up_writer.write(build_upstream_request(method, target, headers, body, force_identity=True))
        await up_writer.drain()

        # Keep SSE alive if upstream delays headers during long prompt prefill
        head_task = asyncio.create_task(read_http_response_head(up_reader))
        try:
            while not head_task.done():
                done, _ = await asyncio.wait([head_task], timeout=HEARTBEAT_SEC)
                if done:
                    break
                if client_cancelled:
                    await cancel_task(head_task)
                    return False, True
                try:
                    client_writer.write(chunk_encode(b": gpu-hotswap-proxy status=running\n\n"))
                    await client_writer.drain()
                except (ConnectionError, BrokenPipeError):
                    client_cancelled = True
                    up_writer.close()
                    await cancel_task(head_task)
                    return False, True
            status_line, status_code, _, hdr_lower = await head_task
        finally:
            await cancel_task(head_task)

        is_chunked = "chunked" in hdr_lower.get("transfer-encoding", "").lower()

        if status_code != 200:
            had_error = True
            err_raw = await up_reader.read(65536)
            err_txt = err_raw.decode("utf-8", "replace")
            try:
                err_obj = json.loads(err_txt)
            except Exception:
                err_obj = {"error": {"message": err_txt or status_line, "status": status_code}}
            sse_err = f"data: {json.dumps(err_obj)}\n\ndata: [DONE]\n\n".encode("utf-8")
            client_writer.write(chunk_encode(sse_err) + b"0\r\n\r\n")
            await client_writer.drain()
            return had_error, client_cancelled

        if is_chunked:
            while True:
                chunk = await up_reader.read(65536)
                if not chunk:
                    break
                client_writer.write(chunk)
                await client_writer.drain()
        else:
            while True:
                chunk = await up_reader.read(65536)
                if not chunk:
                    break
                client_writer.write(chunk_encode(chunk))
                await client_writer.drain()
            client_writer.write(b"0\r\n\r\n")
            await client_writer.drain()
    except (ConnectionError, BrokenPipeError, asyncio.IncompleteReadError):
        if client_cancelled:
            pass
        else:
            raise
    finally:
        await cancel_task(watcher)
        try:
            up_writer.close()
            await up_writer.wait_closed()
        except Exception:
            pass
    return had_error, client_cancelled


def detect_stream_flag(body: bytes) -> bool:
    if not body:
        return False
    try:
        obj = json.loads(body)
        return bool(obj.get("stream"))
    except Exception:
        return False


async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        req = await read_http_request(reader)
        if req is None:
            return
        method, target, version, headers, body = req
        path = target.split("?", 1)[0]

        if path == "/queue":
            payload = json.dumps(QUEUE.snapshot(), indent=2).encode("utf-8")
            await send_simple_response(writer, "200 OK", "application/json", payload)
            return

        if method == "GET" and path in ("/v1/models", "/models"):
            cur_prof = detect_configured_profile()
            data = []
            for m in ADVERTISED_MODELS:
                data.append({
                    "id": m["id"],
                    "object": "model",
                    "created": 1766000000,
                    "owned_by": "local-llm-gpu-host",
                    "meta": {
                        "name": m["name"],
                        "profile": m["profile"],
                        "active": (m["profile"] == cur_prof) or (m["profile"] == "active"),
                        "context_length": m["context_length"],
                    },
                })
            payload = json.dumps({
                "object": "list",
                "active_profile": cur_prof,
                "switching_to": QUEUE.switching_to,
                "data": data,
            }).encode("utf-8")
            await send_simple_response(writer, "200 OK", "application/json", payload)
            return

        is_inference = method == "POST" and any(path == p or path.startswith(p + "/") for p in INFERENCE_PATHS)
        if not is_inference:
            await proxy_passthrough(method, target, headers, body, reader, writer)
            return

        is_stream = detect_stream_flag(body)
        item, was_queued = QUEUE.enqueue(path, is_stream, len(body))
        sent_sse_head = False

        if was_queued:
            if is_stream:
                sse_head = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "X-GPU-Queued: true\r\n\r\n"
                ).encode("latin-1")
                writer.write(sse_head)
                await writer.drain()
                sent_sse_head = True

            client_gone = asyncio.Event()

            async def wait_eof() -> None:
                try:
                    d = await reader.read(1)
                    if d == b"":
                        client_gone.set()
                except Exception:
                    client_gone.set()

            eof_task = asyncio.create_task(wait_eof())
            ev_wait = asyncio.create_task(item.event.wait())
            gone_wait = asyncio.create_task(client_gone.wait())
            try:
                while not item.event.is_set():
                    if client_gone.is_set():
                        QUEUE.cancel_queued(item)
                        return
                    if sent_sse_head:
                        pos = QUEUE.position(item)
                        waited = int(time.monotonic() - item.enqueued_at)
                        hb = f": gpu-hotswap-proxy pos={pos} wait={waited}s\n\n".encode("utf-8")
                        try:
                            writer.write(chunk_encode(hb))
                            await writer.drain()
                        except (ConnectionError, BrokenPipeError):
                            QUEUE.cancel_queued(item)
                            return
                    await asyncio.wait(
                        [ev_wait, gone_wait],
                        timeout=HEARTBEAT_SEC if sent_sse_head else 0.5,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if client_gone.is_set() and not item.event.is_set():
                        QUEUE.cancel_queued(item)
                        return
            finally:
                await cancel_task(eof_task)
                await cancel_task(ev_wait)
                await cancel_task(gone_wait)

            if client_gone.is_set():
                QUEUE.release(item, cancelled_active=True)
                return

        had_error = False
        cancelled_active = False
        try:
            target_profile = detect_requested_profile(body)
            cur_profile = detect_configured_profile()
            needs_switch = (target_profile is not None and target_profile != cur_profile) or (not await is_upstream_healthy())
            if needs_switch:
                switch_to = target_profile or cur_profile
                if switch_to not in ("mistral5", "glimmer15", "glimmer15-uncensored", "qwen4", "oblit", "swift", "noema"):
                    switch_to = "glimmer15"
                if is_stream and not sent_sse_head:
                    sse_head = (
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream; charset=utf-8\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Connection: close\r\n"
                        "Transfer-Encoding: chunked\r\n"
                        f"X-GPU-Switching: {switch_to}\r\n\r\n"
                    ).encode("latin-1")
                    writer.write(sse_head)
                    await writer.drain()
                    sent_sse_head = True

                async def _hb(elapsed: int) -> None:
                    if sent_sse_head:
                        hb = f": gpu-hotswap-proxy status=switching model={switch_to} elapsed={elapsed}s\n\n".encode("utf-8")
                        writer.write(chunk_encode(hb))
                        await writer.drain()

                await switch_gpu_model(switch_to, send_heartbeat_cb=_hb if sent_sse_head else None)

            if sent_sse_head:
                had_error, cancelled_active = await proxy_into_open_sse(method, target, headers, body, reader, writer)
            else:
                had_error, cancelled_active = await proxy_passthrough(method, target, headers, body, reader, writer)
        except Exception as e:
            had_error = True
            err_payload = json.dumps({"error": {"message": f"gpu-hotswap-proxy upstream error: {e}"}}).encode("utf-8")
            try:
                if sent_sse_head:
                    writer.write(chunk_encode(b"data: " + err_payload + b"\n\ndata: [DONE]\n\n") + b"0\r\n\r\n")
                    await writer.drain()
                else:
                    await send_simple_response(writer, "502 Bad Gateway", "application/json", err_payload)
            except Exception:
                pass
        finally:
            QUEUE.release(item, had_error=had_error, cancelled_active=cancelled_active)
    except Exception:
        try:
            await send_simple_response(writer, "500 Internal Server Error", "application/json", b'{"error":"queue proxy error"}')
        except Exception:
            pass
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass


async def main() -> None:
    server = await asyncio.start_server(handle_client, LISTEN_HOST, LISTEN_PORT, limit=8 * 1024 * 1024)
    print(
        f"gpu-hotswap-proxy listening on {LISTEN_HOST}:{LISTEN_PORT} -> {UPSTREAM_HOST}:{UPSTREAM_PORT} (FIFO concurrency=1, heartbeat={HEARTBEAT_SEC}s)",
        flush=True,
    )
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    async with server:
        await stop.wait()


if __name__ == "__main__":
    asyncio.run(main())
