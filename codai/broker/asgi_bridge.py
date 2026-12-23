"""Helpers for executing in-process ASGI HTTP requests."""

import asyncio
import base64
import logging
import uuid
from urllib.parse import urlencode

logger = logging.getLogger(__name__)


async def execute_api_request(request, *, method, path, headers=None, body=b""):
    """Issue a sub-request to another coderai API endpoint from inside a handler,
    routing it THROUGH THE FRONT (the single public API).

    A feature endpoint that builds on another (e.g. /v1/characters/generate and
    /v1/environments/generate producing reference images via /v1/images/generations,
    or the /v1/pipelines/* chains) must NOT run the sub-request in-process: the
    target model may be assigned to — or pinned on — a different engine than the one
    handling this request. coderai always runs as a front + engines, so we always
    hand the sub-request to the front, which picks the engine that owns the target
    model and stamps the internal token itself. The caller's Authorization is
    forwarded so that engine authorises it exactly as it would a direct client call;
    the handler adds no internal headers of its own.

    Returns a {"status_code", "headers", "body"} dict. If the front can't be reached
    or located, this returns a 502 — it never silently falls back to in-process
    dispatch (that would run the model on the wrong engine and mask the failure).
    """
    import httpx
    try:
        from codai.api.state import get_global_args
        front_port = int(getattr(get_global_args(), "port", 0) or 0)
    except Exception:
        front_port = 0
    if front_port <= 0:
        logger.error("execute_api_request: cannot resolve front port for %s %s",
                     method.upper(), path)
        return {"status_code": 502,
                "headers": {"content-type": "application/json"},
                "body": b'{"error":"internal routing unavailable (front port unknown)"}'}

    fwd = {k: v for k, v in (headers or {}).items()}
    # Carry the caller's credentials so the destination engine authorises the
    # sub-request the same way it would the original client request.
    auth = request.headers.get("authorization")
    if auth and not any(k.lower() == "authorization" for k in fwd):
        fwd["Authorization"] = auth
    url = f"http://127.0.0.1:{front_port}{path}"
    logger.debug("API sub-request → front %s %s (body_bytes=%d)",
                 method.upper(), url, len(body or b""))
    try:
        async with httpx.AsyncClient(
                timeout=httpx.Timeout(connect=10.0, read=None, write=None,
                                      pool=None)) as client:
            r = await client.request(method.upper(), url, headers=fwd,
                                     content=body or b"")
    except Exception as exc:
        logger.error("API sub-request to front failed: %s %s — %s",
                     method.upper(), url, exc)
        return {"status_code": 502,
                "headers": {"content-type": "application/json"},
                "body": (f'{{"error":"internal routing to front failed: {exc}"}}'
                         ).encode()}
    return {"status_code": r.status_code, "headers": dict(r.headers),
            "body": r.content}


def _build_multipart_body(multipart):
    boundary = f"coderai-broker-{uuid.uuid4().hex}"
    chunks = []

    for field in multipart.get("fields") or []:
        name = str(field.get("name") or "")
        value = str(field.get("value") or "")
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        chunks.append(value.encode("utf-8"))
        chunks.append(b"\r\n")

    for file_entry in multipart.get("files") or []:
        name = str(file_entry.get("name") or "file")
        filename = str(file_entry.get("filename") or "upload.bin")
        content_type = str(file_entry.get("content_type") or "application/octet-stream")
        data_base64 = file_entry.get("data_base64") or ""
        file_bytes = base64.b64decode(data_base64) if data_base64 else b""
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode("utf-8")
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        chunks.append(file_bytes)
        chunks.append(b"\r\n")

    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


async def execute_internal_request(app, *, method, path, headers=None, query=None, body=b""):
    logger.debug(
        "ASGI bridge → %s %s query=%s body_bytes=%d",
        method.upper(), path, query or {}, len(body),
    )

    request_headers = []
    for key, value in (headers or {}).items():
        request_headers.append((key.lower().encode("latin-1"), str(value).encode("latin-1")))

    query_string = urlencode(query or {}, doseq=True).encode("ascii")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string,
        "headers": request_headers,
        "client": ("127.0.0.1", 0),
        "server": ("internal", 80),
    }

    response = {"status_code": 500, "headers": {}, "body": b""}
    request_sent = False
    answered = asyncio.Event()

    async def receive():
        nonlocal request_sent
        if request_sent:
            # Not before the answer is complete: a handler that listens for its
            # client leaving would take this caller for gone and stop the model.
            await answered.wait()
            return {"type": "http.disconnect"}
        request_sent = True
        return {
            "type": "http.request",
            "body": body,
            "more_body": False,
        }

    async def send(message):
        if message["type"] == "http.response.start":
            response["status_code"] = message["status"]
            response["headers"] = {
                key.decode("latin-1").lower(): value.decode("latin-1")
                for key, value in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            response["body"] += message.get("body", b"")
            if not message.get("more_body", False):
                answered.set()

    await app(scope, receive, send)

    body_preview = response["body"][:200].decode("utf-8", errors="replace") if response["body"] else ""
    logger.debug(
        "ASGI bridge ← %s %s status=%d content-type=%s body_bytes=%d body_preview=%r",
        method.upper(), path,
        response["status_code"],
        response["headers"].get("content-type", ""),
        len(response["body"]),
        body_preview,
    )
    return response
