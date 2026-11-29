"""Request-size limits (HTTP 413) and the helpers uploads use to read a file without exceeding them.

Two layers: `BodySizeLimitMiddleware` refuses an oversized body before the application reads it (Content-Length
check, and a byte counter for chunked bodies), and `read_upload` re-checks the declared file size and reads the
spooled file in chunks, stopping at the endpoint's own (smaller) limit.
"""

from __future__ import annotations

import json

from fastapi import UploadFile

from lmf_quant.core.errors import PayloadTooLargeError

CHUNK = 1024 * 1024


def _mb(n: int) -> str:
    if n < 1024 * 1024:             # B4.4: small (per-account) caps read "1024 bytes", not "0 MB"; larger ones as before
        return f"{n} bytes"
    return f"{n / (1024 * 1024):.0f} MB"


def too_large_message(limit: int, var: str = "LMF_UPLOAD_MAX_BYTES") -> str:
    return f"The request body is larger than the {_mb(limit)} limit ({var})."


def read_upload(file: UploadFile, limit: int, var: str = "LMF_UPLOAD_MAX_BYTES") -> bytes:
    """The whole content of an uploaded file, or PayloadTooLargeError as soon as it passes `limit` bytes (0 = no limit)."""
    if limit > 0 and file.size is not None and file.size > limit:
        raise PayloadTooLargeError(too_large_message(limit, var))
    out, total = [], 0
    while chunk := file.file.read(CHUNK):
        total += len(chunk)
        if limit > 0 and total > limit:
            raise PayloadTooLargeError(too_large_message(limit, var))
        out.append(chunk)
    return b"".join(out)


class BodySizeLimitMiddleware:
    """Pure ASGI middleware. `limits` is a callable returning (multipart_limit, other_limit) in bytes (0 = unlimited),
    read per request so settings changes apply without rebuilding the app."""

    def __init__(self, app, limits, names=("LMF_UPLOAD_MAX_ARCHIVE_BYTES", "LMF_REQUEST_MAX_BYTES")):
        self.app, self.limits, self.names = app, limits, names      # names: the variables quoted in the 413 message

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        headers = {k.lower(): v for k, v in scope["headers"]}
        multipart = headers.get(b"content-type", b"").startswith(b"multipart/form-data")
        limit = self.limits()[0 if multipart else 1]
        var = self.names[0 if multipart else 1]
        if limit <= 0:
            return await self.app(scope, receive, send)
        declared = headers.get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            return await self._refuse(send, limit, var)
        seen = 0
        refused = False

        async def counting_receive():
            # FastAPI turns an exception raised while it reads the body into a 422, so overflow is answered HERE (413)
            # and the application then sees a disconnect: it stops reading and its late response is dropped.
            nonlocal seen, refused
            if refused:
                return {"type": "http.disconnect"}
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    refused = True
                    await self._refuse(send, limit, var)
                    return {"type": "http.disconnect"}
            return msg

        async def guarded_send(msg):
            if not refused:
                await send(msg)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except Exception:
            if not refused:
                raise

    @staticmethod
    async def _refuse(send, limit: int, var: str):
        body = json.dumps({"error": "PayloadTooLargeError", "detail": too_large_message(limit, var)}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                                (b"connection", b"close")]})
        await send({"type": "http.response.body", "body": body})
