"""JSON request bodies: no NaN / Infinity and no absurd nesting, for EVERY endpoint, before any model sees the body.

Python's JSON decoder reads ``NaN``, ``Infinity`` and ``1e999`` (-> inf); no field of this API means them, and an error body
that echoes them cannot be serialized. A body nested deeper than ``MAX_DEPTH`` is not a configuration (it only exhausts the stack
of the decoder / validator / encoder). Both are answered 422 here; a valid body is passed on untouched.
"""

from __future__ import annotations

import json
import math

from starlette.responses import JSONResponse

MAX_DEPTH = 64


class _NonFinite(ValueError):
    pass


def _constant(name: str):
    raise _NonFinite(f"{name} is not a finite number")


def _float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise _NonFinite(f"{text[:30]} is out of the range of a number")
    return value


def depth_of(obj) -> int:
    """Nesting depth of a parsed JSON value (iterative: the check must not itself overflow the stack)."""
    deepest, stack = 0, [(obj, 1)]
    while stack:
        cur, d = stack.pop()
        if isinstance(cur, dict):
            children = cur.values()
        elif isinstance(cur, list):
            children = cur
        else:
            continue
        deepest = max(deepest, d)
        stack.extend((c, d + 1) for c in children)
    return deepest


def check_json_body(body: bytes) -> str | None:
    """None if the body is acceptable (or is not JSON: the application answers that), else the reason."""
    if not body.strip():
        return None
    try:
        parsed = json.loads(body, parse_constant=_constant, parse_float=_float)
    except _NonFinite as exc:
        return f"The JSON body holds a number that is not finite: {exc}. NaN, Infinity and values beyond 1e308 are not accepted."
    except RecursionError:
        return f"The JSON body is nested more than {MAX_DEPTH} levels deep."
    except ValueError:
        return None                                              # not valid JSON: the application's own 422
    if depth_of(parsed) > MAX_DEPTH:
        return f"The JSON body is nested more than {MAX_DEPTH} levels deep."
    return None


class JsonBodyGuardMiddleware:
    """Pure ASGI. Buffers a JSON POST / PUT / PATCH body (already bounded by BodySizeLimitMiddleware, which wraps this one),
    refuses it with 422 when ``check_json_body`` says so and replays it to the application otherwise."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        ctype = dict((k.lower(), v) for k, v in scope["headers"]).get(b"content-type", b"")
        if not ctype.startswith(b"application/json"):
            return await self.app(scope, receive, send)
        chunks, more = [], True
        while more:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            chunks.append(msg.get("body", b""))
            more = msg.get("more_body", False)
        body = b"".join(chunks)
        why = check_json_body(body)
        if why:
            response = JSONResponse(status_code=422, content={"error": "ValidationError", "detail": why})
            return await response(scope, receive, send)
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
