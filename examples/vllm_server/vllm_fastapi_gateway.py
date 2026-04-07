import itertools
import os
from typing import Optional

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse


def _load_upstreams() -> list[str]:
    raw = os.getenv("UPSTREAMS", "").strip()
    if not raw:
        raise RuntimeError("UPSTREAMS is empty. Example: 127.0.0.1:8100,127.0.0.1:8101")
    items = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        if not p.startswith("http://") and not p.startswith("https://"):
            p = "http://" + p
        items.append(p.rstrip("/"))
    if not items:
        raise RuntimeError("No valid upstream parsed from UPSTREAMS.")
    return items


UPSTREAMS = _load_upstreams()
rr_counter = itertools.count()

CONNECT_TIMEOUT = float(os.getenv("CONNECT_TIMEOUT", "10"))
READ_TIMEOUT = float(os.getenv("READ_TIMEOUT", "3600"))
WRITE_TIMEOUT = float(os.getenv("WRITE_TIMEOUT", "3600"))
POOL_TIMEOUT = float(os.getenv("POOL_TIMEOUT", "10"))
TIMEOUT = httpx.Timeout(
    connect=CONNECT_TIMEOUT,
    read=READ_TIMEOUT,
    write=WRITE_TIMEOUT,
    pool=POOL_TIMEOUT,
)

app = FastAPI(title="vLLM FastAPI Gateway")
client: Optional[httpx.AsyncClient] = None


def pick_upstream() -> str:
    idx = next(rr_counter)
    return UPSTREAMS[idx % len(UPSTREAMS)]


@app.on_event("startup")
async def on_startup() -> None:
    global client
    client = httpx.AsyncClient(timeout=TIMEOUT)


@app.on_event("shutdown")
async def on_shutdown() -> None:
    global client
    if client is not None:
        await client.aclose()
        client = None


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok", "upstreams": UPSTREAMS}


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def proxy(path: str, request: Request):
    assert client is not None
    upstream = pick_upstream()
    target_url = f"{upstream}/{path}"

    headers = dict(request.headers)
    headers.pop("host", None)

    body = await request.body()
    query_params = dict(request.query_params)

    is_stream = False
    if body:
        try:
            payload = await request.json()
            is_stream = bool(payload.get("stream", False)) if isinstance(payload, dict) else False
        except Exception:
            is_stream = False

    try:
        if is_stream:
            upstream_resp = await client.send(
                client.build_request(
                    request.method,
                    target_url,
                    headers=headers,
                    params=query_params,
                    content=body,
                ),
                stream=True,
            )

            async def iter_bytes():
                async for chunk in upstream_resp.aiter_bytes():
                    yield chunk
                await upstream_resp.aclose()

            passthrough_headers = {
                k: v
                for k, v in upstream_resp.headers.items()
                if k.lower() not in {"content-length", "transfer-encoding", "connection"}
            }
            return StreamingResponse(
                iter_bytes(),
                status_code=upstream_resp.status_code,
                headers=passthrough_headers,
                media_type=upstream_resp.headers.get("content-type"),
            )

        upstream_resp = await client.request(
            request.method,
            target_url,
            headers=headers,
            params=query_params,
            content=body,
        )
        passthrough_headers = {
            k: v
            for k, v in upstream_resp.headers.items()
            if k.lower() not in {"content-length", "transfer-encoding", "connection"}
        }
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=passthrough_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )
    except Exception as e:
        return JSONResponse(status_code=502, content={"error": f"gateway upstream error: {str(e)}"})
