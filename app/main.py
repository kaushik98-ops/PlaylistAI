from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.config import ROOT, Settings, get_settings
from app.llm import make_llm
from app.pipeline import Pipeline
from app.safety import Blocked
from app.schemas import FeedbackRequest, GenerateRequest, PlaylistResponse, RegenerateRequest


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        return json.dumps({"level": r.levelname, "msg": r.getMessage(), "trace_id": getattr(r, "trace_id", None)})


def err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, "trace_id": uuid.uuid4().hex[:16]}})


def create_app(settings: Settings | None = None, pipeline: Pipeline | None = None) -> FastAPI:
    s = settings or get_settings()
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter())
    logging.getLogger("playlist").handlers = [h]
    logging.getLogger("playlist").setLevel(logging.INFO)  # never log prompts or user text

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pipe = pipeline or Pipeline(s, make_llm(s))
        app.state.idem = {}
        app.state.hits = defaultdict(deque)
        yield

    app = FastAPI(title="Playlist AI", version="0.1.0", lifespan=lifespan)

    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:  # only needed when the UI is served from a different origin (e.g. a dev server)
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Idempotency-Key"])

    @app.get("/", include_in_schema=False)
    async def ui() -> FileResponse:
        return FileResponse(ROOT / "static" / "index.html")

    @app.middleware("http")
    async def rate_limit(request: Request, call_next: Any) -> Any:
        if request.url.path.startswith("/v1/"):
            q = request.app.state.hits[request.client.host if request.client else "anon"]
            now = time.monotonic()
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= s.rate_limit_per_min:
                return err(429, "rate_limited", "Too many requests")
            q.append(now)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def _val(_: Request, e: RequestValidationError) -> JSONResponse:
        return err(422, "invalid_request", str(e.errors()[0].get("msg", "invalid")))

    @app.exception_handler(Blocked)
    async def _blocked(_: Request, e: Blocked) -> JSONResponse:
        return err(400, "policy_blocked", str(e))

    @app.exception_handler(KeyError)
    async def _nf(_: Request, e: KeyError) -> JSONResponse:
        return err(404, "not_found", "playlist not found")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> Any:
        p: Pipeline = request.app.state.pipe
        return {"status": "ready", "tracks": len(p.tracks), "llm": p.llm.name if p.llm else "none", "embedding": p.embedder.name, "vector_store": s.vector_store}

    @app.post("/v1/playlists/generate", response_model=PlaylistResponse)
    async def generate(req: GenerateRequest, request: Request, idempotency_key: str | None = Header(None)) -> PlaylistResponse:
        key = f"{req.user_id}:{idempotency_key}" if idempotency_key else None
        if key and key in request.app.state.idem:
            return request.app.state.idem[key]  # type: ignore[no-any-return]
        out = await request.app.state.pipe.generate(req)
        if key:
            request.app.state.idem[key] = out
        return out

    @app.post("/v1/playlists/{pid}/feedback")
    async def feedback(pid: str, req: FeedbackRequest, request: Request) -> Any:
        out = await request.app.state.pipe.feedback(pid, req)
        return out or {"status": "recorded"}

    @app.post("/v1/playlists/{pid}/regenerate", response_model=PlaylistResponse)
    async def regenerate(pid: str, req: RegenerateRequest, request: Request) -> PlaylistResponse:
        return await request.app.state.pipe.regenerate(pid, req)  # type: ignore[no-any-return]

    return app


app = create_app()
