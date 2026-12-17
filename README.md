# Playlist AI

Pipeline: safety pre-filter -> intent parser (LLM, heuristic fallback) -> retrieval -> ranking+MMR -> sequencing -> narration (LLM, template fallback) -> post-filter.
The LLM never picks tracks. LLM: Groq `openai/gpt-oss-120b` (JSON mode, low reasoning effort). Embeddings: `all-MiniLM-L6-v2` (384-d, via fastembed/ONNX).
Runs with no Groq key (deterministic parser + template narration). First start downloads the ~90 MB MiniLM weights (baked into the Docker image).

## Run locally (Windows PowerShell, uv)
    uv venv; .\.venv\Scripts\Activate.ps1
    uv pip install -e ".[dev]"
    pytest -q        # uses EMBEDDING_BACKEND=hash, so tests need no model download
    $env:LLM_PROVIDER="groq"; $env:GROQ_API_KEY="gsk_..."   # optional
    uvicorn app.main:app --reload
    # http://localhost:8000/docs

## Web UI
`uvicorn app.main:app --reload`, then open http://localhost:8000/ . The page (`static/index.html`, plain HTML/CSS/JS, no build step) calls the API on the same origin:
generate, lock/like/replace per track, and "Change the mix" (regenerate with locked tracks kept). The waveform ribbon redraws as the playlist's energy arc.
Serving the UI from another origin (e.g. a dev server)? Set `CORS_ORIGINS=http://localhost:5173` and open the page with `?api=http://localhost:8000`.

## Try it
    curl -X POST localhost:8000/v1/playlists/generate -H "Content-Type: application/json" -d '{"prompt":"rainy Sunday focus, no vocals, 90 min"}'

## Deploy (Render, free tier)
1. `git init; git add .; git commit -m init`, push to a new GitHub repo.
2. Render dashboard -> New -> Blueprint -> pick the repo (reads render.yaml).
3. Set GROQ_API_KEY when prompted. Open `https://<service>.onrender.com/readyz`.
Free instances sleep when idle; the first request after sleep is slow.
Docker anywhere: `docker build -t playlist-ai .` then `docker run -p 8000:8000 --env-file .env playlist-ai`.

## Add an LLM provider
Implement `LLMClient.complete_json` in app/llm.py and register it in `make_llm`.

## Version a prompt
Copy prompts/<name>/v1.md to v2.md, edit, then change the version argument in `load_prompt` callers. The version is returned in `intent_source`.

## Known limits (honest list)
- Catalog is synthetic; swap `build_catalog()` for your loader.
- MiniLM embeds short tag sentences (genre, mood, activity), not audio or lyrics. If MiniLM fails to load, the app falls back to a non-semantic hash embedder and logs a warning (check `embedding` in /readyz).
- gpt-oss-120b is a reasoning model: expect higher latency than a small model. Timeouts are env-tunable (PARSE_TIMEOUT_S, NARRATE_TIMEOUT_S); measure p95 before trusting the 3.5 s target.
- Render free tier has 512 MB RAM; MiniLM + ONNX runtime should fit but I have not measured it.
- State (playlists, idempotency, rate limits) is in-memory: single instance only. Move to Postgres/Redis before scaling out.
- QdrantStore is written but not tested against a live cluster.
- Not implemented yet: OpenTelemetry, cost tracking, eval harness/CI gate, consent and deletion endpoints.
