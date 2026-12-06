# Repository Guidelines

## Project Overview

`1min-relay` is a single-file Flask/Waitress relay that exposes 1min.ai APIs as OpenAI-compatible endpoints. It targets clients that accept a custom OpenAI base URL; there is no database, queue, or background worker.

Implemented endpoints: `GET /`, `GET /v1/models`, `POST /v1/chat/completions` (streaming and non-streaming, optional image inputs), `POST /v1/images/generations`.

README claims “conversation history” and multi-document ingestion are aspirational, not implemented: `CONV_URL` (`main.py:56`) is unused, and chat content handling only recognizes `text`/`image_url` parts (`main.py:543-573`). Do not describe them as working features without changing code first.

## Architecture & Data Flow

Everything product-related is in `main.py` (~674 lines): import-time config, Flask app and limiter, helpers, four routes, and a `__main__`-only Waitress startup. No blueprints, packages, or service layers; keep changes in this one module unless the user asks to restructure.

- **Auth translation:** callers send `Authorization: Bearer <key>` via `get_api_key()` (`main.py:236`). Upstream chat/image calls use `API-KEY` (`main.py:540`, `:628`). Model discovery is the exception: it forwards `Authorization: Bearer ...` to `MODELS_URL` (`main.py:254-282`).
- **Models:** `static_models()` returns `CHAT_MODELS` or the configured subset; `discover_models(api_key)` (`main.py:285-311`) tries live fetch, then per-key cache, then static snapshot. `PERMIT_MODELS_FROM_SUBSET_ONLY=True` or a missing key returns static models without any upstream call. Cache is `_model_cache: dict[str, tuple[float, list[dict]]]` guarded by `_model_lock`, TTL `MODEL_CACHE_TTL`, monotonic timestamps, 256-entry clear.
- **Chat:** `build_prompt()`/`normalize_text()` flatten OpenAI messages into 1min.ai prompt text; `token_count()` uses Mistral tokenizer for `model.startswith("mistral")`, otherwise tiktoken, then word count as fallback. Optional `image_url` parts go through `upload_image()`; non-stream calls `CHAT_URL` with `json=payload`, stream calls `STREAM_URL` with `data=json.dumps(payload), stream=True`. Non-stream responses are normalized by `transform_chat()`; stream responses by `stream_chat()`.
- **Images:** `IMAGE_GENERATOR` payload to `FEATURES_URL?isStreaming=false`; result URLs are returned as OpenAI image objects. Valid models are restricted to `IMAGE_MODELS`.
- **Cross-cutting:** `@app.after_request add_common_headers()` adds CORS/Vary/X-Request-ID to every response; `OPTIONS` returns `("", 204)` via `cors()`; rate limits are 500/min for models/chat and 100/min for images, backed by memcached when reachable, else in-memory with a warning.
- **Errors:** `error()` maps codes `1002/1020/1021/1044/1412/1423/1405` to OpenAI-style envelopes `{"error": {"message", "type", "param": None, "code"}}`. Upstream 401 maps to `1020`; network failures go through `upstream_unavailable()` (502); bad upstream JSON goes through `upstream_invalid_response()` (502).
- **Startup:** only under `if __name__ == "__main__":` — logs banners, best-effort public IP via `api.ipify.org`, then `serve(app, host=HOST, port=PORT, threads=int(os.getenv("THREADS", "6")))` (`main.py:643-674`). Importing the module must not bind a port.

## Key Directories

- `/` — sole source directory: `main.py`, `requirements.txt`, Dockerfile/compose, README, LICENSE.
- `.github/` — `workflows/docker-publish.yml` (only CI workflow) and `dependabot.yml`. Deleted `docker_kokodev.yaml`, `dockerhub.yaml`, `FUNDING.yml`, and `.commitify/config.json` are absent in the worktree; do not reference them as current config.
- `.omp/` — ignored local editor/agent extension (`extensions/rtk.ts`); not part of the relay.
- No `src/`, `tests/`, `docs/`, or `scripts/` directories exist.

## Development Commands

```bash
python3 -m pip install -r requirements.txt          # all deps are exact-pinned
python3 main.py                                     # Waitress on HOST:PORT (default 0.0.0.0:5001)

PYTHONDONTWRITEBYTECODE=1 python3 -c "import ast,pathlib; ast.parse(pathlib.Path('main.py').read_text())"
PYTHONPYCACHEPREFIX=/tmp/relay-pycache python3 -m py_compile main.py

docker build -t 1min-relay:latest .
docker compose up -d                                # memcached + relay on 1min-relay-network
docker logs -f 1min-relay-container

curl -X GET http://localhost:5001/v1/models
curl -H "Authorization: Bearer $ONEMIN_API_KEY" http://localhost:5001/v1/models
```

`.gitignore` only covers `.DS_Store` and `.omp/`; `__pycache__/`, `.venv/`, and pytest caches are **not** ignored. Suppress bytecode or redirect it to `/tmp` when running checks.

## Code Conventions & Common Patterns

- **Style:** Python, 4-space indent, `snake_case` functions/routes (`get_api_key`, `build_prompt`, `transform_chat`, `stream_chat`, `discover_models`, `upstream_unavailable`), `UPPER_SNAKE_CASE` module constants (`CHAT_MODELS`, `IMAGE_MODELS`, `MODELS_URL`, `CORS_ORIGINS`, `MAX_UPLOAD_BYTES`). No formatter, linter, type checker, or `pyproject.toml`; do not introduce a second convention ad hoc.
- **Config:** all settings come from `os.getenv` at import time. Important names: `ONE_MIN_API_BASE`, `ONE_MIN_MODELS_API_URL`, `ONE_MIN_CHAT_API_URL`, `ONE_MIN_API_URL`, `ONE_MIN_CONVERSATION_API_URL`, `ONE_MIN_CONVERSATION_API_STREAMING_URL`, `ONE_MIN_ASSET_URL`, `SUBSET_OF_ONE_MIN_PERMITTED_MODELS`, `PERMIT_MODELS_FROM_SUBSET_ONLY`, `CORS_ALLOW_ORIGINS`, `MODEL_CACHE_TTL`, `MEMCACHED_HOST`/`MEM_HOST`, `MEMCACHED_PORT`/`MEM_PORT`, `APP_NAME`, `LOG_LEVEL`, `HOST`/`APP_HOST`, `PORT`/`APP_PORT`. `THREADS` is read at startup. No dotenv loader.
- **State/config patterns:** module globals, not dependency injection. `MODELS = MODEL_SUBSET if STRICT_MODELS else CHAT_MODELS`; `DEFAULT_CHAT_MODEL = "gpt-4.1-mini"`; image default `black-forest-labs/flux-schnell`; vision restricted to `VISION_MODELS`. Reuse the live→cached→static discovery chain and the locked, TTL-bounded per-key cache rather than replacing it with unbounded state.
- **Error handling:** validate caller JSON with `request.get_json(silent=True) or {}`; treat non-dict bodies as empty. `requests.RequestException` is the network boundary; response JSON shape failures are caught separately per route. Log with module `logger`; never echo caller keys in errors.
- **Streaming:** `Response(stream_chat(...), content_type="text/event-stream")`; generator uses `with resp:` to close upstream, emits `data: <json>\n\n` with `ensure_ascii=False`, one shared `chatcmpl-*` id, a terminal usage chunk, then exactly `data: [DONE]\n\n`.
- **Security:** `public_image_url()` resolves DNS and rejects non-global IPs (including IPv4-mapped IPv6); `upload_image()` disables redirects, rejects 3xx, caps payload at `MAX_UPLOAD_BYTES` (20 MiB), and accepts only `data:image/png;base64,` inline PNGs. Keep these guards when touching image code.
- **Timeouts:** models 10s, chat/images 120s, asset fetch/upload 60s, ipify 10s. Preserve them and the `stream=True`/`data=` distinction for streaming chat.
- **CORS:** default `*` when `CORS_ALLOW_ORIGINS` is empty; when set, only listed origins are allowed and `Origin` is echoed. No credentials/cookies are used.

## Important Files

- `main.py` — entry point and entire service: config globals, `memcached_ok()`, `token_count()`, `error()`, `get_api_key()`, `static_models()`, `fetch_remote_models()`, `discover_models()`, `build_prompt()`, `upload_image()`, `transform_chat()`, `stream_chat()`, routes, Waitress startup. Start here for behavior changes.
- `requirements.txt` — ten exact-pinned runtime deps, including direct import `tiktoken==0.14.0`. No dev/test requirements file.
- `Dockerfile` — `python:3.10-slim`, `pip install --no-cache-dir -r requirements.txt`, `COPY . .`, `EXPOSE 5001`, `CMD ["python", "main.py"]`. No `.dockerignore`.
- `docker-compose.yml` — `memcached` + `1min-relay` on `1min-relay-network`; relay image hardcoded to `kokofixcomputers/1min-relay:latest`; sets subset env and `PERMIT_MODELS_FROM_SUBSET_ONLY=False`.
- `.github/workflows/docker-publish.yml` — schedule `27 8 * * *`, push `main`/`v*.*.*`, PR `main`; matrix publishes Docker Hub `kokofixcomputers/1min-relay` and GHCR `${{ github.repository }}`; `latest=false` plus explicit `:latest`, scoped GHA cache, cosign signing; PRs build only. Login secrets: `DOCKER_USERNAME`/`DOCKER_PASSWORD` and `GITHUB_TOKEN`.
- `.github/dependabot.yml` — weekly pip updates at `/`.
- `README.md` — user-facing install/run/verification guide and env docs; `LICENSE` — MIT; `.gitignore` — `.DS_Store`, `.omp/`.

## Runtime/Tooling Preferences

- **Runtime:** Python 3.10 in Docker (`Dockerfile:1`); local Python 3.10+ is safest. No `pyproject.toml`, no `setup.py`, no Node/Bun toolchain for the product.
- **Package manager:** pip from `requirements.txt`; exact `==` pins. Do not add unpinned deps or a second manifest without need.
- **Server:** Waitress via `serve(...)` in `__main__`; do not replace with `app.run()` for deployment. Defaults `HOST=0.0.0.0`, `PORT=5001`, `THREADS=6`; `APP_HOST`/`APP_PORT` are legacy fallbacks.
- **Tooling constraints:** no test/lint/typecheck config; ad-hoc tools are not blessed by CI. Publish workflow action versions are SHA-pinned except `actions/checkout@v4`; preserve that and the registry matrix/secrets when editing it. Do not rely on deleted `.commitify/` gitmoji config.

## Testing & QA

There is **no automated test suite, no coverage config, no lint/type-check config, and no CI test job**. `pytest --collect-only` currently finds nothing and exits 5. No coverage target exists; `requirements.txt` does not include pytest.

Validate changes with targeted, ad-hoc checks instead:

1. AST parse or `py_compile` as shown above; keep generated bytecode outside the worktree.
2. In-process Flask `test_client()` script saved **outside** the repo. Set `MEMCACHED_HOST=127.0.0.1`, `MEMCACHED_PORT=1` before `import main` so the limiter probe fails fast, and set any env overrides before import too. Patch `main.requests.get`/`post`; cover success, validation errors, upstream 4xx/5xx/timeouts, malformed JSON, SSE with `data: [DONE]`, CORS headers, image upload paths, model cache hit/TTL/fallback, and strict-subset behavior. Do not hit `api.ipify.org` or real image URLs.
3. Live smoke: `python3 main.py`, then the `curl` commands above; send a chat request with `Authorization: Bearer ...`.
4. CI-equivalent build: `docker build -t 1min-relay:latest .`. `docker compose up -d` pulls the published Docker Hub image, not the local build; use `docker run ... 1min-relay:latest` for a local-image check.

When proposing a permanent test suite, add runner/config and a CI job deliberately; do not assume pytest, ruff, or coverage tooling is already configured.
