import base64
import hashlib
import ipaddress
import json
import logging
import os
import socket
import threading
import time
import uuid
import warnings
from io import BytesIO
from urllib.parse import urlparse

import coloredlogs
import requests
import tiktoken
from flask import Flask, Response, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from pymemcache.client.base import Client
from waitress import serve

from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

try:
    import printedcolors
except Exception:
    class _Color:
        class fg:
            lightcyan = ""
        reset = ""
    printedcolors = type("printedcolors", (), {"Color": _Color})()

warnings.filterwarnings("ignore", category=UserWarning, module="flask_limiter.extension")

APP_NAME = os.getenv("APP_NAME", "relay")
logger = logging.getLogger(APP_NAME)
coloredlogs.install(level=os.getenv("LOG_LEVEL", "INFO"), logger=logger)

PORT = int(os.getenv("PORT", os.getenv("APP_PORT", 5001)))
HOST = os.getenv("HOST", os.getenv("APP_HOST", "0.0.0.0"))
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "").split(",") if o.strip()]
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

API_BASE = os.getenv("ONE_MIN_API_BASE", "https://api.1min.ai/api")
MODELS_URL = os.getenv(
    "ONE_MIN_MODELS_API_URL",
    f"{API_BASE.rstrip('/').removesuffix('/api')}/openai/v1/models",
)
MODEL_CACHE_TTL = int(os.getenv("MODEL_CACHE_TTL", "300"))
CHAT_URL = os.getenv("ONE_MIN_CHAT_API_URL", f"{API_BASE}/chat-with-ai")
FEATURES_URL = os.getenv("ONE_MIN_API_URL", f"{API_BASE}/features")
CONV_URL = os.getenv("ONE_MIN_CONVERSATION_API_URL", f"{API_BASE}/conversations")
STREAM_URL = os.getenv(
    "ONE_MIN_CONVERSATION_API_STREAMING_URL",
    f"{API_BASE}/chat-with-ai?isStreaming=true",
)
ASSET_URL = os.getenv("ONE_MIN_ASSET_URL", f"{API_BASE}/assets")

CHAT_MODELS = [
    "gpt-3.5-turbo",
    "gpt-4-turbo",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "o3",
    "o3-mini",
    "deepseek-flash",
    "deepseek-v4-pro",
    "qwen-flash",
    "qwen-plus",
    "qwen-max",
    "qwen-vl-plus",
    "qwen-vl-max",
    "qwen3-max",
    "qwen3-8b",
    "qwen3-vl-flash",
    "qwen3-vl-plus",
    "qwen3.6-flash",
    "qwen3.6-max-preview",
    "qwen3.6-plus",
    "qwen3.7-flash",
    "qwen3.7-max",
    "qwen3.7-plus",
    "qwen3.8-flash",
    "qwen3.8-max",
    "qwen4-max",
    "glm-5",
    "glm-5.1",
    "glm-5.2",
    "glm-5.3",
    "glm-5.3-flash",
    "magistral-medium-latest",
    "magistral-small-latest",
    "ministral-14b-latest",
    "mistral-large-2512",
    "mistral-large-4",
    "mistral-large-latest",
    "mistral-medium-3-5",
    "mistral-medium-latest",
    "mistral-small-2603",
    "mistral-small-latest",
    "open-mistral-nemo",
    "moonshotai/kimi-k2.6",
    "moonshotai/kimi-k2.7-code",
    "moonshotai/kimi-k3.1-pro",
    "meta/muse-spark-1.1",
    "meta/muse-spark-1.2",
    "meta/muse-spark-1.3",
    "meta/muse-wonder",
    "meta/muse-ember",
]

VISION_MODELS = {"gpt-4o", "gpt-4o-mini", "gpt-4-turbo"}

IMAGE_MODELS = {
    "stable-image",
    "stable-diffusion-xl-1024-v1-0",
    "stable-diffusion-v1-6",
    "esrgan-v1-x2plus",
    "clipdrop",
    "midjourney",
    "midjourney_6_1",
    "6b645e3a-d64f-4341-a6d8-7a3690fbf042",
    "b24e16ff-06e3-43eb-8d33-4416c2d75876",
    "e71a1c2f-4f80-4800-934f-2c68979d8cc8",
    "1e60896f-3c26-4296-8ecc-53e2afecc132",
    "aa77f04e-3eec-4034-9c07-d0f619684628",
    "2067ae52-33fd-4a82-bb92-c2c55e7d2786",
    "black-forest-labs/flux-schnell",
}

MODEL_SUBSET = [
    m.strip()
    for m in os.getenv("SUBSET_OF_ONE_MIN_PERMITTED_MODELS", "gpt-4.1-mini,gpt-4o,deepseek-flash").split(",")
    if m.strip()
]
STRICT_MODELS = os.getenv("PERMIT_MODELS_FROM_SUBSET_ONLY", "false").lower() == "true"
MODELS = MODEL_SUBSET if STRICT_MODELS else CHAT_MODELS
DEFAULT_CHAT_MODEL = "gpt-4.1-mini"

MEM_HOST = os.getenv("MEMCACHED_HOST", os.getenv("MEM_HOST", "memcached"))
MEM_PORT = int(os.getenv("MEMCACHED_PORT", os.getenv("MEM_PORT", 11211)))

app = Flask(__name__)


@app.after_request
def add_common_headers(resp):
    origin = request.headers.get("Origin", "")
    if not CORS_ORIGINS or origin in CORS_ORIGINS:
        resp.headers["Access-Control-Allow-Origin"] = origin if CORS_ORIGINS else "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Vary"] = "Origin"
    resp.headers["X-Request-ID"] = str(uuid.uuid4())
    return resp


def memcached_ok(host: str = MEM_HOST, port: int = MEM_PORT) -> bool:
    try:
        c = Client((host, port))
        c.set("relay_test", b"1")
        ok = c.get("relay_test") == b"1"
        c.delete("relay_test")
        return ok
    except Exception:
        return False


if memcached_ok():
    limiter = Limiter(get_remote_address, app=app, storage_uri=f"memcached://{MEM_HOST}:{MEM_PORT}")
else:
    limiter = Limiter(get_remote_address, app=app)
    logger.warning("Memcached unavailable; using in-memory rate limiting.")


def token_count(text: str, model: str = "gpt-4") -> int:
    try:
        if model.startswith("mistral"):
            tok = MistralTokenizer.from_model("open-mistral-nemo")
            req = ChatCompletionRequest(messages=[UserMessage(content=text)], model="open-mistral-nemo")
            return len(tok.encode_chat_completion(req).tokens)
        enc = tiktoken.encoding_for_model(model if model in {"gpt-3.5-turbo", "gpt-4"} else "gpt-4")
        return len(enc.encode(text))
    except Exception:
        return len(text.split())


def error(code: int, model: str | None = None, key: str | None = None):
    mapping = {
        1002: ("The model does not exist.", "invalid_request_error", "model_not_found", 400),
        1020: (f"Incorrect API key provided{': ' + key if key else ''}.", "authentication_error", "invalid_api_key", 401),
        1021: ("Invalid Authentication", "invalid_request_error", None, 401),
        1212: ("Incorrect Endpoint. Please use the /v1/chat/completions endpoint.", "invalid_request_error", "model_not_supported", 400),
        1044: ("This model does not support image inputs.", "invalid_request_error", "model_not_supported", 400),
        1412: ("No message provided.", "invalid_request_error", "invalid_request_error", 400),
        1423: ("No content in last message.", "invalid_request_error", "invalid_request_error", 400),
        1405: ("Method Not Allowed", "invalid_request_error", None, 405),
    }
    msg, typ, err_code, http = mapping.get(code, ("Unknown error", "unknown_error", None, 400))
    if model:
        msg = msg.replace("does not exist.", f"does not exist: {model}.")
    payload = {"error": {"message": msg, "type": typ, "param": None, "code": err_code}}
    return jsonify(payload), http


def cors():
    return "", 204


def get_api_key():
    h = request.headers.get("Authorization", "")
    if not h.startswith("Bearer "):
        return None
    return h.split(" ", 1)[1].strip() or None


_model_cache: dict[str, tuple[float, list[dict]]] = {}
_model_lock = threading.Lock()


def static_models() -> list[dict]:
    return [
        {"id": m, "object": "model", "owned_by": "1minai", "created": 1727389042}
        for m in MODELS
    ]


def fetch_remote_models(api_key: str) -> list[dict]:
    r = requests.get(
        MODELS_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=10,
    )
    r.raise_for_status()
    payload = r.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ValueError("invalid models response")
    models = []
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id:
            continue
        models.append(
            {
                "id": model_id,
                "object": "model",
                "created": item.get("created", 1727389042),
                "owned_by": item.get("owned_by", "1minai"),
            }
        )
    if not models:
        raise ValueError("empty models response")
    return models


def discover_models(api_key: str | None = None) -> list[dict]:
    """Return live model objects when a caller key is available.

    The upstream catalog is cached per key for MODEL_CACHE_TTL seconds.
    Failures fall back to cached data, then the static docs snapshot.
    """
    if STRICT_MODELS or not api_key:
        return static_models()

    key_hash = hashlib.sha256(api_key.encode()).hexdigest()
    now = time.monotonic()
    with _model_lock:
        cached = _model_cache.get(key_hash)
    if cached and now - cached[0] < MODEL_CACHE_TTL:
        return cached[1]

    try:
        models = fetch_remote_models(api_key)
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        logger.warning("Model discovery failed (%s); using fallback list.", exc)
        return cached[1] if cached else static_models()

    with _model_lock:
        if len(_model_cache) >= 256:
            _model_cache.clear()
        _model_cache[key_hash] = (now, models)
    return models


def normalize_text(content):
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    txt = item["text"]
                    parts.append("".join(txt) if isinstance(txt, list) else str(txt))
        return "\n".join(parts).strip()
    return str(content).strip() if content is not None else ""


def build_prompt(messages, new_input=""):
    lines = ["Conversation History:\n"]
    for msg in messages:
        role = str(msg.get("role", "")).capitalize()
        content = normalize_text(msg.get("content", ""))
        lines.append(f"{role}: {content}")
    if messages:
        lines.append("Respond like normal. Do not add role labels.")
        lines.append("User Message:\n")
    lines.append(new_input)
    return "\n".join(lines)


def upstream_error(resp):
    if resp.status_code == 401:
        return error(1020)
    try:
        j = resp.json()
        detail = j.get("message") or j.get("error") or j.get("detail") or resp.text[:500]
    except Exception:
        detail = resp.text[:500] if getattr(resp, "text", None) else "No response body"
    payload = {
        "error": {
            "message": f"1min.ai API error ({resp.status_code}): {detail}",
            "type": "upstream_error",
            "param": None,
            "code": f"upstream_{resp.status_code}",
        }
    }
    return jsonify(payload), resp.status_code


def relay_error(message: str, code: str, status: int = 502):
    return jsonify({"error": {"message": message, "type": "upstream_error", "param": None, "code": code}}), status


def upstream_unavailable():
    logger.exception("1min.ai request failed")
    return relay_error("Unable to reach the 1min.ai API.", "upstream_unavailable")


def upstream_invalid_response():
    return relay_error("Invalid response from the 1min.ai API.", "upstream_invalid_response")


def public_image_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        infos = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    except (OSError, ValueError):
        return False
    for info in infos:
        addr = ipaddress.ip_address(info[4][0])
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        if not addr.is_global:
            return False
    return bool(infos)


def upload_image(url: str, headers: dict) -> str:
    if url.startswith("data:image/png;base64,"):
        data = base64.b64decode(url.split(",", 1)[1], validate=True)
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("image too large")
        fileobj = BytesIO(data)
    else:
        if not public_image_url(url):
            raise ValueError("image URL is not a public http(s) URL")
        with requests.get(url, timeout=60, stream=True, allow_redirects=False) as r:
            if 300 <= r.status_code < 400:
                raise ValueError("image URL redirects are not allowed")
            r.raise_for_status()
            chunks = []
            size = 0
            for chunk in r.iter_content(64 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise ValueError("image too large")
                chunks.append(chunk)
        fileobj = BytesIO(b"".join(chunks))
    files = {"asset": (f"relay-{uuid.uuid4()}", fileobj, "image/png")}
    r = requests.post(ASSET_URL, files=files, headers=headers, timeout=60)
    r.raise_for_status()
    return r.json()["fileContent"]["path"]


def transform_chat(resp_json, model: str, prompt_tokens: int):
    text = resp_json["aiRecord"]["aiRecordDetail"]["resultObject"][0]
    comp_tokens = token_count(text, model)
    return {
        "id": f"chatcmpl-{uuid.uuid4()}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "total_tokens": prompt_tokens + comp_tokens,
        },
    }


def stream_chat(resp, model: str, prompt_tokens: int):
    stream_id = f"chatcmpl-{uuid.uuid4()}"
    chunks = []

    with resp:
        for raw in resp.iter_lines(decode_unicode=False):
            if raw == b"":
                continue
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                line = raw.decode("utf-8", errors="replace")

            if not line.startswith("data:"):
                continue

            data = line.split(":", 1)[1].strip()
            if data == "[DONE]":
                break

            try:
                parsed = json.loads(data)
                content = parsed.get("content") or (parsed.get("delta") or {}).get("content") or ""
            except Exception:
                content = data

            if not content:
                continue

            chunks.append(content)
            yield "data: " + json.dumps(
                {
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
                },
                ensure_ascii=False,
            ) + "\n\n"

    full_text = "".join(chunks)
    comp_tokens = token_count(full_text, model)
    yield "data: " + json.dumps(
        {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens,
                "total_tokens": prompt_tokens + comp_tokens,
            },
        },
        ensure_ascii=False,
    ) + "\n\n"
    yield "data: [DONE]\n\n"


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        ip = socket.gethostbyname(socket.gethostname())
        return f"Congratulations! Your API is working!\n\nEndpoint: {ip}:{PORT}/v1"
    return error(1405)


@app.route("/v1/models", methods=["GET"])
@limiter.limit("500 per minute")
def models():
    data = discover_models(get_api_key())
    return jsonify({"data": data, "object": "list"})


@app.route("/v1/chat/completions", methods=["POST", "OPTIONS"])
@limiter.limit("500 per minute")
def chat():
    if request.method == "OPTIONS":
        return cors()

    api_key = get_api_key()
    if not api_key:
        return error(1021)

    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        data = {}
    messages = data.get("messages") or []
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        return error(1412)

    last = messages[-1].get("content")
    if not last:
        return error(1423)

    model = data.get("model", DEFAULT_CHAT_MODEL)
    if STRICT_MODELS and model not in MODELS:
        return error(1002, model)

    headers = {"API-KEY": api_key, "Content-Type": "application/json"}
    prompt = build_prompt(messages, data.get("new_input", ""))

    attachments = None
    content = messages[-1].get("content")
    if isinstance(content, list):
        if model not in VISION_MODELS:
            return error(1044, model)
        image_paths = []
        text_parts = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if "text" in item:
                txt = item["text"]
                text_parts.append("".join(txt) if isinstance(txt, list) else str(txt))
            if "image_url" in item:
                try:
                    image_paths.append(upload_image(item["image_url"]["url"], headers))
                except Exception as e:
                    logger.exception("image upload failed: %s", e)
        if image_paths:
            attachments = {"images": image_paths}
        if text_parts:
            prompt = build_prompt(messages[:-1] + [{"role": "user", "content": "\n".join(text_parts)}], data.get("new_input", ""))

    prompt_tokens = token_count(prompt, model)
    payload = {
        "type": "UNIFY_CHAT_WITH_AI",
        "model": model,
        "promptObject": {"prompt": prompt},
    }
    if attachments:
        payload["promptObject"]["attachments"] = attachments

    if not data.get("stream", False):
        try:
            r = requests.post(CHAT_URL, json=payload, headers=headers, timeout=120)
        except requests.RequestException:
            return upstream_unavailable()
        if r.status_code != 200:
            return upstream_error(r)
        try:
            out = transform_chat(r.json(), model, prompt_tokens)
        except (ValueError, KeyError, TypeError, IndexError):
            return upstream_invalid_response()
        return jsonify(out)

    try:
        r = requests.post(STREAM_URL, data=json.dumps(payload), headers=headers, stream=True, timeout=120)
    except requests.RequestException:
        return upstream_unavailable()
    if r.status_code != 200:
        r.close()
        return upstream_error(r)
    return Response(stream_chat(r, model, prompt_tokens), content_type="text/event-stream")


@app.route("/v1/images/generations", methods=["POST", "OPTIONS"])
@limiter.limit("100 per minute")
def images():
    if request.method == "OPTIONS":
        return cors()

    api_key = get_api_key()
    if not api_key:
        return error(1021)

    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        data = {}
    prompt = data.get("prompt")
    if not prompt:
        return error(1412)

    model = data.get("model", "black-forest-labs/flux-schnell")
    if model not in IMAGE_MODELS:
        return error(1002, model)

    payload = {
        "type": "IMAGE_GENERATOR",
        "model": model,
        "promptObject": {
            "prompt": prompt,
            "n": data.get("n", 1),
            "size": data.get("size", "1024x1024"),
        },
    }
    headers = {"API-KEY": api_key, "Content-Type": "application/json"}

    try:
        r = requests.post(f"{FEATURES_URL}?isStreaming=false", json=payload, headers=headers, timeout=120)
    except requests.RequestException:
        return upstream_unavailable()
    if r.status_code != 200:
        return upstream_error(r)
    try:
        urls = r.json()["aiRecord"]["aiRecordDetail"]["resultObject"]
    except (ValueError, KeyError, TypeError):
        return upstream_invalid_response()
    return jsonify({"created": int(time.time()), "data": [{"url": u} for u in urls]})


if __name__ == "__main__":
    ip = socket.gethostbyname(socket.gethostname())
    try:
        pub = requests.get("https://api.ipify.org", timeout=10).text.strip()
    except requests.RequestException:
        pub = "unavailable"
        logger.warning("Could not determine public IP; continuing without it.")

    # Startup banner (simple “ad”)
    logger.info(
        f"""{printedcolors.Color.fg.lightcyan}
====================================================
Enjoying this self-hosted relay?
You can get a hosted, managed version at:
  https://shop.kokodev.cc
with extra features like video generation,
failover nodes, and more.
====================================================
{printedcolors.Color.reset}"""
    )

    logger.info(
        f"""{printedcolors.Color.fg.lightcyan}
Server ready:
Internal IP: {ip}:{PORT}
Public IP: {pub}
OpenAI-compatible endpoint:
{ip}:{PORT}/v1
{printedcolors.Color.reset}"""
    )

    serve(app, host=HOST, port=PORT, threads=int(os.getenv("THREADS", "6")))
