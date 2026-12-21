"""Transcribe audio that only your home or office network serves, on a Modal GPU.

A Modal function cannot run a VPN: its container has no TUN device and no
privileges. flextunnel (https://flexaccess.dev/flextunnel) needs neither. Its
client is one ordinary process that opens an HTTP proxy on the container's
loopback and dials out to a flextunnel server at your site. ffmpeg reads the
audio through that proxy, faster-whisper transcribes it, and the transcript can
be written back to an S3-compatible store at the same site.

Usage (from this folder; the README has the one-time setup):

    # once: make the client's key inside Modal and print its public key ID
    # (its own app, keygen_app.py, so it runs before the server's Secret exists)
    uv run modal run keygen_app.py::flextunnel_keygen

    # no GPU: check the tunnel and time the fetch before paying for a GPU
    uv run modal run transcribe_app.py::check --url https://media.home.example/talk.mp3

    # transcribe; the JSONL is written to ./talk.jsonl
    uv run modal run transcribe_app.py --url https://media.home.example/talk.mp3

    # also put the JSONL in a private S3 store (a trailing / appends talk.jsonl)
    TRANSCRIBE_S3_SECRET=s3-store uv run modal run transcribe_app.py \
        --url https://media.home.example/talk.mp3 --upload s3://transcripts/

    # deploy, so other code can call it with modal.Function.from_name(...)
    uv run modal deploy transcribe_app.py
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import modal

APP_NAME = "flextunnel-transcribe"
DEFAULT_MODEL = "large-v3-turbo"
CACHE_DIR = "/model-cache"  # mount point of the model-weights volume
SAMPLE_RATE = 16000  # what the model takes

# Read on your machine when the app is run or deployed, not in the container:
#   TRANSCRIBE_GPU=T4 ...        another GPU type (A10G, L40S, ...)
#   TRANSCRIBE_GPU=cpu ...       no GPU: slow, but fine for a short test
#   TRANSCRIBE_S3_SECRET=name    the Modal Secret of the S3 store, for --upload
_gpu = os.environ.get("TRANSCRIBE_GPU", "L4")
GPU = None if _gpu.lower() in ("", "cpu", "none") else _gpu
S3_SECRET = os.environ.get("TRANSCRIBE_S3_SECRET", "")
S3_SECRET_KEYS = ["S3_ENDPOINT_URL", "S3_REGION", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY"]

# A client and a server connect when they speak the same protocol version, so
# this is pinned: move it when you upgrade the server.
FLEXTUNNEL_VERSION = "0.0.141"
FLEXTUNNEL_IMAGE = f"ghcr.io/flexaccessdev/flextunnel:v{FLEXTUNNEL_VERSION}"
# The Modal Secret that says which server to dial and what to send through it.
FLEXTUNNEL_SECRET = "flextunnel-server"
FLEXTUNNEL_SECRET_KEYS = [
    "FLEXTUNNEL_SERVER_NODE_ID",  # the server's endpoint ID (flextunnel show-iroh-id)
    "FLEXTUNNEL_SERVER_FINGERPRINT",  # SHA384:..., the server's key fingerprint
    "FLEXTUNNEL_ROUTED_DOMAINS",  # comma-separated, e.g. media.home.example,s3.home.example
]
FLEXTUNNEL_DEST_NAME = "home"
FLEXTUNNEL_HTTP_PORT = 8081
FLEXTUNNEL_DIR = "/flextunnel"  # mount point of the client-key volume
FLEXTUNNEL_KEY = f"{FLEXTUNNEL_DIR}/client.key"

app = modal.App(APP_NAME)

# Model weights, downloaded on the first run and reused after it.
cache_volume = modal.Volume.from_name("flextunnel-transcribe-cache", create_if_missing=True)
# The flextunnel client's private key, made there by keygen_app.py.
key_volume = modal.Volume.from_name("flextunnel-client", create_if_missing=True)

COPY_FLEXTUNNEL = f"COPY --from={FLEXTUNNEL_IMAGE} /usr/local/bin/flextunnel /usr/local/bin/flextunnel"

# Small image for `check`, which needs no GPU.
light_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .dockerfile_commands(COPY_FLEXTUNNEL)
    .env({"PYTHONUNBUFFERED": "1"})
)

# NVIDIA's runtime image has the cuBLAS and cuDNN 9 libraries faster-whisper's
# GPU backend loads. The flextunnel binary is the only thing the tunnel adds.
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("ffmpeg")
    .uv_pip_install("faster-whisper==1.2.1")
    .dockerfile_commands(COPY_FLEXTUNNEL)
    .env({"PYTHONUNBUFFERED": "1"})
)


# --- the tunnel ---------------------------------------------------------------


def _wait_for_port(port: int, proc: subprocess.Popen, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"flextunnel client exited with code {proc.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"flextunnel client did not open port {port} within {timeout:.0f}s")


def _check_server(proxy: str, timeout: float = 45.0) -> None:
    """Fail now, not mid-transcription, unless the server is up and admits this client.

    Starting the client connects nothing. The server's status page is answered
    by the server, through the tunnel, so asking for it makes the client dial
    and authenticate before the fetch and the model load. In `transcribe` the
    GPU is already allocated by then; `check` asks the same without one.
    """
    url = f"http://flextunnel.internal/servers/{FLEXTUNNEL_DEST_NAME}/status.json"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy}))
    try:
        with opener.open(url, timeout=timeout) as resp:
            resp.read()
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError(
            f"the flextunnel server is not reachable or does not admit this client ({e}). "
            "Start it first, check that its authorized_clients file has this client's "
            "public key ID (flextunnel_keygen prints it), and that the "
            f"{FLEXTUNNEL_SECRET!r} secret names this server."
        ) from e
    print("flextunnel: server reachable, client authenticated", flush=True)


def _print_path(when: str) -> None:
    """Log how the client reaches the server: directly, or through a relay.

    Diagnostic only, so it never raises: a status that cannot be read is
    logged and the run goes on. `client status` finds the running client by
    its control socket.
    """
    try:
        res = subprocess.run(
            ["flextunnel", "client", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        paths = json.loads(res.stdout)["connections"].get(FLEXTUNNEL_DEST_NAME, {}).get("paths", [])
        used = [p for p in paths if p.get("selected")] or paths
        shown = ", ".join(p["display"] for p in used) or "not connected"
        relayed = bool(used) and all(p["kind"] == "relay" for p in used)
    except Exception as e:  # noqa: BLE001 - must not change the run's outcome
        print(f"flextunnel path ({when}): unknown, could not read the client's status ({e!r})", flush=True)
        return
    print(f"flextunnel path ({when}): {shown}", flush=True)
    if relayed:
        print(
            "flextunnel: the connection is relayed, not direct. The public relays limit "
            "the rate of what they carry, so a large fetch will be slow (see README).",
            flush=True,
        )


@contextmanager
def flextunnel_proxy(workdir: Path) -> Iterator[str]:
    """Run a flextunnel client for the length of the block; yield its HTTP proxy URL.

    Only requests for the routed domains go through the tunnel. Anything else
    sent to the proxy, and everything that does not use it, connects directly.
    """
    missing = [k for k in FLEXTUNNEL_SECRET_KEYS if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"secret {FLEXTUNNEL_SECRET!r} lacks {', '.join(missing)}")
    if not Path(FLEXTUNNEL_KEY).exists():
        raise RuntimeError("no client key; run: modal run keygen_app.py::flextunnel_keygen")
    routed = [d.strip() for d in os.environ["FLEXTUNNEL_ROUTED_DOMAINS"].split(",") if d.strip()]
    # A private copy of the key, readable by its owner only.
    key = workdir / "client.key"
    key.write_bytes(Path(FLEXTUNNEL_KEY).read_bytes())
    key.chmod(0o600)
    config = workdir / "client.toml"
    config.write_text(
        f"http_port = {FLEXTUNNEL_HTTP_PORT}\n"
        f"auth_key_file = {json.dumps(str(key))}\n"
        "\n[[destinations]]\n"
        f"name = {json.dumps(FLEXTUNNEL_DEST_NAME)}\n"
        f"server_node_id = {json.dumps(os.environ['FLEXTUNNEL_SERVER_NODE_ID'])}\n"
        f"server_fingerprint = {json.dumps(os.environ['FLEXTUNNEL_SERVER_FINGERPRINT'])}\n"
        f"routed_domains = {json.dumps(routed)}\n",
        encoding="utf-8",
    )
    # Its own session: when Modal interrupts the function (a cancel or an app
    # stop arrives as SIGINT), the client has to outlive the interrupt long
    # enough for the upload in transcribe's `finally`. It is stopped below.
    proc = subprocess.Popen(["flextunnel", "client", "start", "-c", str(config)], start_new_session=True)
    try:
        _wait_for_port(FLEXTUNNEL_HTTP_PORT, proc)
        proxy = f"http://127.0.0.1:{FLEXTUNNEL_HTTP_PORT}"
        _check_server(proxy)
        _print_path("connected")
        yield proxy
    finally:
        try:
            # The path can change during a run, for example relay first, then direct.
            if proc.poll() is None:
                _print_path("at end")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


# --- fetching -----------------------------------------------------------------


def _fetch_audio(url: str, dest: Path, proxy: str) -> tuple[float, float]:
    """Read the URL with ffmpeg, through the proxy, into 16 kHz mono 16-bit PCM.

    Returns (seconds of audio, seconds it took). The time is decided mostly by
    the upload speed of the site that serves the audio, and all of it is billed.

    -xerror makes the read and decoding errors ffmpeg detects fatal, so a
    download it sees break fails the run, and so does a file with a damaged
    frame. It is not a completeness check: some interrupted transfers look
    like a normal end to ffmpeg (a chunked response that stops early, a
    skipped HLS segment), and this sample does not verify that the whole
    recording arrived (see README).
    """
    # ffmpeg sends http:// and https:// (as CONNECT) through http_proxy. The
    # S3 keys stay out of its environment.
    env = {k: v for k, v in os.environ.items() if k not in S3_SECRET_KEYS}
    env["http_proxy"] = proxy
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "warning",
        "-rw_timeout", "30000000",  # give up on a connection that is silent for 30 s
        "-xerror",
        "-i", url,
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le",
        "-y", str(dest),
    ]  # fmt: skip
    started = time.monotonic()
    subprocess.run(cmd, check=True, env=env)
    took = time.monotonic() - started
    audio = dest.stat().st_size / (SAMPLE_RATE * 2)  # two bytes a sample
    rate = f"{audio / took:.0f}x real time" if took > 0 else "instant"
    print(f"fetch: {audio:.0f} s of audio in {took:.1f} s ({rate})", flush=True)
    return audio, took


# --- the optional upload --------------------------------------------------------


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    if not uri.startswith("s3://") or not bucket or not key or key.endswith("/"):
        raise ValueError(f"upload_to must be s3://bucket/key, got {uri!r}")
    return bucket, key


def _s3_put(path: Path, uri: str, proxy: str) -> None:
    """PUT one file to an S3-compatible store (path-style URL, AWS Signature V4)."""
    bucket, key = _parse_s3_uri(uri)
    endpoint = urllib.parse.urlsplit(os.environ["S3_ENDPOINT_URL"])
    region = os.environ["S3_REGION"]
    body = path.read_bytes()
    canonical_uri = f"{endpoint.path.rstrip('/')}/{bucket}/{urllib.parse.quote(key, safe='/~')}"
    now = datetime.datetime.now(datetime.UTC)
    amz_date, date = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(body).hexdigest()
    headers = {"host": endpoint.netloc, "x-amz-content-sha256": payload_hash, "x-amz-date": amz_date}
    signed_headers = ";".join(sorted(headers))
    canonical_request = "\n".join(
        ["PUT", canonical_uri, "", *(f"{k}:{headers[k]}" for k in sorted(headers)), "", signed_headers, payload_hash]
    )
    scope = f"{date}/{region}/s3/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical_request.encode()).hexdigest()])
    signing_key = f"AWS4{os.environ['S3_SECRET_ACCESS_KEY']}".encode()
    for part in (date, region, "s3", "aws4_request"):
        signing_key = hmac.new(signing_key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(signing_key, to_sign.encode(), hashlib.sha256).hexdigest()
    request = urllib.request.Request(
        f"{endpoint.scheme}://{endpoint.netloc}{canonical_uri}",
        data=body,
        method="PUT",
        headers={
            **{k: v for k, v in headers.items() if k != "host"},
            "Content-Type": "application/x-ndjson",
            "Authorization": (
                f"AWS4-HMAC-SHA256 Credential={os.environ['S3_ACCESS_KEY_ID']}/{scope}, "
                f"SignedHeaders={signed_headers}, Signature={signature}"
            ),
        },
    )
    # The store is reached like the audio: through the proxy, so through the
    # tunnel when its hostname is a routed domain.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    with opener.open(request, timeout=120) as resp:
        resp.read()


def _upload_best_effort(path: Path, uri: str, proxy: str) -> None:
    """Upload the transcript once. Never raises: a failure is only logged.

    Best effort on purpose, not a delivery guarantee: one attempt, no retries,
    nothing kept for later. It runs from a `finally`, so a hard kill (out of
    memory, the function timeout, a host failure) skips it. A run that
    completes still returns its JSONL to the caller.
    """
    try:
        if not path.exists():
            print(f"s3 upload: skipped, {path.name} was never written", flush=True)
            return
        missing = [k for k in S3_SECRET_KEYS if not os.environ.get(k)]
        if missing:
            raise RuntimeError(
                f"no S3 store configured (missing {', '.join(missing)}); "
                "run or deploy with TRANSCRIBE_S3_SECRET=<secret name>"
            )
        _s3_put(path, uri, proxy)
        print(f"s3 upload: {path.stat().st_size} bytes -> {uri}", flush=True)
    except Exception as e:  # noqa: BLE001 - best effort: must not mask the run's outcome
        detail = ""
        if isinstance(e, urllib.error.HTTPError):
            try:
                detail = e.read(500).decode(errors="replace")
            except Exception as read_error:  # noqa: BLE001 - the connection can drop mid-body
                detail = f"(error body not read: {read_error!r})"
        print(f"s3 upload to {uri} failed: {e!r} {detail}", flush=True)


# --- the Modal functions --------------------------------------------------------


@app.function(
    image=light_image,
    volumes={FLEXTUNNEL_DIR: key_volume},
    secrets=[modal.Secret.from_name(FLEXTUNNEL_SECRET, required_keys=FLEXTUNNEL_SECRET_KEYS)],
    timeout=30 * 60,
)
def check(url: str = "") -> None:
    """Without a GPU: connect to the server and, given a URL, time fetching it.

    Run this before `transcribe`. The path line shows whether the connection
    is direct or relayed, and the fetch line shows how long a GPU would have
    sat waiting for the same audio.
    """
    with tempfile.TemporaryDirectory() as tmp, flextunnel_proxy(Path(tmp)) as proxy:
        if url:
            _fetch_audio(url, Path(tmp) / "audio.pcm", proxy)


@app.function(
    image=gpu_image,
    gpu=GPU,
    volumes={CACHE_DIR: cache_volume, FLEXTUNNEL_DIR: key_volume},
    timeout=60 * 60,
    secrets=[
        modal.Secret.from_name(FLEXTUNNEL_SECRET, required_keys=FLEXTUNNEL_SECRET_KEYS),
        *([modal.Secret.from_name(S3_SECRET, required_keys=S3_SECRET_KEYS)] if S3_SECRET else []),
    ],
)
def transcribe(url: str, language: str = "", model: str = DEFAULT_MODEL, upload_to: str = "") -> str:
    """Fetch the audio at `url` through the tunnel, transcribe it, return JSONL.

    Each line is {"type": "transcript", "start", "end", "text"}. The last line
    is {"type": "stream_end"} once all the audio that was fetched has been
    transcribed; it does not say the whole recording was fetched. With
    `upload_to` (s3://bucket/key) the JSONL is also uploaded when the run ends,
    however it ends: a failed or interrupted run leaves its partial transcript
    there, without that last line.
    """
    import ctranslate2
    import numpy as np
    from faster_whisper import WhisperModel

    if upload_to:
        _parse_s3_uri(upload_to)  # fail before transcribing, not after
    timings: dict[str, float] = {}
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp, flextunnel_proxy(Path(tmp)) as proxy:
        timings["tunnel"] = time.monotonic() - started
        out = Path(tmp) / "transcript.jsonl"
        try:
            pcm = Path(tmp) / "audio.pcm"
            _, timings["fetch"] = _fetch_audio(url, pcm, proxy)
            audio = np.fromfile(pcm, dtype=np.int16).astype(np.float32) / 32768.0

            # Model weights come from Hugging Face over https, directly: this
            # process has no proxy set, only ffmpeg and the upload use it.
            started = time.monotonic()
            on_gpu = ctranslate2.get_cuda_device_count() > 0
            whisper = WhisperModel(
                model,
                device="cuda" if on_gpu else "cpu",
                compute_type="float16" if on_gpu else "int8",
                download_root=f"{CACHE_DIR}/faster-whisper",
            )
            timings["model"] = time.monotonic() - started

            started = time.monotonic()
            # vad_filter drops the silence, so the model only sees speech.
            segments, _info = whisper.transcribe(audio, language=language or None, vad_filter=True)
            with out.open("w", encoding="utf-8") as f:
                for segment in segments:  # a generator: each segment is transcribed here
                    entry = {
                        "type": "transcript",
                        "start": round(segment.start, 2),
                        "end": round(segment.end, 2),
                        "text": segment.text.strip(),
                    }
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    f.flush()
                f.write(json.dumps({"type": "stream_end"}) + "\n")
            timings["transcribe"] = time.monotonic() - started
        finally:
            # Also on failure or interruption, while the tunnel is still up.
            if upload_to:
                started = time.monotonic()
                _upload_best_effort(out, upload_to, proxy)
                timings["upload"] = time.monotonic() - started
            print("time: " + ", ".join(f"{k} {v:.1f} s" for k, v in timings.items()), flush=True)
        cache_volume.commit()  # keep a newly downloaded model
        return out.read_text(encoding="utf-8")


@app.local_entrypoint()
def main(url: str, language: str = "", model: str = DEFAULT_MODEL, output: str = "", upload: str = ""):
    """Transcribe the audio at an http(s) URL; writes <name>.jsonl here.

    --upload s3://bucket/key also puts the JSONL in the S3 store named by
    TRANSCRIBE_S3_SECRET. Ending it with / appends <name>.jsonl.
    """
    name = Path(urllib.parse.urlsplit(url).path).stem or "transcript"
    upload_to = f"{upload}{name}.jsonl" if upload.endswith("/") else upload
    if upload_to:
        _parse_s3_uri(upload_to)
        if not S3_SECRET:
            raise SystemExit("--upload needs TRANSCRIBE_S3_SECRET=<the S3 store's Modal Secret> (see README)")

    jsonl = transcribe.remote(url, language=language, model=model, upload_to=upload_to)

    dest = Path(output) if output else Path(f"{name}.jsonl")
    dest.write_text(jsonl, encoding="utf-8")
    for line in jsonl.splitlines():
        entry = json.loads(line)
        if entry.get("type") == "transcript":
            print(f"[{entry['start']:8.2f} -> {entry['end']:8.2f}] {entry['text']}")
    print(f"\nJSONL saved to {dest.resolve()}")
