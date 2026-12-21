# flextunnel-modal-example

A sample use of [flextunnel](https://flexaccess.dev/flextunnel): a GPU function on
[Modal](https://modal.com/) transcribes audio that only your home or office network serves, and can
write the transcript back to a store on that network. Nothing at the site is exposed to the internet.

A serverless container cannot run a VPN: it has no TUN device and no privileges. flextunnel needs
neither. Its client is one ordinary process inside the function's container, and it dials out to a
flextunnel server at your site.

```
Modal container (GPU)                                  your home or office
┌─────────────────────────────────────┐               ┌──────────────────────────────────┐
│ ffmpeg ──http_proxy──► flextunnel   │     QUIC      │ flextunnel ──► media.home.example│
│ S3 upload ───────────► client       │ ────────────► │ server    ──► s3.home.example    │
│ faster-whisper (GPU)   127.0.0.1    │  outbound on  │ no root, no inbound port         │
└─────────────────────────────────────┘  both ends    └──────────────────────────────────┘
```

- `ffmpeg` in the container reads `https://media.home.example/...` through the client's HTTP proxy.
  The name resolves at the site, not in the cloud.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes it, with voice activity
  detection to skip the silence.
- The transcript (JSONL) is returned to the caller and, optionally, uploaded to an S3-compatible
  store at the site through the same tunnel.
- Only the hostnames you route go through the tunnel. Model downloads and everything else connect
  directly from the container.

The sample is one file, [`transcribe_app.py`](transcribe_app.py), plus
[`keygen_app.py`](keygen_app.py), which makes the client's key. The general method, for any
container platform, is in the guide
[Reach private services from a container](https://flexaccess.dev/flextunnel/from-containers).

## Requirements

Read these before the first run. The second one decides what a run costs.

1. **A flextunnel server at the site, running while jobs run.** Any machine that can reach the audio
   host: Linux with the CLI, or macOS or Windows with the desktop app. It needs no root, no public
   address and no forwarded port. If it is off or asleep, a run fails within a minute instead of
   transcribing. That minute is on a GPU container, so run `check` first.

2. **Enough upload speed at the site.** The audio travels from your site to the cloud, so the speed
   that counts is your connection's _upload_ speed, which on cable and DSL lines is often a small
   fraction of the download speed. Modal bills a GPU function by the second for as long as it runs,
   whether the GPU is computing or the function is waiting for bytes, so a slow fetch is paid for at
   the GPU's rate. The fetch takes at least:

   ```
   fetch time = audio duration × audio bitrate ÷ upload speed
   ```

   | Audio                               | Size   | at 5 Mbit/s up | at 20 Mbit/s up | at 100 Mbit/s up |
   | ----------------------------------- | ------ | -------------- | --------------- | ---------------- |
   | 1 h at 64 kbit/s (Opus, AAC)        | 29 MB  | 46 s           | 12 s            | 2 s              |
   | 1 h at 128 kbit/s (MP3)             | 58 MB  | 1 min 32 s     | 23 s            | 5 s              |
   | 8 h at 128 kbit/s                   | 461 MB | 12 min 17 s    | 3 min 4 s       | 37 s             |
   | 1 h of CD-quality WAV (1411 kbit/s) | 635 MB | 16 min 56 s    | 4 min 14 s      | 51 s             |

   These are the arithmetic floor, with the whole upload speed to yourself. Compressed audio on a
   line with a few Mbit/s of upload is fine. Uncompressed audio, or anything large on a slow line,
   keeps a GPU idle for minutes. Measure before you pay: `check` (below) fetches the same URL on a
   container with no GPU and prints how long it took.

3. **A direct connection, not a relayed one.** The client and the server connect directly over
   UDP where the networks between them allow it, and through a relay where they don't. The public
   relays limit the rate of what they carry, so a relayed fetch is slow whatever your upload speed
   is. Every run prints the path it used. If yours says `Relay`, see
   [Relays](https://flexaccess.dev/relays).

4. **The same flextunnel protocol version on both ends.** The client's version is pinned in
   `transcribe_app.py` (`FLEXTUNNEL_VERSION`). Install that release on the server, and move the pin
   when you upgrade the server.

5. **The services speak HTTP or HTTPS.** The audio is fetched and the transcript is uploaded through
   an HTTP proxy. flextunnel carries TCP only.

6. **A Modal account**, with [uv](https://docs.astral.sh/uv/) on your machine. The default GPU is an
   L4. `TRANSCRIBE_GPU=cpu` runs without a GPU, which is slow but enough to try the sample.

## Setup

```bash
uv sync
uv run modal setup        # one-time browser sign-in
```

### 1. The client's key

The container authenticates to your server with a key of its own. This makes it inside Modal, keeps
it in the `flextunnel-client` Volume, and prints its public key ID:

```bash
uv run modal run keygen_app.py::flextunnel_keygen
```

Keep the `mldsa87-id:...` line it prints for the next step. The private key never leaves Modal.

Key generation is an app of its own because Modal resolves every Secret an app names before it runs
any of its functions, and the Secret `transcribe_app.py` needs is only created in step 3.

### 2. The server, at your site

On a Linux machine that can reach the audio host, install
[flextunnel](https://flexaccess.dev/flextunnel) and [flexaccess-keys](https://flexaccess.dev/keys).
This sample keeps its server config in a folder of its own, apart from any other flextunnel server
on the machine:

```bash
mkdir -p -m 700 ~/.config/flextunnel-modal
flextunnel generate-iroh-key -o ~/.config/flextunnel-modal/server.key
flexaccess-keys generate-server-key -o ~/.config/flextunnel-modal/server-auth.key
```

Put the client's `mldsa87-id:...` line in `~/.config/flextunnel-modal/authorized_clients`, and write
`~/.config/flextunnel-modal/server.toml`:

```toml
secret_file             = "~/.config/flextunnel-modal/server.key"
auth_key_file           = "~/.config/flextunnel-modal/server-auth.key"
authorized_clients_file = "~/.config/flextunnel-modal/authorized_clients"
# The only names this client may reach: the audio host and, for --upload, the S3 store.
routed_domains          = ["media.home.example", "s3.home.example"]
# Don't give the cloud function this machine's own localhost.
allow_implicit_loopback = false
```

Start it, and leave it running while jobs run:

```bash
flextunnel server start -c ~/.config/flextunnel-modal/server.toml
```

[Set up a server on Linux](https://flexaccess.dev/flextunnel/server) covers keeping it running with
systemd or a container. On macOS and Windows the server is
[the desktop app](https://flexaccess.dev/flextunnel/desktop#server): add the client's public key ID
and the routed domains there, and take the endpoint ID and key fingerprint from its server pane.

### 3. Tell Modal which server

The server's endpoint ID and key fingerprint, and the names to send through it, go into a Modal
Secret. On the server machine (this needs `jq`):

```bash
flextunnel show-iroh-id -c ~/.config/flextunnel-modal/server.toml --json | jq -r .endpoint_id
```

```bash
flexaccess-keys show-server-key --private-key-file ~/.config/flextunnel-modal/server-auth.key
```

On your machine, with those two values:

```bash
uv run modal secret create flextunnel-server \
  FLEXTUNNEL_SERVER_NODE_ID=<endpoint ID> \
  FLEXTUNNEL_SERVER_FINGERPRINT=<SHA384:...> \
  FLEXTUNNEL_ROUTED_DOMAINS=media.home.example,s3.home.example
```

`FLEXTUNNEL_ROUTED_DOMAINS` is comma-separated, and each name must also be in the server's
`routed_domains`. Add `--force` to replace the secret. Neither value is secret on its own: the
client's key is what the server admits.

## Check before you pay for a GPU

```bash
uv run modal run transcribe_app.py::check --url https://media.home.example/shows/episode.mp3
```

This runs on a small container with no GPU. It connects to the server, prints the path, fetches the
audio the way a real run does, and prints how long that took, for example:

```
flextunnel: server reachable, client authenticated
flextunnel path (connected): Direct 203.0.113.7:51820 (rtt 24ms)
fetch: 3600 s of audio in 14.2 s (254x real time)
```

A real run spends the same fetch time with a GPU attached. Without `--url` it only checks the
connection.

## Run

```bash
# one audio file, over HTTP or HTTPS
uv run modal run transcribe_app.py --url https://media.home.example/shows/episode.mp3 --language en

# another model, another output file
uv run modal run transcribe_app.py --url https://media.home.example/shows/episode.mp3 \
  --model large-v3 --output episode.jsonl

# another GPU, or none
TRANSCRIBE_GPU=T4 uv run modal run transcribe_app.py --url https://media.home.example/shows/episode.mp3
TRANSCRIBE_GPU=cpu uv run modal run transcribe_app.py --url https://media.home.example/shows/episode.mp3 --model tiny
```

The transcript is printed and saved as `<name>.jsonl`: one `{"type": "transcript", "start", "end",
"text"}` line per segment, then `{"type": "stream_end"}`. Without `--language` the model detects it.
`stream_end` says the run transcribed all the audio it fetched, not that the whole recording was
fetched (see [Keep in mind](#keep-in-mind)).

The first run builds the image and downloads the model into the `flextunnel-transcribe-cache`
Volume. Later runs reuse both.

A run that gets past the server check logs how long each stage took, for example:

```
time: tunnel 0.9 s, fetch 14.2 s, model 3.1 s, transcribe 41.7 s, upload 0.3 s
```

`fetch` is the part your upload speed decides. If it rivals `transcribe`, see
[Requirements](#requirements). The stages are not the whole bill: the container's start and the
function's last steps are billed too.

A URL whose host is not a routed domain is fetched directly from the container, without the tunnel.

## Write the transcript back to the site

`--upload s3://bucket/key` also puts the JSONL in an S3-compatible store, through the tunnel when the
store's hostname is a routed domain. A trailing `/` appends `<name>.jsonl`.

The store's address and keys go into a second Modal Secret, which you name when you run or deploy:

```bash
uv run modal secret create s3-store \
  S3_ENDPOINT_URL=https://s3.home.example S3_REGION=us-east-1 \
  S3_ACCESS_KEY_ID=... S3_SECRET_ACCESS_KEY=...
```

```bash
TRANSCRIBE_S3_SECRET=s3-store uv run modal run transcribe_app.py \
  --url https://media.home.example/shows/episode.mp3 --upload s3://transcripts/shows/
```

The upload is attempted however the run ends. A run that fails or is interrupted (cancelled, Ctrl-C)
uploads the partial transcript it has, and a transcript without a final `stream_end` line is partial.

It is **best effort by design**, not a delivery guarantee: one attempt, no retries, and a failure is
logged without failing the run. A hard kill skips it: out of memory, the function's 60-minute
timeout, a host failure. A run that completes still returns the JSONL to its caller.

## Deploy and call from other code

```bash
TRANSCRIBE_S3_SECRET=s3-store uv run modal deploy transcribe_app.py
```

```python
import modal

transcribe = modal.Function.from_name("flextunnel-transcribe", "transcribe")
jsonl = transcribe.remote(
    "https://media.home.example/shows/episode.mp3",
    language="en",
    upload_to="s3://transcripts/shows/episode.jsonl",
)
```

`TRANSCRIBE_GPU` and `TRANSCRIBE_S3_SECRET` are read on your machine when you run or deploy. Leave
`TRANSCRIBE_S3_SECRET` out if you don't upload.

## How the tunnel part works

Four pieces. They are the same on any container platform:

1. **The binary in the image** (`transcribe_app.py`). One `COPY --from=ghcr.io/flexaccessdev/flextunnel:vX.Y.Z` line. No
   package, no capability, no device.
2. **The key in the platform's storage.** A Modal Volume here, filled by `keygen_app.py`. The function copies it to a private
   file and writes a short client config beside it: the proxy port, the key, and one
   destination with the server's endpoint ID, its key fingerprint and the routed domains.
3. **The client beside the job.** `flextunnel_proxy()` starts `flextunnel client start` as a child
   process, waits for its proxy port, then asks for the server's status page through it. Starting
   the client connects nothing, so that request is what makes it dial and authenticate: a server
   that is down, or that does not list this client, fails the run before the fetch and the model
   load.
4. **The proxy handed to whatever fetches.** `ffmpeg` gets `http_proxy` in its environment, and the
   S3 upload uses the same proxy. The Python process itself has no proxy set, so the model download
   from Hugging Face goes direct.

## Keep in mind

- **The key is the credential.** Whoever can read the `flextunnel-client` Volume in your Modal
  workspace reaches what the server routes. Route only the names the job needs, and keep
  `allow_implicit_loopback = false`. To revoke the client, remove its line from
  `authorized_clients` and restart the server.
- **The sample does not verify that the whole recording arrived.** `ffmpeg` gives up on a
  connection that is silent for 30 seconds, and runs with `-xerror`, so the read and decoding errors
  it detects fail the run, a file with a damaged frame included. Some interrupted transfers still
  look like a normal end to it: a chunked HTTP response that stops early, or an HLS playlist with a
  segment it cannot fetch, which it skips. The audio that arrived is then transcribed, and the
  transcript ends with `stream_end` like any other. If that matters, compare the `fetch:` line's
  seconds of audio with the length you expect, and prefer a single file to a playlist.
- **If your upload speed is the limit**, shrink what crosses it: serve compressed audio rather than
  WAV. The next step up is to fetch in a function with no GPU, into a Modal Volume, and start the
  GPU function only once the audio is in the cloud. This sample keeps to one function.
- **It is a sample.** It shows where the client goes and how a job finds it. Retries, queues and
  scheduling are yours to add.

## License

[MIT](LICENSE)
