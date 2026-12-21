"""Make the flextunnel client's key inside Modal, once, and print its public key ID.

    uv run modal run keygen_app.py::flextunnel_keygen

The key is written to the `flextunnel-client` Volume, where transcribe_app.py
reads it, and never leaves Modal. Add the printed `mldsa87-id:...` line to the
server's authorized_clients file.

This is an app of its own because Modal resolves the Secrets of every function
in an app before it runs any of them. transcribe_app.py needs the
`flextunnel-server` Secret, which you can only create after the server is set
up, and the server needs this key's ID first.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

# flexaccess-keys has no image, so its release binary is downloaded and
# checked against this digest.
FLEXACCESS_KEYS_VERSION = "0.3.1"
FLEXACCESS_KEYS_SHA256 = "69fd6dba2836c5f7e9f4729f59c5b2fc845179042bf6f4619c88cb8577603353"
FLEXACCESS_KEYS_URL = (
    "https://github.com/flexaccessdev/flexaccess-keys/releases/download/"
    f"v{FLEXACCESS_KEYS_VERSION}/flexaccess-keys-linux-amd64.gz"
)

# The same Volume and path as in transcribe_app.py.
FLEXTUNNEL_DIR = "/flextunnel"
FLEXTUNNEL_KEY = f"{FLEXTUNNEL_DIR}/client.key"
key_volume = modal.Volume.from_name("flextunnel-client", create_if_missing=True)

# Debian 13, because the flexaccess-keys binary needs glibc 2.38 or newer.
image = (
    modal.Image.from_registry("debian:trixie-slim", add_python="3.12")
    .apt_install("curl", "ca-certificates")
    .run_commands(
        f"curl -fsSL -o /tmp/keys.gz {FLEXACCESS_KEYS_URL}"
        f" && echo '{FLEXACCESS_KEYS_SHA256}  /tmp/keys.gz' | sha256sum -c -"
        " && gunzip -c /tmp/keys.gz > /usr/local/bin/flexaccess-keys"
        " && chmod 755 /usr/local/bin/flexaccess-keys && rm /tmp/keys.gz"
    )
)

app = modal.App("flextunnel-transcribe-keygen", image=image)


@app.function(volumes={FLEXTUNNEL_DIR: key_volume})
def flextunnel_keygen() -> str:
    """Make the client's key once, in the volume, and print its public key ID."""
    if Path(FLEXTUNNEL_KEY).exists():
        print("Client key already exists; reusing it.")
    else:
        subprocess.run(["flexaccess-keys", "generate-client-key", "-o", FLEXTUNNEL_KEY], check=True)
        key_volume.commit()
    shown = subprocess.run(
        ["flexaccess-keys", "show-client-key", "--private-key-file", FLEXTUNNEL_KEY],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(shown)
    return shown
