# Copyright 2026 DataRobot, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Remove secrets from logs.

`redact.py` filters stdin to stdout, line by line.
`redact.py <dir>` copies the files matching REDACT_PATHS into <dir>, redacted.
Only the copies are uploaded, so a file this script did not process cannot
reach the artifact.

Removed: every value in REDACT_SECRETS, any DataRobot API key (they are not
all job secrets: tests create keys too) and any JWT.
"""

import base64
import binascii
import glob
import os
import re
import sys
from pathlib import Path

MASK = b"[REDACTED]"
BASE64_RUN = re.compile(rb"[A-Za-z0-9+/_-]{44,}={0,2}")
# A DataRobot API key is base64 of "<24-hex key id>:<secret>".
KEY_ID_PREFIX = re.compile(rb"[0-9a-fA-F]{24}:")
JWT = re.compile(rb"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{2,}\.[A-Za-z0-9_-]*")


def _mask_api_key(match: re.Match[bytes]) -> bytes:
    run = match.group()
    try:
        head = base64.b64decode(run[:36], altchars=b"-_")
    except binascii.Error:
        return run
    return MASK if KEY_ID_PREFIX.match(head) else run


def redact(data: bytes, secrets: list[bytes]) -> bytes:
    # Longest first, so a secret that contains another is removed whole.
    for secret in sorted(secrets, key=len, reverse=True):
        data = data.replace(secret, MASK)
    data = BASE64_RUN.sub(_mask_api_key, data)
    return JWT.sub(MASK, data)


def read_secrets() -> list[bytes]:
    secrets = [s.strip().encode() for s in os.environ["REDACT_SECRETS"].splitlines()]
    secrets = [s for s in secrets if s]
    if not secrets:
        sys.exit("REDACT_SECRETS is empty: refusing to pass logs through unredacted")
    return secrets


def filter_stream(secrets: list[bytes]) -> None:
    for line in sys.stdin.buffer:
        sys.stdout.buffer.write(redact(line, secrets))
        sys.stdout.buffer.flush()


def copy_redacted(out: Path, secrets: list[bytes]) -> None:
    if out.exists():
        sys.exit(f"{out} already exists: its files would be uploaded unredacted")
    patterns = map(str.strip, os.environ["REDACT_PATHS"].splitlines())
    for pattern in filter(None, patterns):
        for match in glob.glob(pattern, recursive=True):
            root = Path(match)
            for src in [root] if root.is_file() else sorted(root.rglob("*")):
                if not src.is_file():
                    continue
                dst = out / os.path.normpath(src)
                if not dst.resolve().is_relative_to(out.resolve()):
                    sys.exit(f"{src} is outside the workspace: refusing to copy it")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(redact(src.read_bytes(), secrets))
                print(f"redacted {src}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        copy_redacted(Path(sys.argv[1]), read_secrets())
    else:
        filter_stream(read_secrets())
