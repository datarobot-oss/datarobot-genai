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
"""Run: python3 .github/actions/upload-redacted-logs/test_redact.py"""

import base64
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from redact import MASK, redact

SECRET = b"s3cret-value/with+chars="
API_KEY = base64.b64encode(b"0123456789abcdef01234567:" + b"x" * 32)
URLSAFE_KEY = base64.urlsafe_b64encode(b"6b1172bf6be15739ffffffff:" + b"\xfb\xff" * 16)
JWT = b"eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.c2lnbmF0dXJl"
NOT_A_KEY = base64.b64encode(b"just some long harmless text, not a key at all")

log = b"token of " + SECRET + b" is wrong\nAuthorization: Bearer " + API_KEY
log += b"\nurlsafe " + URLSAFE_KEY + b"\njwt " + JWT + b"\nkeep " + NOT_A_KEY + b"\n"
clean = redact(log, [SECRET])
for leaked in (SECRET, API_KEY, URLSAFE_KEY, JWT):
    assert leaked not in clean, leaked
assert NOT_A_KEY in clean
assert clean.count(MASK) == 4
assert redact(b"ab abc", [b"ab", b"abc"]) == MASK + b" " + MASK
UPPER_KEY = base64.b64encode(b"ABCDEF0123456789ABCDEF01:" + b"y" * 32)
assert redact(UPPER_KEY, []) == MASK
assert redact(b"eyJhbGciOiJIUzI1NiJ9.e30.c2lnbmF0dXJl", []) == MASK

script = Path(__file__).with_name("redact.py")
with tempfile.TemporaryDirectory() as tmp:
    nested = Path(tmp, ".rendered", "agent_base", "infra")
    nested.mkdir(parents=True)
    (nested / "up.log").write_bytes(log)
    Path(tmp, "e2e base.log").write_bytes(log)
    Path(tmp, "skipped.txt").write_bytes(log)
    Path(tmp, "results", "sub").mkdir(parents=True)
    Path(tmp, "results", "sub", "results.xml").write_bytes(log)
    env = {
        **os.environ,
        "REDACT_PATHS": "e2e base.log\n./.rendered/agent_base/**/*.log\nmissing.log\nresults/\n",
    }

    def run(secrets: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [sys.executable, str(script), "out"],
            cwd=tmp,
            env={**env, "REDACT_SECRETS": secrets},
            capture_output=True,
        )

    assert run("\n \n").returncode != 0
    assert not Path(tmp, "out").exists()

    Path(tmp, "out").mkdir()
    Path(tmp, "out", "stale.log").write_bytes(log)
    assert run(f"{SECRET.decode()}\n").returncode != 0
    Path(tmp, "out", "stale.log").unlink()
    Path(tmp, "out").rmdir()

    outside = {**env, "REDACT_PATHS": "../escape.log\n"}
    Path(tmp, "..", "escape.log").resolve().write_bytes(log)
    escaped = subprocess.run(
        [sys.executable, str(script), "out"],
        cwd=tmp,
        env={**outside, "REDACT_SECRETS": SECRET.decode()},
        capture_output=True,
    )
    Path(tmp, "..", "escape.log").resolve().unlink()
    assert escaped.returncode != 0
    assert not Path(tmp, "out").exists()

    assert run(f"{SECRET.decode()}\n\n").returncode == 0
    copied = sorted(
        str(p.relative_to(Path(tmp, "out"))) for p in Path(tmp, "out").rglob("*") if p.is_file()
    )
    assert copied == [
        ".rendered/agent_base/infra/up.log",
        "e2e base.log",
        "results/sub/results.xml",
    ], copied
    for name in copied:
        assert Path(tmp, "out", name).read_bytes() == clean

filtered = subprocess.run(
    [sys.executable, str(script)],
    input=log,
    env={**os.environ, "REDACT_SECRETS": SECRET.decode()},
    capture_output=True,
)
assert filtered.returncode == 0 and filtered.stdout == clean
unfiltered = subprocess.run(
    [sys.executable, str(script)],
    input=log,
    env={**os.environ, "REDACT_SECRETS": ""},
    capture_output=True,
)
assert unfiltered.returncode != 0 and unfiltered.stdout == b""

print("ok")
