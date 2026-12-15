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
"""Keep secrets out of test reports: the terminal output and the JUnit XML.

The XML is uploaded as a CI artifact, and GitHub does not mask artifact files.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

# One implementation, shared with the upload-redacted-logs action.
_REDACT_PY = Path(__file__).resolve().parents[1] / ".github/actions/upload-redacted-logs/redact.py"
_spec = importlib.util.spec_from_file_location("redact", _REDACT_PY)
assert _spec and _spec.loader
_redact = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_redact)

_SECRETS = [s.strip().encode() for s in os.environ.get("REDACT_SECRETS", "").splitlines()]
_SECRETS = [s for s in _SECRETS if s]


def _clean(text: str) -> str:
    return _redact.redact(text.encode(), _SECRETS).decode()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, Any, None]:
    outcome = yield
    report = outcome.get_result()
    # Replaced only when something was removed: a plain string loses the crash
    # line that pytest shows in the short summary.
    if report.failed and _clean(report.longreprtext) != report.longreprtext:
        report.longrepr = _clean(report.longreprtext)
    report.sections = [(name, _clean(content)) for name, content in report.sections]
