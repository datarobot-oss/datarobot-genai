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
"""Channel version numbering shared by the DataRobot LangGraph checkpoint savers."""

from __future__ import annotations

import random


def next_channel_version(current: str | int | float | None) -> str:
    """Return the version after ``current`` as ``<32-digit counter>.<16-digit random suffix>``.

    The counter increases by one, so versions compare in order as strings; the suffix keeps
    versions written concurrently from colliding.
    """
    if current is None:
        current_v = 0
    elif isinstance(current, (int, float)):
        current_v = int(current)
    else:
        current_v = int(str(current).split(".")[0])
    # Fixed-width decimal suffix; a float format would add a second dot and break the padding.
    suffix = random.randrange(10**16)
    return f"{current_v + 1:032}.{suffix:016d}"
