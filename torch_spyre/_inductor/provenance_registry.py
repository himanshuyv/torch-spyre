# Copyright 2026 The Torch-Spyre Authors.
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

"""What each compiled kernel was built from, by provenance key and kernel name.

A device event in a profiler trace carries only the kernel's provenance key and
the IDs of its debug handles. This module keeps, for every kernel that
``SpyreAsyncCompile.sdsc`` sees, the record that resolves them: the kernel name,
the compile it belongs to, its ATen ops and the full handles with their source
locations. ``torch_spyre.profiler.spyre_trace_handler`` reads it to annotate a
trace, and ``TORCH_SPYRE_PROVENANCE_DIR`` writes it to
``spyre_provenance.<pid>.jsonl`` so a trace can be annotated after the process
has gone.

``sdsc`` runs on a fresh compile and when a cached wrapper is loaded, so a warm
FX-graph cache still fills the registry. Keys are content hashes of the finalized
OpSpecs, so the same kernel compiled twice shares one record.
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
from collections.abc import Sequence
from typing import Any

from . import config
from .kernel_provenance import KernelProvenanceDescriptor, kernel_debug_handles
from .logging_utils import get_inductor_logger
from .op_spec import DebugHandle, LoopSpec, OpSpec

logger = get_inductor_logger("provenance_registry")

SIDECAR_VERSION = 1
SIDECAR_PREFIX = "spyre_provenance"

_lock = threading.Lock()
_by_key: dict[str, "KernelProvenanceRecord"] = {}
_keys_by_kernel: dict[str, list[str]] = {}
_written: set[tuple[int, str]] = set()


@dataclasses.dataclass(frozen=True)
class KernelProvenanceRecord:
    """One compiled kernel: its join key and what it was built from."""

    key: str
    kernel_name: str
    compile_id: str | None
    aten_ops: tuple[str, ...]
    debug_handles: tuple[DebugHandle, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "v": SIDECAR_VERSION,
            "provenance_key": self.key,
            "kernel": self.kernel_name,
            "compile_id": self.compile_id,
            "aten_ops": list(self.aten_ops),
            "debug_handles": [handle.to_dict() for handle in self.debug_handles],
        }


def _current_compile_id() -> str | None:
    try:
        from torch._guards import CompileContext

        compile_id = CompileContext.current_compile_id()
    except Exception:  # noqa: BLE001 - no compile context is a normal answer
        return None
    return None if compile_id is None else str(compile_id)


def record_kernel_provenance(
    kernel_name: str,
    specs: Sequence[OpSpec | LoopSpec],
    descriptor: KernelProvenanceDescriptor | None,
) -> KernelProvenanceRecord | None:
    """Register one kernel and, when configured, append it to the sidecar.

    Returns the record, or None when the kernel has no provenance descriptor.
    Never raises: provenance must not fail a compile.
    """
    if descriptor is None:
        return None
    try:
        record = KernelProvenanceRecord(
            key=descriptor.key,
            kernel_name=kernel_name,
            compile_id=_current_compile_id(),
            aten_ops=descriptor.aten_ops,
            debug_handles=kernel_debug_handles(specs),
        )
        with _lock:
            # A later registration of the same key replaces the earlier one: its
            # handles are equal (they are part of the key), and the newest kernel
            # name is the one a trace from now on will show.
            _by_key[record.key] = record
            keys = _keys_by_kernel.setdefault(kernel_name, [])
            if record.key not in keys:
                keys.append(record.key)
    except Exception:  # noqa: BLE001 - instrumentation must not fail a compile
        logger.warning(
            "kernel provenance record for %s skipped", kernel_name, exc_info=True
        )
        return None
    try:
        _append_to_sidecar(record)
    except Exception:  # noqa: BLE001 - a lost sidecar line must not fail a compile
        logger.warning(
            "spyre_provenance sidecar line for %s not written",
            kernel_name,
            exc_info=True,
        )
    return record


def _append_to_sidecar(record: KernelProvenanceRecord) -> None:
    out_dir = config.provenance_dir
    if not out_dir:
        return
    pid = os.getpid()
    with _lock:
        if (pid, record.key) in _written:
            return
        _written.add((pid, record.key))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{SIDECAR_PREFIX}.{pid}.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps(record.to_dict(), separators=(",", ":")) + "\n")


def lookup_key(key: str) -> KernelProvenanceRecord | None:
    """The record for a provenance key, or None if this process never built it."""
    with _lock:
        return _by_key.get(key)


def keys_for_kernel(kernel_name: str) -> tuple[str, ...]:
    """Every provenance key compiled under this kernel name in this process.

    Kernel names come from a per-graph counter, so two graphs can both have an
    ``sdsc_fused_add_0``: more than one key means the name alone is ambiguous.
    """
    with _lock:
        return tuple(_keys_by_kernel.get(kernel_name, ()))


def records() -> dict[str, dict[str, Any]]:
    """All records in this process, as sidecar dicts keyed by provenance key."""
    with _lock:
        return {key: record.to_dict() for key, record in _by_key.items()}


def _reset() -> None:
    """Drop all state. For tests; the registry is process-wide."""
    with _lock:
        _by_key.clear()
        _keys_by_kernel.clear()
        _written.clear()
