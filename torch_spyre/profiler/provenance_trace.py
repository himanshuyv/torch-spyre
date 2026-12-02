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

"""Annotate an exported profiler trace with what each Spyre kernel ran.

A Spyre device kernel event carries ``args.provenance_key`` and
``args.debug_handles``; nothing in the trace says which source line or ATen op
those stand for. This module adds that, the way Inductor's own
``inductor_trace_handler`` adds stack traces to its kernels:

- a device event with a ``provenance_key`` gets ``spyre_kernel``,
  ``spyre_aten_ops``, ``spyre_sources`` (``file:line``, first seen first) and
  ``spyre_compile_id``, plus ``stack`` when the event has none;
- a host span ``launch_jobplan:<kernel>`` or ``prepare_kernel:<kernel>`` gets the
  same, and the ``provenance_key``, when that kernel name maps to one key. Kernel
  names repeat across graphs, so a name with several keys gets
  ``spyre_provenance_keys`` (all of them) and nothing that would pick one.

Records come from the in-process registry (``provenance_registry``), and
optionally from ``spyre_provenance.<pid>.jsonl`` sidecars that
``TORCH_SPYRE_PROVENANCE_DIR`` writes, for a trace from another process.
The trace's top level gets a ``spyre_provenance`` summary of what was matched.

Use it as an ``on_trace_ready`` handler::

    with torch.profiler.profile(
        activities=[...],
        on_trace_ready=torch_spyre.profiler.spyre_trace_handler("./traces"),
    ):
        model(x)

or offline: ``python -m torch_spyre.profiler.provenance_trace trace.json
--sidecar-dir DIR``.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import logging
import os
import shutil
import socket
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

HOST_SPAN_PREFIXES = ("launch_jobplan:", "prepare_kernel:")
SIDECAR_GLOB = "spyre_provenance.*.jsonl"


def load_sidecars(paths: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Read sidecar files into records keyed by provenance key; later lines win."""
    records: dict[str, dict[str, Any]] = {}
    for path in paths:
        with open(path) as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # A process killed mid-write leaves a partial last line.
                    logger.warning("skipping unreadable line %s:%d", path, line_no)
                    continue
                key = record.get("provenance_key")
                if isinstance(key, str):
                    records[key] = record
    return records


def sidecar_paths(directory: str) -> list[str]:
    """The sidecar files in ``directory``, in a stable order."""
    return sorted(glob.glob(os.path.join(directory, SIDECAR_GLOB)))


def _in_process_records() -> dict[str, dict[str, Any]]:
    # Imported here: this package is imported eagerly with torch_spyre, and the
    # compiler must not be pulled in behind it.
    from torch_spyre._inductor import provenance_registry

    return provenance_registry.records()


def _sources(record: Mapping[str, Any]) -> list[str]:
    """Every source location in a record's handles, including fused ones."""
    seen: dict[str, None] = {}

    def visit(handle: Mapping[str, Any]) -> None:
        source = handle.get("source")
        if isinstance(source, Mapping) and source.get("file"):
            seen.setdefault(f"{source['file']}:{source.get('start_line')}", None)
        for child in handle.get("fused_from") or ():
            visit(child)

    for handle in record.get("debug_handles") or ():
        visit(handle)
    return list(seen)


def _annotate(event: dict[str, Any], record: Mapping[str, Any]) -> None:
    args = event.setdefault("args", {})
    sources = _sources(record)
    args["spyre_kernel"] = record.get("kernel")
    args["spyre_aten_ops"] = list(record.get("aten_ops") or ())
    args["spyre_sources"] = sources
    args["spyre_compile_id"] = record.get("compile_id")
    # Inductor's handler names the field "stack"; fill it for viewers that show
    # it, but never overwrite one the profiler already recorded.
    if sources and "stack" not in args:
        args["stack"] = sources


def add_provenance_to_trace(
    trace: dict[str, Any],
    records: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Annotate ``trace`` (a loaded Chrome trace) in place and return it.

    ``records`` maps provenance key to a sidecar-shaped record; by default the
    in-process registry is used.
    """
    if records is None:
        records = _in_process_records()
    keys_by_kernel: dict[str, list[str]] = {}
    for key, record in records.items():
        kernel = record.get("kernel")
        if isinstance(kernel, str):
            keys_by_kernel.setdefault(kernel, []).append(key)

    summary = {
        "records": len(records),
        "device_events": 0,
        "device_events_annotated": 0,
        "device_events_missing": 0,
        "host_spans_annotated": 0,
        "host_spans_ambiguous": 0,
        "host_spans_missing": 0,
    }
    for event in trace.get("traceEvents") or ():
        if not isinstance(event, dict):
            continue
        args = event.get("args")
        if isinstance(args, dict) and isinstance(args.get("provenance_key"), str):
            event_key = args["provenance_key"]
            summary["device_events"] += 1
            found = records.get(event_key)
            if found is None:
                args["spyre_provenance_missing"] = True
                summary["device_events_missing"] += 1
            else:
                _annotate(event, found)
                summary["device_events_annotated"] += 1
            continue
        name = event.get("name")
        if not isinstance(name, str):
            continue
        for prefix in HOST_SPAN_PREFIXES:
            if not name.startswith(prefix):
                continue
            keys = keys_by_kernel.get(name[len(prefix) :], [])
            if len(keys) == 1:
                _annotate(event, records[keys[0]])
                event["args"]["provenance_key"] = keys[0]
                summary["host_spans_annotated"] += 1
            elif keys:
                event.setdefault("args", {})["spyre_provenance_keys"] = sorted(keys)
                summary["host_spans_ambiguous"] += 1
            else:
                summary["host_spans_missing"] += 1
            break
    trace["spyre_provenance"] = summary
    return trace


def _max_events() -> int:
    """Inductor's limit for timeline provenance post-processing (0 is no limit)."""
    try:
        from torch._inductor import config as inductor_config

        return int(inductor_config.trace.provenance_tracking_max_events)
    except Exception:  # noqa: BLE001 - an older torch has no such setting
        return 0


def annotate_trace_file(
    path: str,
    records: Mapping[str, Mapping[str, Any]] | None = None,
    out_path: str | None = None,
) -> dict[str, Any] | None:
    """Annotate a trace file (``.json`` or ``.json.gz``) and write it back.

    Writes to ``out_path``, or over ``path``. Returns the summary, or None when
    the trace has more events than Inductor's ``provenance_tracking_max_events``
    (``TORCH_COMPILE_DEBUG_MAX_EVENTS``), in which case nothing is written.
    """
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        trace = json.load(f)
    limit = _max_events()
    count = len(trace.get("traceEvents") or ())
    if limit > 0 and count > limit:
        logger.warning(
            "not annotating %s: %d events exceed provenance_tracking_max_events=%d "
            "(TORCH_COMPILE_DEBUG_MAX_EVENTS)",
            path,
            count,
            limit,
        )
        return None
    add_provenance_to_trace(trace, records)
    target = out_path or path
    out_opener = gzip.open if target.endswith(".gz") else open
    # Through a temporary file, so a reader never sees a half-written trace.
    tmp = f"{target}.tmp"
    with out_opener(tmp, "wt") as f:
        json.dump(trace, f)
    os.replace(tmp, target)
    return trace["spyre_provenance"]


def spyre_trace_handler(
    dir_name: str,
    worker_name: str | None = None,
    use_gzip: bool = False,
    sidecar_dir: str | None = None,
) -> Callable[[Any], None]:
    """An ``on_trace_ready`` handler that exports an annotated Chrome trace.

    Writes ``<dir_name>/<worker>.<ns>.pt.trace.json[.gz]``. ``sidecar_dir`` adds
    the records in that directory's sidecars to the in-process ones, for kernels
    this process did not compile.
    """

    def handler_fn(prof: Any) -> None:
        nonlocal worker_name
        os.makedirs(dir_name, exist_ok=True)
        if not worker_name:
            worker_name = f"{socket.gethostname()}_{os.getpid()}"
        file_name = f"{worker_name}.{time.time_ns()}.pt.trace.json"
        path = os.path.join(dir_name, file_name)
        records: dict[str, Any] = {}
        if sidecar_dir:
            records.update(load_sidecars(sidecar_paths(sidecar_dir)))
        records.update(_in_process_records())
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw = os.path.join(tmp_dir, file_name)
            prof.export_chrome_trace(raw)
            try:
                annotate_trace_file(raw, records)
            except Exception:  # noqa: BLE001 - an unannotated trace beats none
                logger.warning("Spyre provenance not added to %s", path, exc_info=True)
            if use_gzip:
                path += ".gz"
                with open(raw, "rb") as fin, gzip.open(path, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
            else:
                shutil.move(raw, path)

    return handler_fn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Add Spyre kernel provenance to an exported profiler trace."
    )
    parser.add_argument("trace", help="trace .json or .json.gz")
    parser.add_argument(
        "--sidecar-dir",
        action="append",
        default=[],
        help="directory of spyre_provenance.<pid>.jsonl files (repeatable)",
    )
    parser.add_argument("-o", "--output", help="write here instead of in place")
    args = parser.parse_args(argv)
    records: dict[str, Any] = {}
    for directory in args.sidecar_dir:
        records.update(load_sidecars(sidecar_paths(directory)))
    if not records:
        parser.error("no records: pass --sidecar-dir with spyre_provenance files")
    summary = annotate_trace_file(args.trace, records, args.output)
    print(json.dumps(summary, indent=1))
    return 0 if summary is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
