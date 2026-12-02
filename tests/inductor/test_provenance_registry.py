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

"""Device-free tests for the kernel provenance registry and its sidecar."""

import glob
import json
import os
from unittest.mock import patch

import pytest

import torch  # noqa: F401
from sympy import Integer

from torch_spyre._inductor import config, provenance_registry
from torch_spyre._inductor.kernel_provenance import (
    build_kernel_provenance_descriptor,
    kernel_debug_handles,
)
from torch_spyre._inductor.op_spec import DebugHandle, LoopSpec, OpSpec, SourceLoc
from torch_spyre.execution.async_compile import SpyreAsyncCompile
from utils_inductor import mock_backend_compiler


def _handle(handle_id, line=10, fused_from=()):
    return DebugHandle(
        id=handle_id,
        source=SourceLoc("/workspace/model.py", line),
        aten_op="aten.mm.default",
        ir_chain=(f"op{handle_id}",),
        fused_from=fused_from,
    )


def _op(handle, op="identity"):
    return OpSpec(
        op=op,
        is_reduction=False,
        iteration_space={},
        args=[],
        op_info={},
        tiled_symbols=[],
        tiled_symbol_trip_counts={},
        symbolic_dim_bounds={},
        node_output_ranges=None,
        completed_producer_cores=(),
        debug_handle=handle,
    )


@pytest.fixture(autouse=True)
def _clean_registry():
    provenance_registry._reset()
    yield
    provenance_registry._reset()


def _record(name, specs):
    descriptor = build_kernel_provenance_descriptor(specs)
    return provenance_registry.record_kernel_provenance(name, specs, descriptor)


class TestKernelDebugHandles:
    def test_matches_the_descriptor_ids_in_order(self):
        specs = [
            _op(_handle(9)),
            LoopSpec(count=Integer(2), body=[_op(_handle(12)), _op(_handle(9))]),
        ]
        handles = kernel_debug_handles(specs)
        descriptor = build_kernel_provenance_descriptor(specs)
        assert tuple(str(h.id) for h in handles) == descriptor.debug_handle_ids
        assert [h.id for h in handles] == [9, 12]


class TestRegistry:
    def test_record_resolves_by_key(self):
        record = _record("sdsc_fused_mm_0", [_op(_handle(9))])
        assert provenance_registry.lookup_key(record.key) is record
        assert record.kernel_name == "sdsc_fused_mm_0"
        assert record.aten_ops == ("aten.mm.default",)
        assert record.debug_handles[0].source.file == "/workspace/model.py"

    def test_record_dict_is_the_sidecar_shape(self):
        inner = _handle(3, line=4)
        record = _record("k", [_op(_handle(9, fused_from=(inner,)))])
        data = provenance_registry.records()[record.key]
        assert data["v"] == provenance_registry.SIDECAR_VERSION
        assert data["provenance_key"] == record.key
        assert data["kernel"] == "k"
        assert data["debug_handles"][0]["id"] == "9"  # string, as on the trace
        assert data["debug_handles"][0]["fused_from"][0]["source"]["start_line"] == 4
        json.dumps(data)  # serializable as is

    def test_a_reused_kernel_name_keeps_every_key(self):
        # Kernel names come from a per-graph counter, so they repeat.
        first = _record("sdsc_fused_mm_0", [_op(_handle(1))])
        second = _record("sdsc_fused_mm_0", [_op(_handle(2))])
        assert first.key != second.key
        assert provenance_registry.keys_for_kernel("sdsc_fused_mm_0") == (
            first.key,
            second.key,
        )

    def test_the_same_kernel_twice_is_one_record(self):
        specs = [_op(_handle(1))]
        first = _record("sdsc_fused_mm_0", specs)
        second = _record("sdsc_fused_mm_0", specs)
        assert first.key == second.key
        assert provenance_registry.keys_for_kernel("sdsc_fused_mm_0") == (first.key,)

    def test_no_descriptor_records_nothing(self):
        assert provenance_registry.record_kernel_provenance("k", [], None) is None
        assert provenance_registry.records() == {}

    def test_a_bad_descriptor_does_not_raise(self):
        assert provenance_registry.record_kernel_provenance("k", [], object()) is None
        assert provenance_registry.records() == {}


class TestSidecar:
    def test_off_by_default(self):
        with (
            config.patch(provenance_dir=""),
            patch.object(provenance_registry.os, "makedirs") as makedirs,
            patch("builtins.open") as opened,
        ):
            record = _record("k", [_op(_handle(1))])
        assert record is not None  # still registered in process
        makedirs.assert_not_called()
        opened.assert_not_called()

    def test_one_line_per_kernel_per_process(self, tmp_path):
        out = str(tmp_path / "prov")
        with config.patch(provenance_dir=out):
            specs = [_op(_handle(1))]
            record = _record("k0", specs)
            _record("k0", specs)  # same key: not written again
            other = _record("k1", [_op(_handle(2))])
        (path,) = glob.glob(os.path.join(out, "spyre_provenance.*.jsonl"))
        assert path.endswith(f".{os.getpid()}.jsonl")
        lines = [json.loads(line) for line in open(path)]
        assert [line["provenance_key"] for line in lines] == [record.key, other.key]

    def test_an_unwritable_dir_keeps_the_record(self, tmp_path):
        # The in-process registry does not depend on the file: a trace handler in
        # this process can still annotate the kernel.
        blocker = tmp_path / "file"
        blocker.write_text("")
        with (
            config.patch(provenance_dir=str(blocker / "sub")),
            patch.object(provenance_registry.logger, "warning") as warning,
        ):
            record = _record("k", [_op(_handle(1))])
        assert record is not None
        assert provenance_registry.lookup_key(record.key) is record
        warning.assert_called_once()


class TestAsyncCompileRegisters:
    def test_sdsc_registers_the_kernel_it_compiles(self):
        specs = [_op(_handle(9)), _op(_handle(12))]
        with (
            patch(
                "torch_spyre.execution.async_compile.get_output_dir",
                return_value="/tmp/kernel",
            ),
            patch("torch_spyre.execution.async_compile.generate_bundle"),
            mock_backend_compiler(),
            patch(
                "torch_spyre.execution.async_compile.SpyreSDSCKernelRunner",
                return_value=object(),
            ) as runner_type,
        ):
            SpyreAsyncCompile().sdsc("sdsc_fused_mm_0", specs)
        descriptor = runner_type.call_args.kwargs["kernel_provenance"]
        record = provenance_registry.lookup_key(descriptor.key)
        assert record is not None
        assert record.kernel_name == "sdsc_fused_mm_0"
        assert [h.id for h in record.debug_handles] == [9, 12]
