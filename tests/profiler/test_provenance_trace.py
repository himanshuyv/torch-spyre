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

"""Device-free tests for annotating profiler traces with kernel provenance."""

import gzip
import json
import os

import pytest

import torch  # noqa: F401
from torch._inductor import config as inductor_config

from torch_spyre._inductor import provenance_registry
from torch_spyre._inductor.kernel_provenance import build_kernel_provenance_descriptor
from torch_spyre._inductor.op_spec import DebugHandle, OpSpec, SourceLoc
from torch_spyre.profiler import provenance_trace, spyre_trace_handler

KEY = "rsz4zx5tjjl26fne"
OTHER_KEY = "abcdefghijklmnop"


def _record(key=KEY, kernel="sdsc_fused__softmax_0"):
    return {
        "v": 1,
        "provenance_key": key,
        "kernel": kernel,
        "compile_id": "0/0",
        "aten_ops": ["aten._softmax.default"],
        "debug_handles": [
            {"id": "1", "source": None, "aten_op": None, "fused_from": []},
            {
                "id": "2",
                "source": {"file": "/w/model.py", "start_line": 17},
                "aten_op": "aten._softmax.default",
                "fused_from": [
                    {"id": "3", "source": {"file": "/w/layers.py", "start_line": 4}},
                    {"id": "4", "source": {"file": "/w/model.py", "start_line": 17}},
                ],
            },
        ],
    }


def _trace():
    return {
        "traceEvents": [
            {
                "name": f"spyre_kernel_v1_fused_softmax_{KEY}#2",
                "cat": "kernel",
                "dur": 64.4,
                "args": {"provenance_key": KEY, "debug_handles": ["1", "2"]},
            },
            {"name": "launch_jobplan:sdsc_fused__softmax_0", "cat": "user_annotation"},
            {"name": "prepare_kernel:sdsc_fused__softmax_0", "args": {}},
            {"name": "aten::copy_", "args": {"stack": ["x.py:1"]}},
        ]
    }


@pytest.fixture(autouse=True)
def _clean_registry():
    provenance_registry._reset()
    yield
    provenance_registry._reset()


class TestAddProvenance:
    def test_device_event_gets_kernel_ops_and_sources(self):
        trace = provenance_trace.add_provenance_to_trace(_trace(), {KEY: _record()})
        args = trace["traceEvents"][0]["args"]
        assert args["spyre_kernel"] == "sdsc_fused__softmax_0"
        assert args["spyre_aten_ops"] == ["aten._softmax.default"]
        # Fused sources included, each once, in first-seen order.
        assert args["spyre_sources"] == ["/w/model.py:17", "/w/layers.py:4"]
        assert args["stack"] == args["spyre_sources"]
        assert args["spyre_compile_id"] == "0/0"

    def test_an_existing_stack_is_kept(self):
        trace = _trace()
        trace["traceEvents"][0]["args"]["stack"] = ["recorded by the profiler"]
        provenance_trace.add_provenance_to_trace(trace, {KEY: _record()})
        assert trace["traceEvents"][0]["args"]["stack"] == ["recorded by the profiler"]

    def test_host_spans_get_the_key_when_the_name_is_unambiguous(self):
        trace = provenance_trace.add_provenance_to_trace(_trace(), {KEY: _record()})
        for event in trace["traceEvents"][1:3]:
            assert event["args"]["provenance_key"] == KEY
            assert event["args"]["spyre_sources"] == [
                "/w/model.py:17",
                "/w/layers.py:4",
            ]

    def test_a_reused_kernel_name_is_not_guessed(self):
        records = {KEY: _record(), OTHER_KEY: _record(key=OTHER_KEY)}
        trace = provenance_trace.add_provenance_to_trace(_trace(), records)
        launch = trace["traceEvents"][1]["args"]
        assert launch["spyre_provenance_keys"] == sorted([KEY, OTHER_KEY])
        assert "provenance_key" not in launch and "spyre_kernel" not in launch
        # The device event still resolves: it carries its own key.
        assert (
            trace["traceEvents"][0]["args"]["spyre_kernel"] == "sdsc_fused__softmax_0"
        )

    def test_an_unknown_key_is_flagged(self):
        trace = provenance_trace.add_provenance_to_trace(_trace(), {})
        assert trace["traceEvents"][0]["args"]["spyre_provenance_missing"] is True
        assert "spyre_kernel" not in trace["traceEvents"][0]["args"]

    def test_other_events_are_untouched(self):
        before = _trace()["traceEvents"][3]
        trace = provenance_trace.add_provenance_to_trace(_trace(), {KEY: _record()})
        assert trace["traceEvents"][3] == before

    def test_summary(self):
        trace = provenance_trace.add_provenance_to_trace(_trace(), {KEY: _record()})
        assert trace["spyre_provenance"] == {
            "records": 1,
            "device_events": 1,
            "device_events_annotated": 1,
            "device_events_missing": 0,
            "host_spans_annotated": 2,
            "host_spans_ambiguous": 0,
            "host_spans_missing": 0,
        }

    def test_defaults_to_the_in_process_registry(self):
        handle = DebugHandle(
            id=7, source=SourceLoc("/w/m.py", 3), aten_op="aten.mm.default", ir_chain=()
        )
        spec = OpSpec(
            op="identity",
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
        descriptor = build_kernel_provenance_descriptor([spec])
        provenance_registry.record_kernel_provenance("sdsc_mm_0", [spec], descriptor)
        trace = {
            "traceEvents": [
                {"name": "k", "args": {"provenance_key": descriptor.key}},
            ]
        }
        provenance_trace.add_provenance_to_trace(trace)
        assert trace["traceEvents"][0]["args"]["spyre_sources"] == ["/w/m.py:3"]


class TestSidecars:
    def test_load_skips_a_partial_line_and_later_lines_win(self, tmp_path):
        first = _record()
        newer = dict(_record(), kernel="sdsc_renamed_0")
        path = tmp_path / "spyre_provenance.1.jsonl"
        path.write_text(
            json.dumps(first) + "\n\n" + json.dumps(newer) + "\n" + '{"provenance'
        )
        records = provenance_trace.load_sidecars([str(path)])
        assert records == {KEY: newer}

    def test_sidecar_paths_finds_every_process(self, tmp_path):
        for name in ("spyre_provenance.2.jsonl", "spyre_provenance.1.jsonl", "x.json"):
            (tmp_path / name).write_text("")
        paths = provenance_trace.sidecar_paths(str(tmp_path))
        assert [os.path.basename(p) for p in paths] == [
            "spyre_provenance.1.jsonl",
            "spyre_provenance.2.jsonl",
        ]


class TestAnnotateFile:
    @pytest.mark.parametrize("suffix", [".json", ".json.gz"])
    def test_round_trip(self, tmp_path, suffix):
        path = str(tmp_path / f"trace{suffix}")
        opener = gzip.open if suffix.endswith(".gz") else open
        with opener(path, "wt") as f:
            json.dump(_trace(), f)
        summary = provenance_trace.annotate_trace_file(path, {KEY: _record()})
        assert summary["device_events_annotated"] == 1
        with opener(path, "rt") as f:
            written = json.load(f)
        assert written["traceEvents"][0]["args"]["spyre_kernel"] == (
            "sdsc_fused__softmax_0"
        )
        assert not os.path.exists(path + ".tmp")

    def test_out_path_leaves_the_input_alone(self, tmp_path):
        src, dst = tmp_path / "in.json", tmp_path / "out.json"
        src.write_text(json.dumps(_trace()))
        provenance_trace.annotate_trace_file(str(src), {KEY: _record()}, str(dst))
        assert json.loads(src.read_text()) == _trace()
        assert "spyre_provenance" in json.loads(dst.read_text())

    def test_too_many_events_is_skipped(self, tmp_path):
        path = tmp_path / "trace.json"
        path.write_text(json.dumps(_trace()))
        with inductor_config.patch("trace.provenance_tracking_max_events", 2):
            assert provenance_trace.annotate_trace_file(str(path), {}) is None
        assert json.loads(path.read_text()) == _trace()


class _FakeProfiler:
    def __init__(self, trace):
        self._trace = trace

    def export_chrome_trace(self, path):
        with open(path, "w") as f:
            json.dump(self._trace, f)


class TestTraceHandler:
    @pytest.mark.parametrize("use_gzip", [False, True])
    def test_writes_an_annotated_trace(self, tmp_path, use_gzip):
        sidecars = tmp_path / "prov"
        sidecars.mkdir()
        (sidecars / "spyre_provenance.9.jsonl").write_text(json.dumps(_record()) + "\n")
        out = tmp_path / "traces"
        handler = spyre_trace_handler(
            str(out), worker_name="w", use_gzip=use_gzip, sidecar_dir=str(sidecars)
        )
        handler(_FakeProfiler(_trace()))
        (path,) = out.iterdir()
        assert path.name.startswith("w.")
        assert path.name.endswith(".pt.trace.json.gz" if use_gzip else ".pt.trace.json")
        opener = gzip.open if use_gzip else open
        with opener(path, "rt") as f:
            written = json.load(f)
        assert written["spyre_provenance"]["device_events_annotated"] == 1

    def test_annotation_failure_still_writes_the_trace(self, tmp_path, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("bad record")

        monkeypatch.setattr(provenance_trace, "annotate_trace_file", boom)
        out = tmp_path / "traces"
        spyre_trace_handler(str(out), worker_name="w")(_FakeProfiler(_trace()))
        (path,) = out.iterdir()
        assert json.loads(path.read_text()) == _trace()

    def test_cli(self, tmp_path, capsys):
        sidecars = tmp_path / "prov"
        sidecars.mkdir()
        (sidecars / "spyre_provenance.9.jsonl").write_text(json.dumps(_record()) + "\n")
        path = tmp_path / "trace.json"
        path.write_text(json.dumps(_trace()))
        status = provenance_trace.main([str(path), "--sidecar-dir", str(sidecars)])
        assert status == 0
        assert json.loads(capsys.readouterr().out)["device_events_annotated"] == 1
