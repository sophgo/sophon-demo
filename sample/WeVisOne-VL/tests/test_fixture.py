#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Check the fixture assembly and command ordering without board hardware."""

import importlib.util
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "tests" / "make_bmrt_fixture.py"
    spec = importlib.util.spec_from_file_location("make_bmrt_fixture", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fixture_copies_inputs_and_runs_expected_commands(tmp_path, monkeypatch):
    mod = _load()
    bmodel = tmp_path / "mask.bmodel"
    input_ref = tmp_path / "input_ref_data.dat"
    output_ref = tmp_path / "output_ref_data.dat"
    bmodel.write_bytes(b"bmodel")
    input_ref.write_bytes(b"input")
    output_ref.write_bytes(b"output")
    fixture = tmp_path / "fixture"
    calls = []

    def fake_run(cmd, check):
        calls.append(cmd)
        assert check is True
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "make_bmrt_fixture.py", str(bmodel), str(input_ref), str(output_ref),
        str(fixture), "--bmrt-test", "/opt/sophon/libsophon-current/bin/bmrt_test",
    ])
    mod.main()
    assert (fixture / "compilation.bmodel").read_bytes() == b"bmodel"
    assert (fixture / "input_ref_data.dat").read_bytes() == b"input"
    assert (fixture / "output_ref_data.dat").read_bytes() == b"output"
    assert calls[0] == [
        "/opt/sophon/libsophon-current/bin/bmrt_test", "--context_dir", str(fixture),
        "--compare", "1", "--accuracy_f", "100", "--export_output",
    ]
    assert calls[1][1].endswith("check_bmrt.py")
    assert calls[1][2:] == [str(fixture)]
