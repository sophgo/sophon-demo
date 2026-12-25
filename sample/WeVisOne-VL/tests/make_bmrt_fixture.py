#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Build a decoder fixture for check_bmrt.py and run the binding comparison."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    """Assemble compilation.bmodel/input_ref_data/output_ref_data, run bmrt_test and check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bmodel", type=Path, help="decoder bmodel (e.g. mask.bmodel)")
    parser.add_argument("input_ref", type=Path, help="probe_decoder reference input_ref_data.dat")
    parser.add_argument("output_ref", type=Path, help="probe_decoder reference output_ref_data.dat")
    parser.add_argument("fixture", type=Path, help="fixture directory to create")
    parser.add_argument("--bmrt-test", default=None,
                        help="bmrt_test path (default: PATH or libsophon-current)")
    args = parser.parse_args()
    args.fixture.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.bmodel, args.fixture / "compilation.bmodel")
    shutil.copyfile(args.input_ref, args.fixture / "input_ref_data.dat")
    shutil.copyfile(args.output_ref, args.fixture / "output_ref_data.dat")
    bmrt_test = (args.bmrt_test or shutil.which("bmrt_test")
                 or "/opt/sophon/libsophon-current/bin/bmrt_test")
    subprocess.run([bmrt_test, "--context_dir", str(args.fixture),
                    "--compare", "1", "--accuracy_f", "100", "--export_output"], check=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name("check_bmrt.py")),
                    str(args.fixture)], check=True)


if __name__ == "__main__":
    main()
