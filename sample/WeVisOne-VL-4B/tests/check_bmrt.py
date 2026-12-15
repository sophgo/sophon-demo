#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Compare the Python/C++ binding against bmrt_test on a decoder fixture."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    from wevis_bmrt import Model
    model = Model(str(args.fixture / "compilation.bmodel"), 0)
    specs = model.inputs("wevis_mask")
    with (args.fixture / "input_ref_data.dat").open("rb") as f:
        inputs = [np.fromfile(f, np.dtype(dtype), int(np.prod(shape))).reshape(shape)
                  for shape, dtype in specs]
        assert not f.read(1)
    got, = model.run("wevis_mask", inputs)
    ref = np.fromfile(args.fixture / "output.dat", dtype=np.float32)
    np.testing.assert_array_equal(got.ravel(), ref)


if __name__ == "__main__":
    main()
