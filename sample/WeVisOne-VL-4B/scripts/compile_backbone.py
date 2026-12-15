#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Compile a WeVisOne backbone with pre-merge ViT outputs and pre-norm OBJ states."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import tpu_mlir

HERE = Path(__file__).resolve().parents[1]
SOURCES = {
    "Qwen3VLConverter.py": "942d48891a1324bda8f72f90ebdf5a4fa121a0281410f634f106bed300ee4c44",
    "LlmConverter.py": "461fed21e7f6efee36e3666ca58947a287df25fdb689d7e57523ae166ffd8182",
}


def fp16_weights(source, dest):
    """Cast the published BF16 backbone for the converter's FP16 input contract."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    dest.mkdir()
    for name in ("chat_template.jinja", "generation_config.json", "processor_config.json",
                 "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(source / name, dest / name)
    cfg = json.loads((source / "config.json").read_text())
    for section in (cfg, cfg["text_config"], cfg["vision_config"]):
        section["dtype"] = "float16"
    (dest / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with safe_open(source / "model.safetensors", framework="pt") as original:
        state = {}
        for name in original.keys():
            tensor = original.get_tensor(name)
            state[name] = tensor.half() if tensor.is_floating_point() else tensor
        save_file(state, dest / "model.safetensors", metadata={"format": "pt"})
    return dest


def main():
    """Apply the sample changes to a private compiler copy and invoke its normal CLI."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--quantize", choices=("w4bf16", "w8bf16", "bf16", "f16", "f32"),
                   default="w4bf16")
    p.add_argument("--num-core", type=int, choices=[1, 4], default=4)
    p.add_argument("--batch", type=int, choices=[1, 4], default=1)
    args = p.parse_args()
    source = Path(tpu_mlir.__file__).resolve().parent / "python"
    for name, digest in SOURCES.items():
        if hashlib.sha256((source / "llm" / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"incompatible TPU-MLIR compiler source: {name}")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        compiler = Path(tmp)
        shutil.copytree(source / "llm", compiler / "llm")
        subprocess.run(["patch", "--batch", "-p1", "-i", HERE / "tools/premerge.patch"],
                       cwd=compiler, check=True)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([tmp, os.environ.get("PYTHONPATH", "")]))
        weights = args.weights.resolve()
        if args.quantize == "f16":
            weights = fp16_weights(weights, compiler / "float16")
        cmd = [sys.executable, str(source / "tools/llm_convert.py"), "-m",
               str(weights), "-s", "256", "--max_pixels", "256,256", "-b", str(args.batch),
               "--chip", "bm1684x2", "--num_core", str(args.num_core),
               "-q", args.quantize, "-g", "64", "-o", str(output)]
        subprocess.run(cmd, env=env, cwd=compiler, check=True)


if __name__ == "__main__":
    main()
