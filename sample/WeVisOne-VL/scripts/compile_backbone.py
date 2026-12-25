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
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import tpu_mlir

HERE = Path(__file__).resolve().parents[1]

# Chip name -> default number of cores. The sample only ships single/multi-core
# configurations that were verified on the corresponding hardware.
DEFAULT_CORES = {
    "cv84x6": 4,
    "bm1684x": 1,
    "bm1688": 2,
    "cv186x": 1,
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


def patched_compiler(source):
    """Copy the installed tpu_mlir/python/llm and apply the sample patch."""
    compiler = Path(tempfile.mkdtemp(prefix="wevis_mlir_"))
    shutil.copytree(source / "llm", compiler / "llm")
    subprocess.run(["patch", "--batch", "-p1", "-i", str(HERE / "tools/premerge.patch")],
                   cwd=compiler, check=True)
    return compiler


def main():
    """Apply the sample changes to a private compiler copy and invoke its normal CLI."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--chip", choices=tuple(DEFAULT_CORES), default="cv84x6",
                   help="target chip (default: cv84x6)")
    p.add_argument("--quantize", choices=("w4bf16", "w8bf16", "bf16", "f16", "f32"),
                   default="w4bf16")
    p.add_argument("--num-core", type=int, default=0,
                   help="number of TPU cores (default: chip-specific)")
    p.add_argument("--q-group-size", type=int, default=64,
                   help="W4 quantization group size; 2B models need 32")
    p.add_argument("--batch", type=int, choices=[1, 4], default=1)
    p.add_argument("--seq-length", type=int, default=256)
    p.add_argument("--max-pixels", type=int, nargs=2, default=(256, 256), metavar=("W", "H"))
    p.add_argument("--embedding-disk", action="store_true",
                   help="store the token embedding table in config/embedding.bin (CV186X 2B)")
    args = p.parse_args()
    source = Path(tpu_mlir.__file__).resolve().parent / "python"
    if not (source / "llm" / "Qwen3VLConverter.py").is_file():
        raise RuntimeError(f"TPU-MLIR python sources not found under {source}")
    num_core = args.num_core or DEFAULT_CORES[args.chip]
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    compiler = patched_compiler(source)
    try:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(compiler), env.get("PYTHONPATH", "")])
        weights = args.weights.resolve()
        if args.quantize == "f16":
            weights = fp16_weights(weights, compiler / "float16")
        # llm_convert.py appends the installed tpu_mlir/python to sys.path at
        # import time; preload the patched llm package so it takes precedence.
        launcher = compiler / "run_llm_convert.py"
        launcher.write_text(
            "import os, runpy, sys\n"
            f"sys.path.insert(0, {str(compiler)!r})\n"
            "import tpu_mlir  # noqa: F401\n"
            f"sys.path.insert(0, {str(compiler)!r})\n"
            "import llm  # noqa: F401\n"
            "tools = os.path.join(os.environ['TPUC_ROOT'], 'python', 'tools', 'llm_convert.py')\n"
            "sys.argv = [tools] + sys.argv[1:]\n"
            "runpy.run_path(tools, run_name='__main__')\n"
        )
        cmd = [sys.executable, str(launcher), "-m", str(weights), "-s", str(args.seq_length),
               "--max_pixels", f"{args.max_pixels[0]},{args.max_pixels[1]}",
               "-b", str(args.batch), "--chip", args.chip, "--num_core", str(num_core),
               "-q", args.quantize, "-g", str(args.q_group_size), "-o", str(output)]
        if args.embedding_disk:
            cmd.append("--embedding_disk")
        subprocess.run(cmd, env=env, cwd=compiler, check=True)
    finally:
        shutil.rmtree(compiler, ignore_errors=True)


if __name__ == "__main__":
    main()
