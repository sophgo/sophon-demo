#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Run WeVisOne-VL static single-image graphs with the libsophon BMRT binding."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image


def load_processor_for(config):
    from inputs import load_processor
    return load_processor(config)


def parse_boxes(text, dense):
    """Read normalized xyxy bins, rejecting malformed object-to-box alignment."""
    boxes = []
    for body in re.findall(r"<box>(.*?)(?:</box>|$)", text, flags=re.DOTALL):
        groups = re.findall(r"(?:<\d+>\s*){4}(?:<OBJ>)?", body)
        for group in groups:
            if dense and not group.endswith("<OBJ>"):
                raise ValueError("missing <OBJ> after box")
            x1, y1, x2, y2 = map(int, re.findall(r"<(\d+)>", group))
            if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
                raise ValueError("invalid normalized box")
            boxes.append([v / 1000 for v in (x1, y1, x2, y2)])
    if dense and text.count("<OBJ>") != len(boxes):
        raise ValueError("box count differs from object token count")
    return boxes


def generate(token, decode, position, budget):
    """Advance the KV cache and retain the raw final-layer state of each <OBJ>."""
    ids, states = [], []
    for _ in range(budget):
        if token in (151645, 151643):
            return ids, states
        ids.append(token)
        token, state = decode(token, position)
        if ids[-1] == 152678:
            states.append(state.copy())
        position += 1
    if token not in (151645, 151643):
        raise ValueError("generation reached its token limit before EOS")
    return ids, states


def floats(value):
    """Convert BMRT FP16/FP32 or raw BF16 into host FP32 values."""
    if value.dtype == np.uint16:
        return (value.astype(np.uint32) << 16).view(np.float32)
    return value.astype(np.float32, copy=False)


class Graphs:
    def __init__(self, path, device):
        from wevis_bmrt import Model
        self.model = Model(str(path), device)

    def run(self, name, *values):
        """Pack each host tensor according to the compiled graph's signature."""
        specs = self.model.inputs(name)
        if len(specs) != len(values):
            raise ValueError(f"{name} expects {len(specs)} inputs, received {len(values)}")
        arrays = []
        for (shape, dtype), item in zip(specs, values):
            value = np.asarray(item)
            if dtype == "uint16" and value.dtype != np.uint16:
                bits = value.astype(np.float32).view(np.uint32)
                value = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
            elif dtype != "uint16" and value.dtype == np.uint16:
                value = floats(value)
            arrays.append(np.ascontiguousarray(value, dtype=dtype).reshape(shape))
        return self.model.run(name, arrays)


class Backbone(Graphs):
    def __init__(self, path, device, config):
        super().__init__(path, device)
        model_config = json.loads((config / "config.json").read_text(encoding="utf-8"))
        self.layers = model_config["text_config"]["num_hidden_layers"]
        self.has_embedding = self.net_exists("embedding")
        self._emb = None
        if self.has_embedding:
            self.prefill_len = self.model.inputs("embedding")[0][0][1]
        else:
            # --embedding_disk bmodels have no embedding net: gather rows from
            # config/embedding.bin ([vocab, hidden] raw BF16) on the CPU.
            vocab = model_config["text_config"]["vocab_size"]
            hidden = model_config["text_config"]["hidden_size"]
            self._emb = np.memmap(str(config / "embedding.bin"), dtype=np.uint16,
                                  mode="r").reshape(vocab, hidden)
            self.prefill_len = self.model.inputs("block_0")[0][0][1]

    def net_exists(self, name):
        try:
            self.model.inputs(name)
            return True
        except Exception:
            return False

    def prefill(self, ids, pixels):
        """Run one vision pass and prefill all transformer blocks."""
        from inputs import rope_positions, vision_positions
        self.length = ids.size
        self.capacity = self.model.inputs("block_cache_0")[3][0][1]
        if self.length >= self.capacity:
            raise ValueError("prompt exceeds compiled KV capacity")
        self.keys, self.values = [], []
        prefill_len = self.prefill_len
        if self.length > prefill_len:
            raise ValueError("prompt exceeds prefill capacity")
        padded = np.pad(ids, ((0, 0), (0, prefill_len-self.length)))
        if self.has_embedding:
            hidden, = self.run("embedding", np.where(padded == 151655, 0, padded))
        else:
            hidden = np.ascontiguousarray(
                self._emb[np.where(padded == 151655, 0, padded)]).astype(np.uint16)
        pos, indices, weights = vision_positions(16, 16)
        vit = self.run("vit", pixels, pos, indices, weights, np.zeros((1, 1, 256, 256)))
        if len(vit) != 8:
            raise ValueError("vit must return four merged and four pre-merge feature tensors")
        slots = np.flatnonzero(ids[0] == 151655)
        hidden[:, slots, :] = vit[0].reshape(1, len(slots), -1)
        positions = rope_positions(ids, 16, 16)
        next_pos = int(positions.max()) + 1
        positions = np.pad(positions, ((0, 0), (0, prefill_len-self.length)))
        causal = np.triu(np.full((prefill_len, prefill_len), -10000, np.float32), k=1)
        for i in range(self.layers):
            inputs = [hidden, positions]
            if len(self.model.inputs(f"block_{i}")) == 3:
                inputs.append(causal)
            hidden, key, value = self.run(f"block_{i}", *inputs)
            self.keys.append(key)
            self.values.append(value)
            if i < 3:
                add = np.zeros_like(hidden)
                add[:, slots, :] = vit[i+1].reshape(1, len(slots), -1)
                combined, = self.run("add", hidden, add)
                hidden = combined.reshape(hidden.shape)
        token, = self.run("lm_head", hidden[:, self.length-1, :])
        return int(token.item()), next_pos, [floats(x) for x in vit[4:]]

    def decode(self, token, position):
        """Consume one generated token and return the next token and pre-norm hidden."""
        if self.length >= self.capacity:
            raise ValueError("KV cache is full")
        if self.has_embedding:
            hidden, = self.run("embedding_cache", [token])
        else:
            hidden = np.ascontiguousarray(self._emb[token]).astype(np.uint16).reshape(1, 1, -1)
        mask = np.zeros(self.capacity + 1, np.float32)
        mask[self.length:-1] = -10000
        for i in range(self.layers):
            hidden, k, v = self.run(f"block_cache_{i}", hidden, [position]*3, mask,
                                    self.keys[i], self.values[i])
            self.keys[i][:, self.length:self.length+1] = k
            self.values[i][:, self.length:self.length+1] = v
        self.length += 1
        token, = self.run("lm_head", hidden)
        return int(token.item()), floats(hidden).reshape(1, -1)

    def release(self):
        """Drop the BMRT context and KV cache so the pixel decoder can be loaded afterwards."""
        import gc
        self.model = None
        self._emb = None
        self.keys = None
        self.values = None
        gc.collect()


def resize_alpha(alpha, size):
    """Match the teacher's bilinear interpolation with align_corners=False."""
    def coordinates(src, dst):
        p = (np.arange(dst, dtype=np.float32) + 0.5) * (src / dst) - 0.5
        p = np.clip(p, 0, src - 1)
        low = p.astype(np.int32)
        return low, np.minimum(low + 1, src - 1), (p - low).astype(np.float32)

    x0, x1, fx = coordinates(alpha.shape[1], size[0])
    y0, y1, fy = coordinates(alpha.shape[0], size[1])
    rows = alpha[:, x0] * (1 - fx) + alpha[:, x1] * fx
    return rows[y0] * (1 - fy[:, None]) + rows[y1] * fy[:, None]


def predict(backbone, config, image, task, query, max_tokens, decoder=None):
    """Return structured text, boxes, and one full-resolution alpha per instance.

    ``decoder`` is an optional separate ``Graphs`` model loaded with the
    ``wevis_mask`` net (used when the backbone has to be released before the
    pixel decoder can fit into the NPU heap, e.g. CV186X).
    """
    from inputs import box_fourier, load_processor, prepare
    from wevisone_vl.prompts import build_prompt

    prompt = build_prompt(task, query)
    ids, pixels = prepare(config, image, prompt)
    token, next_pos, levels = backbone.prefill(ids, pixels)
    ids, states = generate(token, backbone.decode, next_pos,
                           min(max_tokens, backbone.capacity - backbone.length))
    tokenizer, _ = load_processor(config)
    text = tokenizer.decode(ids, skip_special_tokens=False)
    dense = task != "referring"
    boxes = parse_boxes(text, dense)
    masks = []
    if dense:
        if len(states) != len(boxes):
            raise ValueError("number of hidden states differs from number of boxes")
        resample = getattr(Image, "Resampling", Image).BICUBIC
        rgb = np.asarray(image.resize((1024, 1024), resample), np.float32)
        rgb = rgb.transpose(2, 0, 1)[None] / 255
        runner = decoder if decoder is not None else backbone
        for box, state in zip(boxes, states):
            logits, = runner.run("wevis_mask", rgb, *levels, state, box, box_fourier(box))
            alpha = 1 / (1 + np.exp(-np.clip(logits[0], -80, 80)))
            masks.append(resize_alpha(alpha, image.size))
    return {"prompt": prompt, "response": text, "token_ids": ids, "boxes": boxes}, masks


def predict_sequential(backbone_path, decoder_path, config, device, image, task, query,
                       max_tokens, tokenizer=None, backbone_cls=Backbone, decoder_cls=Graphs):
    """Run one prediction, releasing the backbone before loading the pixel decoder."""
    from inputs import box_fourier, prepare
    from wevisone_vl.prompts import build_prompt

    if tokenizer is None:
        tokenizer, _ = load_processor_for(config)
    prompt = build_prompt(task, query)
    ids, pixels = prepare(config, image, prompt)
    backbone = backbone_cls(backbone_path, device, config)
    try:
        token, next_pos, levels = backbone.prefill(ids, pixels)
        gen_ids, states = generate(token, backbone.decode, next_pos,
                                   min(max_tokens, backbone.capacity - backbone.length))
    finally:
        backbone.release()
    text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    dense = task != "referring"
    boxes = parse_boxes(text, dense)
    masks = []
    if dense:
        if len(states) != len(boxes):
            raise ValueError("number of hidden states differs from number of boxes")
        resample = getattr(Image, "Resampling", Image).BICUBIC
        rgb = np.asarray(image.resize((1024, 1024), resample), np.float32)
        rgb = rgb.transpose(2, 0, 1)[None] / 255
        decoder = decoder_cls(decoder_path, device)
        try:
            for box, state in zip(boxes, states):
                logits, = decoder.run("wevis_mask", rgb, *levels, state, box, box_fourier(box))
                alpha = 1 / (1 + np.exp(-np.clip(logits[0], -80, 80)))
                masks.append(resize_alpha(alpha, image.size))
        finally:
            del decoder
            import gc
            gc.collect()
    return {"prompt": prompt, "response": text, "token_ids": gen_ids, "boxes": boxes}, masks


def main():
    """Run the selected task and record latency from preprocessing to output arrays."""
    p = argparse.ArgumentParser(description=__doc__)
    sample = Path(__file__).resolve().parents[1]
    models = sample / "models" / "CV84X6"
    p.add_argument("--backbone", type=Path, default=models /
                   "weights_w4bf16_seq256_bm1684x2_4core_static_20261204_144905.bmodel")
    p.add_argument("--decoder", type=Path, default=models / "wevisone_vl_4b_mask_f16_bm1684x2.bmodel")
    p.add_argument("--config", type=Path, default=sample / "python/config")
    for name in ("image", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--task", choices=["referring", "matting"], required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--sequential", action="store_true",
                   help="release the backbone before loading the pixel decoder "
                        "(needed on CV186X where both cannot share the NPU heap)")
    args = p.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        p.error("invalid repeat or warmup count")
    image = Image.open(args.image).convert("RGB")
    args.output.mkdir(parents=True, exist_ok=True)
    durations = []
    if args.sequential:
        tokenizer, _ = load_processor_for(args.config)
        for i in range(args.warmup + args.repeat):
            start = time.perf_counter()
            result, masks = predict_sequential(args.backbone, args.decoder, args.config,
                                               args.device, image, args.task, args.query,
                                               args.max_tokens, tokenizer)
            elapsed = time.perf_counter() - start
            if i >= args.warmup:
                durations.append(elapsed)
    else:
        backbone = Backbone(args.backbone, args.device, args.config)
        if args.task == "matting":
            backbone.model.load(str(args.decoder))
        for i in range(args.warmup + args.repeat):
            start = time.perf_counter()
            result, masks = predict(backbone, args.config, image, args.task, args.query,
                                    args.max_tokens)
            elapsed = time.perf_counter() - start
            if i >= args.warmup:
                durations.append(elapsed)
    result.update(task=args.task, query=args.query, times_s=durations, warmup=args.warmup)
    result["image_size"] = image.size
    result["rgb_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
    for i, alpha in enumerate(masks):
        np.save(args.output / f"alpha-{i}.npy", alpha)
        Image.fromarray(np.rint(alpha*255).astype(np.uint8)).save(args.output / f"alpha-{i}.png")
    (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
