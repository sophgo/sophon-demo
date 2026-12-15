"""Voice_Assistant 命令行入口：识别 → 生成回答 → 合成语音。

用法（在 python/ 目录下）：
    python3 voice_assistant.py --config ../configs/cv84x6.json -a ../datasets/asr_zh.wav
    python3 voice_assistant.py --config ../configs/cv84x6.json --text "今天天气怎么样"
"""

import argparse
import logging
import os
import sys

from config import load_config, stage_options
from pipeline import Pipeline
from registry import available, create


def build_parser():
    parser = argparse.ArgumentParser(description="ASR + LLM + TTS voice assistant")
    parser.add_argument('--config', type=str, default="../configs/cv84x6.json",
                        help='配置文件，默认 ../configs/cv84x6.json')
    parser.add_argument('-a', '--audio', type=str, action='append', default=[],
                        help='待识别的音频文件，可重复指定，按多轮对话依次处理')
    parser.add_argument('--text', type=str, action='append', default=[],
                        help='直接输入文字（跳过识别），可重复指定')
    parser.add_argument('-o', '--output', type=str, default="output.wav",
                        help='输出 wav 的路径，默认 output.wav；多个输入时自动加序号')
    parser.add_argument('--asr', type=str, default=None,
                        help='语音识别插件名称，none 表示不启用，默认取配置文件中的名称')
    parser.add_argument('--llm', type=str, default=None,
                        help='语言模型插件名称，none 表示不启用，默认取配置文件中的名称')
    parser.add_argument('--tts', type=str, default=None,
                        help='语音合成插件名称，none 表示不启用，默认取配置文件中的名称')
    parser.add_argument('-d', '--devid', type=int, default=0, help='device ID to use')
    return parser


def pick_name(config, stage, override):
    """确定某个阶段使用的插件：命令行 > 配置文件；none 表示不启用。"""
    name = override if override is not None else config.get(stage, {}).get("name")
    if name is None or name == "none":
        return None
    if name not in available(stage):
        raise SystemExit(f"阶段 {stage} 没有名为 {name!r} 的插件，可用：{', '.join(available(stage))}")
    return name


def output_path(base, index, total):
    if total == 1:
        return base
    root, ext = os.path.splitext(base)
    return f"{root}_{index}{ext}"


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args()
    if not args.audio and not args.text:
        raise SystemExit("请用 -a 提供音频文件，或用 --text 提供文字")
    for audio in args.audio:
        if not os.path.exists(audio):
            raise SystemExit(f"找不到音频文件：{audio}")

    config = load_config(args.config)
    names = {stage: pick_name(config, stage, getattr(args, stage))
             for stage in ("asr", "llm", "tts")}
    if not args.text and names["asr"] is None:
        raise SystemExit("输入的是音频，但语音识别未启用（--asr none）")
    if names["asr"] is None and names["llm"] is None and names["tts"] is None:
        raise SystemExit("语音识别、语言模型、语音合成都未启用，没有可以执行的阶段")

    engines = {}
    if args.audio:
        print("加载语音识别模型 ...")
        engines["asr"] = create("asr", names["asr"], stage_options(config, "asr"), args.devid)
    if names["llm"] is not None:
        print("加载语言模型 ...")
        llm_opts = stage_options(config, "llm")
        llm_opts["system_prompt"] = config.get("system_prompt", "")
        engines["llm"] = create("llm", names["llm"], llm_opts, args.devid)
    if names["tts"] is not None:
        print("加载语音合成模型 ...")
        engines["tts"] = create("tts", names["tts"], stage_options(config, "tts"), args.devid)

    pipeline = Pipeline(**engines)
    inputs = [("audio", path) for path in args.audio] + [("text", text) for text in args.text]
    try:
        for index, (kind, value) in enumerate(inputs, 1):
            print("\n" + "=" * 60)
            if kind == "audio":
                pipeline.run(audio_path=value, wav_path=output_path(args.output, index, len(inputs)))
            else:
                pipeline.run(text=value, wav_path=output_path(args.output, index, len(inputs)))
    finally:
        # 退出前按顺序释放模型，否则解释器退出时释放显存会报 bm free gmem failed
        pipeline.close()


if __name__ == "__main__":
    main()
