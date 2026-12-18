"""Voice_Assistant 实时模式入口：麦克风 → 语音活动检测 → 识别 → 流式按句合成 → 喇叭。

用法（在 python/ 目录下）：
    # 麦克风输入，喇叭播放
    python3 realtime_assistant.py --input mic --output speaker
    # 用 wav 文件模拟麦克风输入，回答存成 wav（没有声卡的设备上验证用）
    python3 realtime_assistant.py --input wav --input-file ../datasets/asr_zh.wav \
        --output wav --output-dir ../realtime_out
"""

import argparse
import os
import queue
import tempfile
import threading
import time

import numpy as np

from audio_io import SAMPLE_RATE, MicInput, SpeakerOutput, WavDirOutput, WavInput
from config import load_config, stage_options
from registry import create
from text_utils import SentenceSplitter
from vad import SpeechDetector
from wav_io import write_wav


def _print_event(kind, **data):
    if kind == "utterance":
        print(f"\n[检测到语音] 时长 {data['seconds']:.2f} s", flush=True)
    elif kind == "asr":
        print(f"识别结果（{data['seconds']:.2f} s）：{data['text']}", flush=True)
    elif kind == "sentence":
        print(f"回答：{data['text']}（合成 {data['seconds']:.2f} s）", flush=True)
    elif kind == "output":
        if data.get("path"):
            print(f"  已保存到 {data['path']}", flush=True)
    elif kind == "error":
        print(f"[错误] {data['message']}", flush=True)


class RealtimeRunner:
    """处理检测到的语音：识别 → 生成回答 → 按句合成并输出。"""

    def __init__(self, asr, llm, tts, output, detector,
                 on_event=_print_event, sample_rate=SAMPLE_RATE,
                 split_max_chars=60, split_comma_chars=8,
                 split_first_comma_chars=2):
        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.output = output
        self.detector = detector
        self.on_event = on_event
        self.sample_rate = sample_rate
        self.split_max_chars = split_max_chars
        self.split_comma_chars = split_comma_chars
        self.split_first_comma_chars = split_first_comma_chars
        self._utterances = queue.Queue()

    def close(self):
        """按 TTS → LLM → ASR 的逆序释放模型。"""
        for engine in (self.tts, self.llm, self.asr):
            if engine is not None:
                engine.close()
        if self.output is not None:
            self.output.close()

    def handle_utterance(self, audio):
        """处理一整段语音。各阶段出错时打印错误并继续，不中断后续对话。"""
        try:
            text = self._transcribe(audio)
            if not text.strip():
                self.on_event("error", message="没有识别出文字")
                return
            self._answer(text)
        except Exception as e:  # noqa: BLE001 一轮出错不应终止整个实时循环
            self.on_event("error", message=f"处理语音失败：{e}")

    def _transcribe(self, audio):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "utterance.wav")
            write_wav(path, audio, self.sample_rate)
            start = time.time()
            text = self.asr.transcribe(path)
            seconds = time.time() - start
        self.on_event("asr", text=text, seconds=seconds)
        return text

    def _answer(self, text):
        """生成回答并合成播放：解码与语音合成重叠进行。

        语言模型每切出一句就放进队列，由独立的合成线程立即合成并输出，
        不用等整段回答生成完，这样合成耗时可以与后续解码重叠。
        """
        splitter = SentenceSplitter(max_chars=self.split_max_chars,
                                    comma_chars=self.split_comma_chars,
                                    first_comma_chars=self.split_first_comma_chars)
        sentences = queue.Queue()
        speaker = threading.Thread(target=self._speak_worker, args=(sentences,), daemon=True)
        speaker.start()
        try:
            for delta in self.llm.generate(text):
                if delta:
                    for sentence in splitter.push(delta):
                        sentences.put(sentence)
            for sentence in splitter.flush():
                sentences.put(sentence)
        finally:
            sentences.put(None)
            speaker.join()

    def _speak_worker(self, sentences):
        while True:
            sentence = sentences.get()
            if sentence is None:
                break
            self._speak(sentence)

    def _speak(self, sentence):
        try:
            start = time.time()
            audio, sample_rate = self.tts.synthesize(sentence)
            seconds = time.time() - start
            path = self.output.write(audio, sample_rate)
        except Exception as e:  # noqa: BLE001 单句合成或播放失败时跳过这一句
            self.on_event("error", message=f"语音合成失败「{sentence}」：{e}")
            return
        self.on_event("sentence", text=sentence, seconds=seconds)
        self.on_event("output", path=path)

    def _worker(self):
        while True:
            audio = self._utterances.get()
            if audio is None:
                break
            self.on_event("utterance", seconds=len(audio) / self.sample_rate)
            self.handle_utterance(audio)

    def run(self, frames):
        """持续读取音频帧，检测到一句话就交给处理线程。输入结束时处理剩下的语音。"""
        worker = threading.Thread(target=self._worker, daemon=True)
        worker.start()
        try:
            for frame in frames:
                audio = self.detector.push(frame)
                if audio is not None:
                    self._worker_event(audio)
            remaining = self.detector.flush()
            if remaining is not None:
                self._worker_event(remaining)
        finally:
            self._utterances.put(None)
            worker.join()

    def _worker_event(self, audio):
        self._utterances.put(audio)


def build_parser():
    parser = argparse.ArgumentParser(description="实时语音助手")
    parser.add_argument('--config', type=str, default="../configs/cv84x6.json")
    parser.add_argument('--input', choices=["mic", "wav"], default="mic")
    parser.add_argument('--input-file', type=str, default=None, help='wav 输入的音频文件')
    parser.add_argument('--output', choices=["speaker", "wav"], default="speaker")
    parser.add_argument('--output-dir', type=str, default="../realtime_out")
    parser.add_argument('--device-in', type=int, default=None, help='输入设备编号')
    parser.add_argument('--device-out', type=int, default=None, help='输出设备编号')
    parser.add_argument('-d', '--devid', type=int, default=0, help='TPU 设备编号')
    return parser


def main():
    args = build_parser().parse_args()
    if args.input == "wav" and not args.input_file:
        raise SystemExit("--input wav 需要用 --input-file 指定音频文件")

    config = load_config(args.config)
    realtime = config.get("realtime", {})
    detector = SpeechDetector(sample_rate=SAMPLE_RATE,
                              frame_ms=realtime.get("frame_ms", 30),
                              energy_threshold=realtime.get("energy_threshold", 0.01),
                              silence_ms=realtime.get("silence_ms", 800),
                              min_speech_ms=realtime.get("min_speech_ms", 300),
                              max_speech_ms=realtime.get("max_speech_ms", 15000),
                              pre_roll_ms=realtime.get("pre_roll_ms", 300))

    if args.input == "wav":
        audio_input = WavInput(args.input_file, detector.frame_samples)
    else:
        audio_input = MicInput(detector.frame_samples, device=args.device_in)
    if args.output == "wav":
        output = WavDirOutput(args.output_dir)
    else:
        output = SpeakerOutput(device=args.device_out)

    print("加载语音识别、语言模型、语音合成模型 ...", flush=True)
    asr = create("asr", config["asr"]["name"], stage_options(config, "asr"), args.devid)
    llm_opts = stage_options(config, "llm")
    llm_opts["system_prompt"] = config.get("system_prompt", "")
    llm = create("llm", config["llm"]["name"], llm_opts, args.devid)
    tts = create("tts", config["tts"]["name"], stage_options(config, "tts"), args.devid)

    runner = RealtimeRunner(asr, llm, tts, output, detector,
                            split_max_chars=realtime.get("split_max_chars", 60),
                            split_comma_chars=realtime.get("split_comma_chars", 8),
                            split_first_comma_chars=realtime.get("split_first_comma_chars", 2))
    print("开始监听，按 Ctrl-C 退出 ..." if args.input == "mic" else "开始处理输入音频 ...",
          flush=True)
    try:
        runner.run(audio_input.frames())
    except KeyboardInterrupt:
        print("\n已退出。", flush=True)
    finally:
        audio_input.close()
        runner.close()


if __name__ == "__main__":
    main()
