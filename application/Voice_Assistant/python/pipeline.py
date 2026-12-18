"""主流程：识别 → 生成回答 → 合成语音。"""

import time

from wav_io import write_wav


def _print_event(kind, **data):
    if kind == "asr":
        print(f"\n识别结果（{data['seconds']:.2f} s）：{data['text']}")
    elif kind == "answer_delta":
        print(data["text"], end="", flush=True)
    elif kind == "answer":
        print(f"\n回答耗时 {data['seconds']:.2f} s，首 token {data['ftl']:.2f} s")
    elif kind == "tts":
        print(f"语音合成 {data['seconds']:.2f} s，音频时长 {data['audio_seconds']:.2f} s，"
              f"已保存到 {data['wav_path']}")


class Pipeline:
    """把 ASR、LLM、TTS 三个阶段串起来，三者都可以为 None（表示跳过该阶段）。

    on_event(kind, **data) 依次收到：
        "asr"          text, seconds
        "answer_delta" text               （回答逐段输出）
        "answer"       text, seconds, ftl （ftl 为首 token 延迟）
        "tts"          seconds, audio_seconds, wav_path
    """

    def __init__(self, asr=None, llm=None, tts=None, on_event=_print_event):
        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.on_event = on_event

    def reset(self):
        """开始新的对话。"""
        if self.llm is not None:
            self.llm.reset()

    def close(self):
        """释放三个阶段占用的模型资源。在程序退出前调用，避免退出时显存释放报错。

        多个 sail 引擎需要按创建的逆序释放（后创建的模型先释放），
        因此这里按 语音合成 → 语言模型 → 语音识别 的顺序。
        """
        for engine in (self.tts, self.llm, self.asr):
            if engine is not None:
                engine.close()

    def run(self, audio_path=None, text=None, wav_path=None, on_event=None):
        """处理一轮：输入音频或文字，返回本轮的各项结果。

        on_event 不为 None 时用它代替创建 Pipeline 时的回调（网页流式返回用）。
        """
        if on_event is None:
            on_event = self.on_event
        if text is None:
            if self.asr is None:
                raise ValueError("没有提供文字，并且未启用语音识别，无法得到输入内容")
            start = time.time()
            text = self.asr.transcribe(audio_path)
            asr_sec = time.time() - start
            on_event("asr", text=text, seconds=asr_sec)
        else:
            asr_sec = None

        if self.llm is None:
            # 未启用语言模型：只做识别，或把输入的文字直接送去合成
            answer, tts_input = "", text
            llm_sec = first_token_sec = None
        else:
            start = time.time()
            answer = ""
            first_token_sec = None
            for piece in self.llm.generate(text):
                if piece:
                    if first_token_sec is None:
                        first_token_sec = time.time() - start
                    answer += piece
                    on_event("answer_delta", text=piece)
            llm_sec = time.time() - start
            tts_input = answer
            on_event("answer", text=answer, seconds=llm_sec,
                     ftl=0.0 if first_token_sec is None else first_token_sec)

        tts_sec = None
        if self.tts is not None and tts_input.strip():
            start = time.time()
            audio, sample_rate = self.tts.synthesize(tts_input)
            tts_sec = time.time() - start
            if wav_path:
                write_wav(wav_path, audio, sample_rate)
            on_event("tts", seconds=tts_sec,
                     audio_seconds=len(audio) / sample_rate, wav_path=wav_path)

        return {"asr_text": text, "answer": answer, "wav_path": wav_path,
                "asr_sec": asr_sec, "llm_sec": llm_sec,
                "ftl": first_token_sec, "tts_sec": tts_sec}
