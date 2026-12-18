"""Voice_Assistant 网页界面入口。

用法（在 python/ 目录下）：
    python3 webui.py --config ../configs/cv84x6.json --port 8000
然后在浏览器打开 http://<设备IP>:8000
"""

import argparse
import json
import os
import queue
import tempfile
import threading
import uuid

from flask import Flask, Response, jsonify, request, send_from_directory

from config import load_config, stage_options
from pipeline import Pipeline
from registry import create


def build_engines(config, dev_id):
    """按配置文件创建三个阶段插件，返回 (asr, llm, tts)。"""
    asr = create("asr", config["asr"]["name"], stage_options(config, "asr"), dev_id)
    llm_opts = stage_options(config, "llm")
    llm_opts["system_prompt"] = config.get("system_prompt", "")
    llm = create("llm", config["llm"]["name"], llm_opts, dev_id)
    tts = create("tts", config["tts"]["name"], stage_options(config, "tts"), dev_id)
    return asr, llm, tts


def _quiet_event(kind, **data):
    return None


def create_app(pipeline, output_dir, page_path=None):
    """创建 Flask 应用。pipeline 需要提供 run() 和 reset()。"""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
    os.makedirs(output_dir, exist_ok=True)
    lock = threading.Lock()
    if page_path is None:
        page_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui.html")

    @app.route("/")
    def index():
        with open(page_path, "r", encoding="utf-8") as f:
            return Response(f.read(), mimetype="text/html")

    def parse_input():
        """读取请求里的音频或文字输入，返回 (audio_path, text, tmpdir)。"""
        upload = request.files.get("audio")
        audio_path = None
        text = None
        tmpdir = None
        if upload is not None and upload.filename:
            tmpdir = tempfile.TemporaryDirectory()
            ext = os.path.splitext(upload.filename)[1] or ".wav"
            audio_path = os.path.join(tmpdir.name, "input" + ext)
            upload.save(audio_path)
        else:
            payload = request.get_json(silent=True) or {}
            text = (payload.get("text") or "").strip()
        if audio_path is None and not text:
            if tmpdir is not None:
                tmpdir.cleanup()
            raise ValueError("请上传音频或输入文字")
        return audio_path, text, tmpdir

    @app.route("/api/chat", methods=["POST"])
    def chat():
        tmpdir = None
        try:
            try:
                audio_path, text, tmpdir = parse_input()
            except ValueError as e:
                return jsonify({"error": str(e)}), 400
            name = f"reply_{uuid.uuid4().hex[:10]}.wav"
            wav_path = os.path.join(output_dir, name)
            with lock:
                result = pipeline.run(audio_path=audio_path, text=text, wav_path=wav_path)
            return jsonify({
                "asr_text": result["asr_text"],
                "answer": result["answer"],
                "audio_url": f"/outputs/{name}",
                "asr_sec": result.get("asr_sec"),
                "llm_sec": result.get("llm_sec"),
                "ftl": result.get("ftl"),
                "tts_sec": result.get("tts_sec"),
            })
        except Exception as e:  # noqa: BLE001 返回给网页显示
            app.logger.exception("处理请求失败")
            return jsonify({"error": str(e)}), 500
        finally:
            if tmpdir is not None:
                tmpdir.cleanup()

    @app.route("/api/chat/stream", methods=["POST"])
    def chat_stream():
        """与 /api/chat 相同，但用 SSE 逐段返回：识别结果、回答文字增量和最终结果。"""
        try:
            audio_path, text, tmpdir = parse_input()
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        name = f"reply_{uuid.uuid4().hex[:10]}.wav"
        wav_path = os.path.join(output_dir, name)
        events = queue.Queue()

        def emit(kind, **data):
            events.put((kind, data))

        def worker():
            try:
                with lock:
                    result = pipeline.run(audio_path=audio_path, text=text, wav_path=wav_path,
                                          on_event=emit)
                events.put(("done", result))
            except Exception as e:  # noqa: BLE001 返回给网页显示
                app.logger.exception("处理请求失败")
                events.put(("error", {"error": str(e)}))
            finally:
                if tmpdir is not None:
                    tmpdir.cleanup()
                events.put(None)

        threading.Thread(target=worker, daemon=True).start()

        def generate():
            while True:
                item = events.get()
                if item is None:
                    break
                kind, data = item
                if kind == "done":
                    payload = {
                        "type": "done",
                        "asr_text": data["asr_text"],
                        "answer": data["answer"],
                        "audio_url": f"/outputs/{name}",
                        "asr_sec": data.get("asr_sec"),
                        "llm_sec": data.get("llm_sec"),
                        "ftl": data.get("ftl"),
                        "tts_sec": data.get("tts_sec"),
                    }
                elif kind == "error":
                    payload = {"type": "error", "error": data["error"]}
                else:
                    payload = {"type": kind, **data}
                yield "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

        return Response(generate(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.route("/api/reset", methods=["POST"])
    def reset():
        with lock:
            pipeline.reset()
        return jsonify({"ok": True})

    @app.route("/outputs/<path:name>")
    def outputs(name):
        return send_from_directory(output_dir, name)

    return app


def build_parser():
    parser = argparse.ArgumentParser(description="Voice_Assistant 网页界面")
    parser.add_argument('--config', type=str, default="../configs/cv84x6.json")
    parser.add_argument('--host', type=str, default="0.0.0.0")
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--output-dir', type=str, default="../web_outputs")
    parser.add_argument('-d', '--devid', type=int, default=0, help='TPU 设备编号')
    return parser


def main():
    args = build_parser().parse_args()
    config = load_config(args.config)
    print("加载语音识别、语言模型、语音合成模型 ...", flush=True)
    asr, llm, tts = build_engines(config, args.devid)
    output_dir = os.path.abspath(args.output_dir)
    pipeline = Pipeline(asr, llm, tts, on_event=_quiet_event)
    app = create_app(pipeline, output_dir)
    print(f"打开浏览器访问 http://<设备IP>:{args.port} （按 Ctrl-C 退出）", flush=True)
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()