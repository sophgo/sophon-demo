# ===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ===----------------------------------------------------------------------===#

"""Local monitoring API. Mode changes are serialized by the manager."""

from config import MODES, ROOT
from flask import Flask, jsonify, request, send_file


def create_app(manager):
    """Return a Flask app using the initialized manager for all requests."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024

    @app.get("/")
    def index():
        """Serve the bundled UI from the application root."""
        return send_file(ROOT / "python/webui.html")

    @app.get("/favicon.ico")
    def favicon():
        """Return empty 204 so browser tabs do not log a missing icon error."""
        return ("", 204)

    @app.get("/api/status")
    def status():
        """Return a JSON snapshot, including any active worker error."""
        return jsonify(manager.snapshot())

    @app.post("/api/mode")
    def switch():
        """Apply a JSON mode request and return the active layout.

        Respond with 400 before teardown on bad input or 503 if startup fails.
        Manager.switch stops the previous pipeline (including VLM worker and
        NPU ION release) before starting the replacement topology.
        """
        body = request.get_json(silent=True)
        mode = body.get("mode") if isinstance(body, dict) else None
        if not isinstance(mode, str) or mode not in MODES:
            return jsonify(error="Expected 4b or 9b"), 400
        try:
            run = manager.switch(mode)
        except (OSError, ValueError, RuntimeError) as exc:
            return jsonify(error=str(exc)), 503
        reply = {"mode": mode}
        cfg = getattr(run, "cfg", None)
        if isinstance(cfg, dict) and "vlm_backend" in cfg:
            reply["vlm_backend"] = cfg["vlm_backend"]
        return jsonify(reply)

    return app
