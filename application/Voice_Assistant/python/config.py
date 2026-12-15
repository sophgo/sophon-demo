"""配置加载：配置文件中的相对路径一律相对于仓库根目录。"""

import json
import os

# 本文件位于 <仓库根>/application/Voice_Assistant/python/config.py
REPO_ROOT = os.environ.get("SOPHON_DEMO_ROOT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

# 这些选项的值是路径，需要按仓库根目录解析
PATH_KEYS = ("model", "config", "bert")


def resolve_path(path):
    """把相对路径解析为绝对路径，绝对路径原样返回。"""
    if not path or os.path.isabs(path):
        return path
    return os.path.join(REPO_ROOT, path)


def load_config(path):
    """读取 JSON 配置文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def stage_options(config, stage, override=None):
    """取出某个阶段的选项，合并命令行覆盖项，并解析其中的路径。

    返回新的字典，不修改传入的配置。override 中值为 None 的项被忽略。
    """
    opts = dict(config.get(stage, {}))
    for key, value in (override or {}).items():
        if value is not None:
            opts[key] = value
    for key in PATH_KEYS:
        if key in opts:
            opts[key] = resolve_path(opts[key])
    return opts
