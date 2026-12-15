"""引用 sample/ 下现有例程代码的公共辅助函数。"""

import os
import sys

from config import REPO_ROOT


def sample_dir(sample):
    """返回某个例程的根目录（<仓库根>/sample/<sample>）。"""
    return os.path.join(REPO_ROOT, "sample", sample)


def add_sample_python(sample):
    """把某个例程的 python/ 目录加入模块搜索路径，以便直接导入它的推理代码。"""
    path = os.path.join(sample_dir(sample), "python")
    if path not in sys.path:
        sys.path.insert(0, path)
    return path
