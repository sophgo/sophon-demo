# ==============================================================================
# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================

"""注意力掩码的单元测试。需要安装 sophon-sail，不连接设备也可以运行。

运行方式（在 python/ 目录下）：
    python3 -m unittest discover -s tests -v
"""

import unittest

import numpy as np
from sophon import sail

import qwen3_5


def build_mask(values, sail_dtype):
    """按 qwen3_5.py 中的做法，用给定的类型生成一个掩码数组。"""
    array = np.array(values, dtype=qwen3_5.mask_type_convert(sail_dtype))
    return qwen3_5.mask_view(array, sail_dtype)


class MaskTest(unittest.TestCase):
    def test_fp16_mask_keeps_bit_pattern(self):
        mask = build_mask([0, 0xF0E2], sail.Dtype.BM_FLOAT16)
        self.assertEqual(mask.dtype, np.float16)
        np.testing.assert_array_equal(mask.view(np.uint16), [0, 0xF0E2])
        self.assertLess(float(mask[1]), 0)

    def test_bf16_mask_keeps_bit_pattern(self):
        mask = build_mask([0, 0xC61C], sail.Dtype.BM_BFLOAT16)
        self.assertEqual(mask.dtype, np.uint16)
        np.testing.assert_array_equal(mask, [0, 0xC61C])

    def test_fp16_mask_from_zeros(self):
        array = np.zeros(4, dtype=qwen3_5.mask_type_convert(sail.Dtype.BM_FLOAT16))
        array[2:] = 0xF0E2
        mask = qwen3_5.mask_view(array, sail.Dtype.BM_FLOAT16)
        np.testing.assert_array_equal(mask.view(np.uint16), [0, 0, 0xF0E2, 0xF0E2])


if __name__ == "__main__":
    unittest.main()
