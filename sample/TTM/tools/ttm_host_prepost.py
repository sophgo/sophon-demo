#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Host-side preprocessing/postprocessing for the forecasters-only BModel.

The deployed BModel exports only the two forecasters (see
``export_onnx.py --split``).  Everything around them — the masked std
scaler, the robust LOWESS decomposition, the quantile merge and the inverse
scaling — runs here, on the host, with the official PyTorch code so it is
bit-exact with the official model.

Why the split: on windows with long zero-padded regions the LOWESS Tukey
reweighting is numerically ill-conditioned.  When ``median(|residual|)``
collapses to the ``eps`` floor the Tukey weights degenerate into a hard
selector on "residual == median"; a ~1e-6 reduction-order difference between
the exported graph and eager then flips large groups of weights and
amplifies into ~0.9-scale forecast errors (observed on hospital windows
with 440/512 masked points).  Moving LOWESS to the host removes the
divergence entirely; the forecasters themselves agree with eager to ~4e-7
in scaled space.

Batch usage (values [N,512] float32, mask [N,512])::

    pp = HostPrePost(model_dir, source_dir)
    scaled, _, residual, _, loc, scale = pp.preprocess(values, mask)
    tq, rq = device_infer(scaled, residual)
    point, quant = pp.postprocess(tq, rq, loc, scale)

The device graph takes only ``scaled`` and ``residual``: the official
forecasters use a ``TinyTimeMixerNOPScaler`` internally, so the observed
masks have no live data path inside them (verified element-wise); the masks
remain host-side for the outer StdScaler and the LOWESS weights.
"""

import os
import sys

import numpy as np
import torch

# Reuse the pinned replay helpers (scaler inverse is taken from the loaded
# model itself); import from the same directory regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from export_onnx import combine_quantiles_fast, load_model, robust_lowess_like  # noqa: E402


class HostPrePost:
    """Official scaler + LOWESS + quantile merge + inverse scaling, host side."""

    def __init__(self, model_dir, source_dir):
        self.model = load_model(model_dir, source_dir)
        self.residual_context_length = self.model.config.residual_context_length

    def preprocess(self, values, mask):
        """values/mask: [N, 512] float32 -> scaled-space model inputs.

        Returns numpy arrays (scaled [N,512], cmask [N,512], residual [N,L],
        rmask [N,L]) plus the torch loc/scale tensors [N,1,1] needed by
        :meth:`postprocess`.

        LOWESS runs **one window at a time**: batched conv1d uses a different
        reduction order than the batch-1 official path, and the resulting
        ~1e-6 differences flip the hard Tukey-bisquare selector on windows
        whose MAD sits at the eps floor — the same ill-conditioning that
        motivated the host split in the first place.  The per-window loop
        is bit-exact with the official eager replay by construction.
        """
        v = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
        m = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))
        v = v.view(-1, v.shape[-1], 1)
        m = m.view(-1, m.shape[-1], 1)
        l_res = self.residual_context_length
        n = v.shape[0]
        scaled_all, residual_all = [], []
        locs, scales = [], []
        with torch.no_grad():
            for i in range(n):
                # Per-window scaler as well: batched reductions change the
                # summation order (~1e-7), and the LOWESS Tukey selector one
                # stage later amplifies exactly that class of difference.
                scaled, loc, scale = self.model.scaler(v[i:i + 1], m[i:i + 1])
                trend_signal, _ = robust_lowess_like(scaled)
                residual_all.append(
                    (scaled[:, -l_res:, :] - trend_signal[:, -l_res:, :]).contiguous()
                )
                scaled_all.append(scaled)
                locs.append(loc)
                scales.append(scale)
        scaled = torch.cat(scaled_all, dim=0)
        residual = torch.cat(residual_all, dim=0)
        loc = torch.cat(locs, dim=0)
        scale = torch.cat(scales, dim=0)
        return (
            scaled.numpy().reshape(n, -1),
            m.numpy().reshape(n, -1),
            residual.numpy().reshape(n, -1),
            m[:, -l_res:, :].numpy().reshape(n, -1),
            loc,
            scale,
        )

    def postprocess(self, trend_quant, resid_quant, loc, scale):
        """Merge forecaster outputs and undo the scaling.

        Inputs are the numpy quantile tensors [N,9,30] of the two forecasters
        in scaled space (the point forecasts are their median rows, so the
        device graph exports quantiles only); returns numpy point [N,30] and
        quantiles [N,9,30] in the original data space.
        """
        n = trend_quant.shape[0]
        tq = torch.from_numpy(trend_quant).view(n, 9, 30, 1)
        rq = torch.from_numpy(resid_quant).view(n, 9, 30, 1)
        # The scaler's loc/scale are [N,1,1]; the 4-D quantile tensor needs a
        # trailing axis for correct broadcasting (the official batch-1 path
        # trivially aligned, batched replay does not).
        loc4 = loc.unsqueeze(-1)
        scale4 = scale.unsqueeze(-1)
        with torch.no_grad():
            point = self.model.scaler.inverse(
                data=tq[:, 4] + rq[:, 4], loc=loc, scale=scale
            )
            _, q = combine_quantiles_fast(tq, rq)
            q = self.model.scaler.inverse(data=q, loc=loc4, scale=scale4)
        return (
            point.numpy().reshape(n, 30),
            q.numpy().reshape(n, 9, 30),
        )
