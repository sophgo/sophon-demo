#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

"""Export the official IBM Granite TinyTimeMixer R3 to a static ONNX graph.

The official default revision ("512-30-dec-90-r3") uses
``TinyTimeMixerForDecomposedPrediction`` with context_length=512 and
prediction_length=30 on a single univariate channel.  The R3 decomposition
path (``robust_lowess_like`` -> trend forecaster + residual forecaster ->
quantile merge -> inverse scaling) is a deterministic composition of the two
official ``TinyTimeMixerForPrediction`` forecasters.  :class:`TTMR3ForecastWrapper`
replays that path step by step, mirroring
``TinyTimeMixerForDecomposedPrediction._forward_decomposed`` in the pinned
granite-tsfm source, and is exported as a static ONNX graph:

  inputs:  past_values         [1, 512, 1] float32
           past_observed_mask  [1, 512, 1] float32 (1.0 = observed)
  outputs: prediction_outputs  [1, 30, 1]  float32 (point forecast)
           quantile_outputs    [1, 9, 30, 1] float32 (quantiles 0.1 .. 0.9)

Two export interfaces are supported:

**Full graph (default, reference/regression use).**  The entire decomposition
path is baked into one graph:

  inputs:  past_values         [1, 512, 1] float32
           past_observed_mask  [1, 512, 1] float32 (1.0 = observed)
  outputs: prediction_outputs  [1, 30, 1]  float32 (point forecast)
           quantile_outputs    [1, 9, 30, 1] float32 (quantiles 0.1 .. 0.9)

**Forecasters-only graph (``--split``, the deployable interface).**  The
masked scaler, robust LOWESS, quantile merge and inverse scaling run on the
host with the official PyTorch code (see ``tools/ttm_host_prepost.py``); the
BModel only executes the two numerically well-conditioned transformers:

  inputs:  scaled         [1, 512, 1] float32
           residual       [1,  90, 1] float32
  outputs: trend_quantile  [1, 9, 30, 1]  trend forecaster quantiles
           resid_quantile  [1, 9, 30, 1]  residual forecaster quantiles

  (The point forecasts are exactly the median row ``quantile[:, 4]`` — verified
  numerically against the four-output export — so only the quantile tensors
  cross the host/device boundary and the host slices out the median.  This
  also avoids a TPU-MLIR io_tag address-allocation hazard: with the separate
  point outputs the compiler placed the point Slice's buffer inside the
  quantile Permute's buffer, and the two overlapping graph outputs corrupted
  each other on device.)

The observed-mask inputs are deliberately *not* part of the split graph: the
official forecasters apply a ``TinyTimeMixerNOPScaler`` (loc=0, scale=1
regardless of input), so ``past_observed_mask`` never reaches a live data
path inside them — TPU-MLIR's dead-input elimination would strip the masks
anyway.  The masks stay host-side, where the outer StdScaler and the LOWESS
weights genuinely depend on them.

The split exists because the LOWESS Tukey reweighting is numerically
ill-conditioned on heavily padded windows: when ``median(|residual|)``
collapses to the ``eps`` floor, Tukey weights become a hard selector on
"residual == median", and a ~1e-6 reduction-order difference between the
exported graph and eager flips large groups of weights, amplifying into
~0.9-scale forecast errors (observed on the hospital dataset).  Host-side
LOWESS is bit-exact with the official model by construction; the forecasters
themselves agree with eager to ~4e-7 in scaled space in the graph.  ``tools/check_wrapper.py``
verifies the full wrapper against the official model before conversion.

Usage:
    python export_onnx.py --model_dir <hf snapshot> --output ttm_r3.onnx --split
"""

import argparse
import os
import sys

import torch

# The pinned granite-tsfm source tree is required: the R3 decomposed model
# class is not part of the transformers library build at this revision.
DEFAULT_SOURCE = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "models", "origin", "granite-tsfm", "source",
    )
)


def median_along_dim(values, dim):
    """Median over one axis via TopK; bit-identical to ``torch.median``.

    The torch ONNX exporter has no lowering for the real-valued
    ``aten.median.dim`` overload used by ``robust_lowess_like``.  TopK with
    ``largest=False`` exposes only standard ONNX ops (TopK / Gather-style).

    Note that ``torch.median`` returns the *lower* of the two middle values
    for an even number of elements (unlike ``numpy.median``, which averages
    them).  The LOWESS context length 512 is even, so this distinction is
    load-bearing: averaging shifts both the DC guard and the MAD scale.
    """
    n = values.shape[dim]
    k = n // 2 + 1
    topk = torch.topk(values, k, dim=dim, largest=False).values
    if n % 2 == 1:
        return topk.narrow(dim, k - 1, 1)
    return topk.narrow(dim, k - 2, 1)


def gauss_kernel1d(w, device, dtype):
    """Odd-length normalised 1-D Gaussian kernel (mirrors ``_gaussian_kernel``).

    ``sigma`` defaults to ``0.25 * w`` upstream, with ~95% of the mass inside
    the window; the kernel is reshaped to [1, 1, w] for depthwise conv.
    """
    assert w % 2 == 1 and w >= 3
    sigma = 0.25 * w
    r = (w - 1) // 2
    xs = torch.arange(-r, r + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (xs / sigma) ** 2)
    kernel = kernel / (kernel.sum() + 1e-12)
    return kernel.view(1, 1, w)


def gauss_conv(x, weights, kernel):
    """Weighted Gaussian smoothing along the time axis of [B, T, C].

    Mirrors the official nested helper: reflect-pad both the signal and the
    weights by ``w // 2``, depthwise-convolve with the Gaussian kernel, and
    normalise by the smoothed weight sum.  The ``+ eps`` guard is what keeps
    a window whose Tukey weights all collapsed to zero from dividing 0 by 0.
    """
    b, t, c = x.shape
    pad = (kernel.shape[-1] - 1) // 2
    x_t = x.permute(0, 2, 1).contiguous().reshape(b * c, 1, t)
    w_t = weights.permute(0, 2, 1).contiguous().reshape(b * c, 1, t)
    num = torch.conv1d(torch.nn.functional.pad(x_t * w_t, (pad, pad), mode="reflect"), kernel)
    den = torch.conv1d(torch.nn.functional.pad(w_t, (pad, pad), mode="reflect"), kernel)
    out = num / (den + 1e-8)
    return out.view(b, c, t).permute(0, 2, 1).contiguous()  # [B, T, C]


def robust_lowess_like(x, frac=0.15, iters=2, eps=1e-8):
    """Replay of ``robust_lowess_like`` from the pinned granite-tsfm source.

    Gaussian weighted smoothing with ``iters`` rounds of Tukey-bisquare
    reweighting; medians are computed via :func:`median_along_dim`.
    """
    t = x.shape[1]
    w = max(5, int(round(frac * t)))
    if w % 2 == 0:
        w += 1
    w = min(w, t if t % 2 == 1 else t - 1)
    kernel = gauss_kernel1d(w, x.device, x.dtype)

    trend = gauss_conv(x, torch.ones_like(x), kernel)
    trend = trend - trend.mean(dim=1, keepdim=True) + x.mean(dim=1, keepdim=True)

    for _ in range(iters):
        resid = x - trend
        resid_med = median_along_dim(resid, dim=1)
        resid_c = resid - resid_med
        mad = median_along_dim(torch.abs(resid_c), dim=1) + eps
        u = resid_c / (6.0 * mad)
        wts = (1.0 - torch.clamp(u ** 2, 0.0, 1.0)) ** 2
        trend = gauss_conv(x, wts, kernel)
        trend = trend - trend.mean(dim=1, keepdim=True) + x.mean(dim=1, keepdim=True)

    residual = x - trend
    return trend, residual


def combine_quantiles_fast(trend_q, resid_q, eps=1e-8):
    """Replay of ``TinyTimeMixerForDecomposedPrediction.combine_quantiles_fast``.

    Variance-style merge: combine the medians, rebuild the widths around
    them via sqrt-of-squares, and force the median width to zero.
    """
    q = trend_q.shape[1]
    k = q // 2
    t50 = trend_q[:, k : k + 1]
    r50 = resid_q[:, k : k + 1]
    point = t50 + r50
    t_width = trend_q - t50
    r_width = resid_q - r50
    mag = torch.sqrt(t_width.square() + r_width.square() + eps)
    sign = torch.sign(t_width + r_width)
    width = sign * mag
    q_idx = torch.arange(q, device=trend_q.device).view(1, q, 1, 1)
    width = torch.where(q_idx == k, torch.zeros_like(width), width)
    return point, point + width


class TTMR3ForecastWrapper(torch.nn.Module):
    """Replay of ``TinyTimeMixerForDecomposedPrediction._forward_decomposed``.

    The official forward cannot be exported as-is: it calls
    ``robust_lowess_like`` (real-valued ``aten.median.dim``, unsupported by
    the ONNX exporter), and its ``return_dict`` plumbing breaks when the
    inner forecasters emit tuples.  This wrapper replays the decomposition
    with only the two official forecasters and the official scaler, keeping
    the trained weights, quantile mathematics and inverse scaling untouched.
    """

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, past_values, past_observed_mask):
        scaled, loc, scale = self.inner.scaler(past_values, past_observed_mask)
        trend_signal, _ = robust_lowess_like(scaled)

        l_res = self.inner.config.residual_context_length
        residual_signal = scaled[:, -l_res:, :] - trend_signal[:, -l_res:, :]
        residual_observed_mask = past_observed_mask[:, -l_res:, :].contiguous()

        trend_out = self.inner.trend_forecaster(
            past_values=scaled,
            past_observed_mask=past_observed_mask,
            return_loss=False,
            return_dict=True,
        )
        resid_out = self.inner.residual_forecaster(
            past_values=residual_signal,
            past_observed_mask=residual_observed_mask,
            return_loss=False,
            return_dict=True,
        )

        point = trend_out.prediction_outputs + resid_out.prediction_outputs
        point = self.inner.scaler.inverse(data=point, loc=loc, scale=scale)

        _, combined_q = combine_quantiles_fast(
            trend_out.quantile_outputs, resid_out.quantile_outputs
        )
        combined_q = self.inner.scaler.inverse(data=combined_q, loc=loc, scale=scale)
        return point, combined_q


class ForecastersOnly(torch.nn.Module):
    """Export surface for the host/device split (``--split``).

    Only the two forecasters are exported; the masked scaler, LOWESS
    decomposition, quantile merge and inverse scaling stay on the host, where
    they run bit-exactly with the official PyTorch code (see the module
    docstring for why the LOWESS stage cannot live in the graph).
    """

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, scaled, residual):
        trend_out = self.inner.trend_forecaster(
            past_values=scaled,
            return_loss=False,
            return_dict=True,
        )
        resid_out = self.inner.residual_forecaster(
            past_values=residual,
            return_loss=False,
            return_dict=True,
        )
        return (
            trend_out.quantile_outputs,
            resid_out.quantile_outputs,
        )


def load_model(model_dir, source_dir):
    """Load the pinned R3 decomposed model in eval mode."""
    if not os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        raise SystemExit(f"model.safetensors not found under {model_dir}")
    if not os.path.isdir(source_dir):
        raise SystemExit(f"granite-tsfm source tree not found: {source_dir}")

    # Keep the pinned source ahead of site-packages so the fixed commit is
    # used deterministically.
    sys.path.insert(0, os.path.abspath(source_dir))
    from tsfm_public.models.tinytimemixer import (  # noqa: E402
        TinyTimeMixerForDecomposedPrediction,
    )

    model = TinyTimeMixerForDecomposedPrediction.from_pretrained(
        model_dir, trust_remote_code=False
    )
    model.eval()
    return model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_dir",
        required=True,
        help="Local snapshot of ibm-granite/granite-timeseries-ttm-r3 "
        "(contains model.safetensors and config.json).",
    )
    parser.add_argument("--output", default="ttm_r3.onnx", help="ONNX output path.")
    parser.add_argument(
        "--source_dir",
        default=DEFAULT_SOURCE,
        help="Path to the pinned granite-tsfm source tree (default: %(default)s).",
    )
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version.")
    parser.add_argument(
        "--split",
        action="store_true",
        help="Export only the two forecasters (host handles scaling/LOWESS/"
        "quantile merge/inverse scaling); see the module docstring.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model = load_model(args.model_dir, args.source_dir)

    context_length = model.config.context_length
    prediction_length = model.config.prediction_length
    num_channels = model.config.num_input_channels
    if (context_length, prediction_length, num_channels) != (512, 30, 1):
        raise SystemExit(
            "unexpected official config: context_length=%s prediction_length=%s "
            "num_input_channels=%s" % (context_length, prediction_length, num_channels)
        )

    l_res = model.config.residual_context_length
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    if args.split:
        sample_inputs = (
            torch.zeros(1, context_length, num_channels, dtype=torch.float32),
            torch.zeros(1, l_res, num_channels, dtype=torch.float32),
        )
        wrapper = ForecastersOnly(model).eval()
        in_names = ["scaled", "residual"]
        out_names = ["trend_quantile", "resid_quantile"]
    else:
        sample_inputs = (
            torch.zeros(1, context_length, num_channels, dtype=torch.float32),
            torch.ones(1, context_length, num_channels, dtype=torch.float32),
        )
        wrapper = TTMR3ForecastWrapper(model).eval()
        in_names = ["past_values", "past_observed_mask"]
        out_names = ["prediction_outputs", "quantile_outputs"]

    with torch.no_grad():
        _ = wrapper(*sample_inputs)

    torch.onnx.export(
        wrapper,
        sample_inputs,
        args.output,
        input_names=in_names,
        output_names=out_names,
        opset_version=args.opset,
        dynamic_axes=None,
        dynamo=True,
        # The exporter's graph-optimisation pass treats ``x + 1e-8`` on a
        # float32 tensor as an identity add (1e-8 is below float32 eps) and
        # silently deletes it.  That invalidates this model: the LOWESS
        # denominator ``num / (den + eps)``, the MAD scale and the quantile
        # width term rely on those epsilons.  Without them a window whose
        # Tukey weights all collapse to zero divides 0 by 0 and produces NaN
        # forecasts for perfectly valid input.  Keep the graph faithful to
        # the official eager semantics.
        optimize=False,
    )
    import onnx  # noqa: E402

    # The dynamo exporter spills weights into ``<output>.data``.  Embed them so
    # the graph is a single self-contained file: TPU-MLIR and the download
    # scripts only handle ``.onnx``, and a stray side-car is easy to lose.
    onnx_model = onnx.load(args.output)
    external_file = args.output + ".data"
    if os.path.isfile(external_file):
        os.remove(external_file)
    onnx.save_model(onnx_model, args.output)
    print(f"exported ONNX to {args.output}")

    onnx.checker.check_model(onnx.load(args.output))
    print("onnx checker: ok")


if __name__ == "__main__":
    main()
