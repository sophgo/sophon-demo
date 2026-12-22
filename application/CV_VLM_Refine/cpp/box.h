//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#pragma once
#include <algorithm>
#include <cmath>

// Retain one candidate per frame. The highest-scoring box survives NMS.
// cls and reg are planar 80-class scores and 4 x 17 distance logits.
// bound gives a cheap upper score bound at each of side x side locations.
// Update out = [score, class, left, top, right, bottom] in 640px coordinates
// only if a score meets threshold and beats the previous pyramid levels.
// The caller validates all tensor shapes and zeroes out before level one.
inline void SelectBox(const float* cls, const float* reg, const float* bound,
                      int side, float threshold, float* out) {
  int cells = side * side;
  int best = -1;
  for (int i = 0; i < cells; ++i) {
    if (bound[i] < threshold) continue;
    for (int c = 0; c < 80; ++c) {
      float score = cls[c * cells + i];
      if (score >= threshold && score > out[0]) {
        out[0] = score;
        out[1] = c;
        best = i;
      }
    }
  }
  if (best < 0) return;
  // Distribution focal loss (DFL) predicts a discrete distribution for
  // each edge. Subtract the peak before exponentiating to avoid overflow.
  // The expected bin index gives distance in grid cells, not pixels.
  for (int d = 0; d < 4; ++d) {
    auto row = reg + d * 17 * cells + best;
    float maximum = row[0];
    for (int k = 1; k < 17; ++k) maximum = std::max(maximum, row[k * cells]);
    float sum = 0, weighted = 0;
    for (int k = 0; k < 17; ++k) {
      float v = std::exp(row[k * cells] - maximum);
      sum += v;
      weighted += k * v;
    }
    // Left/top subtract distance from the cell center. Right/bottom add
    // it. Scale by this pyramid level's stride and clip at the image edge.
    float center = (d % 2 ? best / side : best % side) + 0.5f;
    out[d + 2] = std::clamp(
        (center + (d < 2 ? -1 : 1) * weighted / sum) * 640 / side, 0.f, 640.f);
  }
}
