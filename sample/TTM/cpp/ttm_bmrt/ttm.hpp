//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//
#ifndef TTM_HPP_
#define TTM_HPP_

#include <string>
#include <vector>

#include "bm_wrapper.hpp"

/**
 * TTM R3 (TinyTimeMixer, granite-timeseries-ttm-r3) on BMRuntime.
 *
 * The deployed BModel is the forecasters-only split graph: the inputs are
 * the host-preprocessed scaled-space tensors (see
 * tools/gen_test_inputs.py --split) and the outputs are the two raw
 * forecaster quantile tensors.  Scaling, LOWESS decomposition, quantile
 * merging and inverse scaling run on the host with the official PyTorch
 * code (tools/ttm_host_prepost.py); the point forecasts are exactly the
 * quantile median row (index 4).
 */
class TTM {
 public:
  static const int kContextLength = 512;
  static const int kResidualLength = 90;
  static const int kPredictionLength = 30;
  static const int kQuantileNum = 9;

  TTM(const std::string& bmodel_file, int dev_id = 0);
  ~TTM();

  /**
   * @brief Forecast one window.
   * @param scaled       512 host-scaled context points
   * @param residual     90 host-computed residual points
   * @param trend_q      output [9 * 30], trend forecaster quantiles
   * @param resid_q      output [9 * 30], residual forecaster quantiles
   * @return 0 on success, -1 otherwise
   */
  int forecast(const std::vector<float>& scaled,
               const std::vector<float>& residual,
               std::vector<float>& trend_q,
               std::vector<float>& resid_q);

 private:
  int check_network();
  void release();

  bm_handle_t handle_ = NULL;
  void* bmrt_ = NULL;
  const bm_net_info_t* net_info_ = NULL;
  std::vector<std::string> network_names_;
  std::string net_name_;

  bm_tensor_t input_tensors_[2];
  bm_tensor_t output_tensors_[2];
  bool tensors_ready_ = false;
  int scaled_index_ = -1;
  int residual_index_ = -1;
  int trend_index_ = -1;
  int resid_index_ = -1;
};

#endif  // TTM_HPP_
