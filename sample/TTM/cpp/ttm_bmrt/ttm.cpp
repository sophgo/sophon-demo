//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//
#include "ttm.hpp"

#include <cstring>
#include <iostream>

TTM::TTM(const std::string& bmodel_file, int dev_id) {
  if (BM_SUCCESS != bm_dev_request(&handle_, dev_id)) {
    std::cerr << "bm_dev_request failed" << std::endl;
    exit(1);
  }

  bmrt_ = bmrt_create(handle_);
  if (NULL == bmrt_ || !bmrt_load_bmodel(bmrt_, bmodel_file.c_str())) {
    std::cerr << "load bmodel(" << bmodel_file << ") failed" << std::endl;
    exit(1);
  }

  const char** names = NULL;
  int num = bmrt_get_network_number(bmrt_);
  bmrt_get_network_names(bmrt_, &names);
  for (int i = 0; i < num; ++i) {
    network_names_.push_back(names[i]);
  }
  free(names);
  if (network_names_.empty()) {
    std::cerr << "bmodel contains no network" << std::endl;
    exit(1);
  }
  if (num > 1) {
    std::cout << "This bmodel has " << num
              << " networks, only the first one is used." << std::endl;
  }
  net_name_ = network_names_[0];
  net_info_ = bmrt_get_network_info(bmrt_, net_name_.c_str());

  if (0 != check_network()) {
    release();
    exit(1);
  }

  for (int i = 0; i < 2; ++i) {
    bm_shape_t in_shape = net_info_->stages[0].input_shapes[i];
    bm_shape_t out_shape = net_info_->stages[0].output_shapes[i];
    if (!bmrt_tensor(&input_tensors_[i], bmrt_, net_info_->input_dtypes[i],
                     in_shape) ||
        !bmrt_tensor(&output_tensors_[i], bmrt_, net_info_->output_dtypes[i],
                     out_shape)) {
      std::cerr << "allocate device tensor " << i << " failed" << std::endl;
      release();
      exit(1);
    }
  }
  tensors_ready_ = true;
}

TTM::~TTM() { release(); }

void TTM::release() {
  if (tensors_ready_) {
    for (int i = 0; i < 2; ++i) {
      bm_free_device(handle_, input_tensors_[i].device_mem);
      bm_free_device(handle_, output_tensors_[i].device_mem);
    }
    tensors_ready_ = false;
  }
  if (bmrt_ != NULL) {
    bmrt_destroy(bmrt_);
    bmrt_ = NULL;
  }
  if (handle_ != NULL) {
    bm_dev_free(handle_);
    handle_ = NULL;
  }
}

int TTM::check_network() {
  if (NULL == net_info_) {
    std::cerr << "get network info failed" << std::endl;
    return -1;
  }
  if (net_info_->input_num != 2 || net_info_->output_num != 2) {
    std::cerr << "unexpected IO count: " << net_info_->input_num << " in, "
              << net_info_->output_num << " out" << std::endl;
    return -1;
  }

  // The two graph inputs are the host-scaled context [1,512,1] and the
  // residual tail [1,90,1].  Identify them by shape rather than by graph
  // order, so the sample stays correct if the compiler reorders the inputs.
  scaled_index_ = residual_index_ = -1;
  for (int i = 0; i < 2; ++i) {
    const bm_shape_t& shape = net_info_->stages[0].input_shapes[i];
    bool ok =
        shape.num_dims == 3 && shape.dims[0] == 1 && shape.dims[2] == 1 &&
        ((shape.dims[1] == kContextLength) || (shape.dims[1] == kResidualLength));
    if (!ok) {
      std::cerr << "unexpected input " << i << " shape, expect [1,512,1] or "
                << "[1,90,1]" << std::endl;
      return -1;
    }
    if (shape.dims[1] == kContextLength) {
      if (scaled_index_ >= 0) {
        std::cerr << "duplicated [1,512,1] input" << std::endl;
        return -1;
      }
      scaled_index_ = i;
    } else {
      if (residual_index_ >= 0) {
        std::cerr << "duplicated [1,90,1] input" << std::endl;
        return -1;
      }
      residual_index_ = i;
    }
    if (net_info_->input_dtypes[i] != BM_FLOAT32) {
      std::cerr << "input " << i
                << " is not float32; this sample keeps float IO for all "
                   "precisions" << std::endl;
      return -1;
    }
  }
  if (scaled_index_ < 0 || residual_index_ < 0) {
    std::cerr << "cannot identify the scaled [1,512,1] and residual [1,90,1] "
                 "inputs" << std::endl;
    return -1;
  }

  // Identify the two quantile outputs by element count; TPU-MLIR suffixes
  // the tensor name with the producing op, so names are not part of the
  // contract.  Both outputs are [1,9,30,1]; graph order is trend first.
  int quantile_elems = kQuantileNum * kPredictionLength;
  trend_index_ = resid_index_ = -1;
  for (int i = 0; i < 2; ++i) {
    const bm_shape_t& shape = net_info_->stages[0].output_shapes[i];
    int elems = 1;
    for (int d = 0; d < shape.num_dims; ++d) {
      elems *= shape.dims[d];
    }
    if (elems == quantile_elems) {
      if (trend_index_ < 0) {
        trend_index_ = i;
      } else {
        resid_index_ = i;
      }
    }
    if (net_info_->output_dtypes[i] != BM_FLOAT32) {
      std::cerr << "output " << i << " is not float32" << std::endl;
      return -1;
    }
  }
  if (trend_index_ < 0 || resid_index_ < 0) {
    std::cerr << "cannot identify the two quantile outputs" << std::endl;
    return -1;
  }
  return 0;
}

int TTM::forecast(const std::vector<float>& scaled,
                  const std::vector<float>& residual,
                  std::vector<float>& trend_q,
                  std::vector<float>& resid_q) {
  if ((int)scaled.size() != kContextLength) {
    std::cerr << "expected " << kContextLength << " scaled points, got "
              << scaled.size() << std::endl;
    return -1;
  }
  if ((int)residual.size() != kResidualLength) {
    std::cerr << "expected " << kResidualLength << " residual points, got "
              << residual.size() << std::endl;
    return -1;
  }

  bm_status_t status = bm_memcpy_s2d(handle_,
                                     input_tensors_[scaled_index_].device_mem,
                                     (void*)scaled.data());
  if (BM_SUCCESS == status) {
    status = bm_memcpy_s2d(handle_,
                           input_tensors_[residual_index_].device_mem,
                           (void*)residual.data());
  }
  if (BM_SUCCESS != status) {
    std::cerr << "copy input to device failed" << std::endl;
    return -1;
  }

  if (!bmrt_launch_tensor(bmrt_, net_name_.c_str(), input_tensors_, 2,
                          output_tensors_, 2)) {
    std::cerr << "launch " << net_name_ << " failed" << std::endl;
    return -1;
  }
  if (BM_SUCCESS != bm_thread_sync(handle_)) {
    std::cerr << "sync failed" << std::endl;
    return -1;
  }

  trend_q.resize(kQuantileNum * kPredictionLength);
  resid_q.resize(kQuantileNum * kPredictionLength);
  status = bm_memcpy_d2s(handle_, trend_q.data(),
                         output_tensors_[trend_index_].device_mem);
  if (BM_SUCCESS == status) {
    status = bm_memcpy_d2s(handle_, resid_q.data(),
                           output_tensors_[resid_index_].device_mem);
  }
  if (BM_SUCCESS != status) {
    std::cerr << "copy output from device failed" << std::endl;
    return -1;
  }
  return 0;
}
