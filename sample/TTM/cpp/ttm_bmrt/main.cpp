//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//
#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "npy.hpp"
#include "ttm.hpp"

using std::string;
using std::vector;

namespace {

const int kWarmupLoops = 5;

double now_ms() {
  using namespace std::chrono;
  return duration_cast<duration<double, std::milli>>(
             steady_clock::now().time_since_epoch())
      .count();
}

void usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --bmodel=<path>      bmodel file (default: "
               "../../models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel)\n"
            << "  --input=<path>       a <tag>_scaled.npy window (with its "
               "<tag>_residual.npy pair) or a directory of split windows "
               "(default: ../../datasets/test)\n"
            << "  --dev_id=<id>        TPU device id (default: 0)\n"
            << "  --output_dir=<path>  output directory (default: ./results)\n";
}

// One split window = <tag>_scaled.npy + <tag>_residual.npy, as written by
// tools/gen_test_inputs.py --split.
bool read_split_window(const string& scaled_path, vector<float>& scaled,
                       vector<float>& residual) {
  string residual_path =
      scaled_path.substr(0, scaled_path.size() - strlen("_scaled.npy")) +
      "_residual.npy";

  npy::npy_data<float> s = npy::read_npy<float>(scaled_path);
  scaled = s.data;
  npy::npy_data<float> r = npy::read_npy<float>(residual_path);
  residual = r.data;

  if ((int)scaled.size() != TTM::kContextLength) {
    std::cerr << scaled_path << ": expected " << TTM::kContextLength
              << " scaled points, got " << scaled.size() << std::endl;
    return false;
  }
  if ((int)residual.size() != TTM::kResidualLength) {
    std::cerr << residual_path << ": expected " << TTM::kResidualLength
              << " residual points, got " << residual.size() << std::endl;
    return false;
  }
  for (size_t i = 0; i < scaled.size(); ++i) {
    if (!std::isfinite(scaled[i])) {
      std::cerr << scaled_path << ": input contains NaN or Inf" << std::endl;
      return false;
    }
  }
  for (size_t i = 0; i < residual.size(); ++i) {
    if (!std::isfinite(residual[i])) {
      std::cerr << residual_path << ": input contains NaN or Inf" << std::endl;
      return false;
    }
  }
  return true;
}

string window_name(const string& scaled_path) {
  string base = scaled_path;
  size_t slash = base.find_last_of('/');
  base = slash == string::npos ? base : base.substr(slash + 1);
  return base.substr(0, base.size() - strlen("_scaled.npy"));
}

void save_npy(const string& path, const vector<float>& data,
              const vector<unsigned long>& shape) {
  npy::npy_data_ptr<float> out;
  out.data_ptr = data.data();
  out.shape = shape;
  out.fortran_order = false;
  npy::write_npy(path, out);
}

}  // namespace

int run(int argc, char* argv[]) {
  string bmodel = "../../models/CV186X/ttm_r3_cv186x_fp32_1b.bmodel";
  string input = "../../datasets/test";
  string output_dir = "./results";
  int dev_id = 0;

  for (int i = 1; i < argc; ++i) {
    // Accept both `--key=value` (the convention in the other samples) and
    // `--key value`.
    string key = argv[i];
    string value;
    bool inline_value = false;
    size_t eq = key.find('=');
    if (eq != string::npos) {
      value = key.substr(eq + 1);
      key = key.substr(0, eq);
      inline_value = true;
    }
    if (key == "-h" || key == "--help") {
      usage(argv[0]);
      return 0;
    }
    if (!inline_value) {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << key << std::endl;
        return 1;
      }
      value = argv[++i];
    }
    if (key == "--bmodel") {
      bmodel = value;
    } else if (key == "--input") {
      input = value;
    } else if (key == "--dev_id") {
      try {
        size_t used = 0;
        dev_id = std::stoi(value, &used);
        if (used != value.size()) throw std::invalid_argument(value);
      } catch (const std::exception&) {
        std::cerr << "invalid value for --dev_id: " << value << std::endl;
        return 1;
      }
    } else if (key == "--output_dir") {
      output_dir = value;
    } else {
      std::cerr << "unknown option " << key << std::endl;
      return 1;
    }
  }

  struct stat info;
  if (stat(bmodel.c_str(), &info) != 0) {
    std::cerr << "Cannot find valid model file: " << bmodel << std::endl;
    return 1;
  }
  if (stat(input.c_str(), &info) != 0) {
    std::cerr << "Cannot find input path: " << input << std::endl;
    return 1;
  }

  vector<string> files;
  if (info.st_mode & S_IFDIR) {
    DIR* dir = opendir(input.c_str());
    if (NULL == dir) {
      std::cerr << "open " << input << " failed" << std::endl;
      return 1;
    }
    struct dirent* ent;
    while ((ent = readdir(dir)) != NULL) {
      string name = ent->d_name;
      if (name.size() > 11 &&
          name.compare(name.size() - 11, 11, "_scaled.npy") == 0) {
        files.push_back(input + "/" + name);
      }
    }
    closedir(dir);
  } else {
    if (input.size() <= 11 ||
        input.compare(input.size() - 11, 11, "_scaled.npy") != 0) {
      std::cerr << "single-window input must be a *_scaled.npy pair from "
                   "tools/gen_test_inputs.py --split" << std::endl;
      return 1;
    }
    files.push_back(input);
  }
  if (files.empty()) {
    std::cerr << "no *_scaled.npy input found under " << input << std::endl;
    return 1;
  }
  std::sort(files.begin(), files.end());

  if (0 != mkdir(output_dir.c_str(), 0755) && errno != EEXIST) {
    std::cerr << "create " << output_dir << " failed" << std::endl;
    return 1;
  }

  TTM ttm(bmodel, dev_id);

  // Warm-up, excluded from the timing summary like the Python sample.
  vector<float> warm_s, warm_r, warm_tq, warm_rq;
  if (!read_split_window(files[0], warm_s, warm_r)) {
    return 1;
  }
  for (int i = 0; i < kWarmupLoops; ++i) {
    if (0 != ttm.forecast(warm_s, warm_r, warm_tq, warm_rq)) {
      return 1;
    }
  }

  double preprocess_time = 0.0, inference_time = 0.0, postprocess_time = 0.0;
  double total_start = now_ms();
  for (size_t i = 0; i < files.size(); ++i) {
    vector<float> scaled, residual, trend_q, resid_q;

    double t0 = now_ms();
    if (!read_split_window(files[i], scaled, residual)) {
      return 1;
    }
    preprocess_time += now_ms() - t0;

    t0 = now_ms();
    if (0 != ttm.forecast(scaled, residual, trend_q, resid_q)) {
      return 1;
    }
    inference_time += now_ms() - t0;

    t0 = now_ms();
    string name = window_name(files[i]);
    save_npy(output_dir + "/" + name + "_trend_quantile.npy", trend_q,
             {9, 30, 1});
    save_npy(output_dir + "/" + name + "_resid_quantile.npy", resid_q,
             {9, 30, 1});
    postprocess_time += now_ms() - t0;

    std::cout << "[INFO]: " << name
              << " -> trend_quantile [9,30,1] resid_quantile [9,30,1]"
              << std::endl;
  }
  double wall = now_ms() - total_start;
  double loops = static_cast<double>(files.size());

  std::cout << "############################" << std::endl;
  std::cout << "SUMMARY: TTM R3 forecast (split graph)" << std::endl;
  std::cout << "############################" << std::endl;
  std::cout << std::fixed << std::setprecision(3)
            << "[ TTM preprocess_time]  loops: " << std::setw(4) << files.size()
            << " avg: " << preprocess_time / loops << " ms" << std::endl
            << "[ TTM  inference_time]  loops: " << std::setw(4) << files.size()
            << " avg: " << inference_time / loops << " ms" << std::endl
            << "[TTM postprocess_time]  loops: " << std::setw(4) << files.size()
            << " avg: " << postprocess_time / loops << " ms" << std::endl
            << "[        TTM   total  ]  loops: " << std::setw(4) << files.size()
            << " avg: " << wall / loops << " ms" << std::endl
            << "[        TTM    speed  ]  windows/s: " << loops / wall * 1000.0
            << std::endl;
  std::cout << "all done." << std::endl;
  return 0;
}

int main(int argc, char* argv[]) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  }
}
