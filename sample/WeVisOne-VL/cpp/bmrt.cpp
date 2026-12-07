//===----------------------------------------------------------------------===#
//
// Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
//
// SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===#

#include <bmruntime_interface.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

static std::string Format(bm_data_type_t type) {
  switch (type) {
    case BM_FLOAT32: return "float32";
    case BM_FLOAT16: return "float16";
    case BM_INT32: return "int32";
    case BM_BFLOAT16: return "uint16";  // Raw BF16 bits in NumPy.
    default: throw std::invalid_argument("unsupported network I/O dtype");
  }
}

static std::vector<ssize_t> Dimensions(const bm_shape_t& shape) {
  return std::vector<ssize_t>(shape.dims, shape.dims + shape.num_dims);
}

// Keep all networks for one inference pipeline on one BMRT device context.
class Model {
 public:
  Model(const std::string& path, int device) {
    if (bm_dev_request(&handle_, device) != BM_SUCCESS)
      throw std::runtime_error("bm_dev_request failed");
    runtime_ = bmrt_create(handle_);
    if (!runtime_ || !bmrt_load_bmodel(runtime_, path.c_str())) {
      Close();
      throw std::runtime_error("could not load " + path);
    }
  }
  ~Model() { Close(); }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  void Load(const std::string& path) {
    if (!bmrt_load_bmodel(runtime_, path.c_str()))
      throw std::runtime_error("could not load " + path);
  }

  py::list Inputs(const std::string& name) const {
    const auto* net = Network(name);
    py::list result;
    for (int i = 0; i < net->input_num; ++i)
      result.append(py::make_tuple(Dimensions(net->stages[0].input_shapes[i]),
                                   Format(net->input_dtypes[i])));
    return result;
  }

  // Host arrays own their buffers for the entire synchronous BMRT launch.
  py::list Run(const std::string& name, const std::vector<py::array>& arrays) const {
    const auto* net = Network(name);
    if (arrays.size() != static_cast<size_t>(net->input_num))
      throw std::invalid_argument(name + ": wrong input count");
    std::vector<void*> inputs, outputs;
    std::vector<bm_shape_t> output_shapes(net->output_num);
    for (int i = 0; i < net->input_num; ++i) {
      const auto dims = Dimensions(net->stages[0].input_shapes[i]);
      const auto& value = arrays[i];
      if (value.ndim() != static_cast<ssize_t>(dims.size()) ||
          !std::equal(dims.begin(), dims.end(), value.shape()) ||
          !(value.flags() & py::array::c_style) ||
          !value.dtype().is(py::dtype(Format(net->input_dtypes[i]))))
        throw std::invalid_argument(name + ": unexpected shape, dtype or layout at input " +
                                    std::to_string(i));
      inputs.push_back(const_cast<void*>(value.data()));
    }
    py::list result;
    for (int i = 0; i < net->output_num; ++i) {
      py::array value(py::dtype(Format(net->output_dtypes[i])),
                      Dimensions(net->stages[0].output_shapes[i]));
      outputs.push_back(value.mutable_data());
      result.append(value);
    }
    if (net->addr_mode == ADDR_MODE_IO_ALONE)
      throw std::invalid_argument("this target requires basic-address backbone graphs");
    if (!bmrt_launch_data(runtime_, name.c_str(), inputs.data(), net->stages[0].input_shapes,
                          net->input_num, outputs.data(), output_shapes.data(), net->output_num,
                          true))
      throw std::runtime_error("bmrt_launch_data failed for " + name);
    for (int i = 0; i < net->output_num; ++i)
      if (Dimensions(output_shapes[i]) != Dimensions(net->stages[0].output_shapes[i]))
        throw std::runtime_error("output shape changed for " + name);
    return result;
  }

 private:
  const bm_net_info_t* Network(const std::string& name) const {
    const auto* net = bmrt_get_network_info(runtime_, name.c_str());
    if (!net || net->stage_num != 1 || net->is_dynamic)
      throw std::invalid_argument("expected a single-stage static network: " + name);
    return net;
  }
  void Close() {
    if (runtime_) bmrt_destroy(runtime_);
    if (handle_) bm_dev_free(handle_);
  }
  bm_handle_t handle_ = nullptr;
  void* runtime_ = nullptr;
};

PYBIND11_MODULE(wevis_bmrt, module) {
  py::class_<Model>(module, "Model")
      .def(py::init<const std::string&, int>())
      .def("load", &Model::Load)
      .def("inputs", &Model::Inputs)
      .def("run", &Model::Run);
}
