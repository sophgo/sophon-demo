//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <stdexcept>
#include <string>
#include <type_traits>

namespace refine {
// Negative values are reserved for failures. Integer entry points can also
// return a frame count, a token count or zero at end of stream.
enum RefineStatus {
  kOk = 0,
  // Caller-side errors precede access to any user-provided tensor.
  kErrInvalidArg = -1,
  // Distinguish SDK setup from device access and per-handle binding.
  kErrEnv = -2,
  kErrDevice = -3,
  kErrAffinity = -4,
  // A graph mismatch can occur even when BMRT accepts the model file.
  kErrModel = -5,
  // Includes host descriptors, device storage and CPU mappings.
  kErrAlloc = -6,
  // Separate compressed input errors from post-decode VPP operations.
  kErrDecode = -7,
  kErrVpp = -8,
  // Includes tensor transfers and synchronization after a launch.
  kErrInfer = -9,
  // Reserved for context creation and unclassified native exceptions.
  kErrRuntime = -10,
};

// Each Python thread can inspect its own most recent guarded operation.
// Pointer factories cannot encode a negative result in a valid handle.
inline thread_local RefineStatus status = kOk;
inline thread_local std::string error;

// Keep the operation-specific status separate from the SDK's numeric result.
struct Failure : std::runtime_error {
  RefineStatus code;

  // Copy the diagnostic so temporary graph names survive stack unwinding.
  Failure(RefineStatus code, const std::string& message)
      : std::runtime_error(message), code(code) {}
};

// Run one C entry point. Preserve its success value and clear stale errors.
// On failure expose a negative status or nullptr, depending on return type.
// No exception may unwind through ctypes, including allocation failures
// while copying a diagnostic from a partially initialized worker.
template <class F>
auto Guard(F operation) noexcept -> decltype(operation()) {
  status = kOk;
  error.clear();
  try {
    try {
      return operation();
    } catch (const Failure& e) {
      status = e.code;
      error = e.what();
    } catch (const std::bad_alloc&) {
      status = kErrAlloc;
      error = "Host memory allocation failed";
    } catch (const std::exception& e) {
      status = kErrRuntime;
      error = e.what();
    } catch (...) {
      status = kErrRuntime;
      error = "Unknown native failure";
    }
  } catch (...) {
    status = kErrAlloc;
    error.clear();
  }
  if constexpr (std::is_pointer_v<decltype(operation())>)
    return nullptr;
  else
    return status;
}

// Validate a boolean precondition or runtime result. Propagate name and code
// to Guard on failure. The default covers tensor operations during inference.
inline void Require(bool ok, const std::string& name,
                    RefineStatus code = kErrInfer) {
  if (!ok) throw Failure(code, name);
}
}  // namespace refine
