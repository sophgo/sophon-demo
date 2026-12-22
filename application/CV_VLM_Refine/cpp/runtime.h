//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#pragma once
#include <bmlib_runtime.h>
#include <bmruntime_interface.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "status.h"

// Older headers may lack this declaration. Never fall back to an unbound
// handle.
extern "C" bm_status_t bm_set_core_affinity(bm_handle_t, int, int)
    __attribute__((weak));

namespace refine {
inline constexpr char kMemoryHint[] =
    " (32 GB: check NPU/VPP ION partitions or reduce --streams)";

// Read eight queue occupancies in driver order into loads.
// Try /proc/bmtpu{dev_id}/kernel_info first (newer CV84X6 kernels) and fall
// back to /proc/bmtpu/kernel_info.
// Return false if procfs is unavailable or the snapshot is incomplete.
// Callers must ignore any partial array in that case.
inline bool ReadHwqLoads(std::array<int, 8>& loads, int dev_id = 0) {
  const std::string per_dev =
      "/proc/bmtpu" + std::to_string(dev_id) + "/kernel_info";
  FILE* fp = std::fopen(per_dev.c_str(), "r");
  if (!fp) fp = std::fopen("/proc/bmtpu/kernel_info", "r");
  if (!fp) return false;
  char line[256];
  int found = 0;
  while (found < 8 && std::fgets(line, sizeof(line), fp)) {
    const char* p = std::strstr(line, "hwq_load_counters:");
    if (p) {
      int val = 0;
      if (std::sscanf(p + 18, "%d", &val) == 1) {
        loads[static_cast<size_t>(found++)] = val;
      }
    }
  }
  std::fclose(fp);
  return found == 8;
}

// CV84X6 bmtpu.ko assigns HWQs round-robin regardless of load. Step past
// occupied HWQs so concurrent VLM and CV engines do not share a mailbox queue.
// Write a handle for dev_id to out and return the SDK status. If telemetry
// is unavailable or all queues are busy, accept the driver's normal choice.
// The caller owns the returned handle and must still set core affinity.
inline bm_status_t RequestIsolatedDevice(bm_handle_t* out, int dev_id) {
  *out = nullptr;
  std::array<int, 8> probe{};
  if (!ReadHwqLoads(probe, dev_id)) return bm_dev_request(out, dev_id);
  // Opening a temporary handle advances the driver's round-robin cursor.
  // Avoid churning handles when there is no idle queue to discover.
  bool any_free = false;
  for (int v : probe) {
    if (v == 0) {
      any_free = true;
      break;
    }
  }
  if (!any_free) return bm_dev_request(out, dev_id);
  for (int attempt = 0; attempt < 8; ++attempt) {
    std::array<int, 8> before{}, after{};
    if (!ReadHwqLoads(before, dev_id)) return bm_dev_request(out, dev_id);
    bm_handle_t h = nullptr;
    const bm_status_t rc = bm_dev_request(&h, dev_id);
    if (rc != BM_SUCCESS) return rc;
    if (!ReadHwqLoads(after, dev_id)) {
      // Return the live handle if telemetry disappears mid-probe.
      *out = h;
      return BM_SUCCESS;
    }
    // The queue with a rising counter is the likely assignment. This is
    // best effort: other processes may acquire or release handles between
    // snapshots. Limit retries to one rotation and keep the last handle.
    int assigned = -1;
    int max_delta = 0;
    for (int q = 0; q < 8; ++q) {
      const int delta =
          after[static_cast<size_t>(q)] - before[static_cast<size_t>(q)];
      if (delta > max_delta) {
        max_delta = delta;
        assigned = q;
      }
    }
    if ((assigned >= 0 && before[static_cast<size_t>(assigned)] == 0 &&
         after[static_cast<size_t>(assigned)] == 1) ||
        attempt == 7) {
      *out = h;
      return BM_SUCCESS;
    }
    // Release a shared assignment before advancing. Retaining it would
    // inflate the next snapshot and could consume all remaining queues.
    bm_dev_free(h);
  }
  return bm_dev_request(out, dev_id);
}

// Translate an SDK result into a failure with its original numeric status.
// Leave successful calls untouched, including their caller-owned outputs.
inline void Check(bm_status_t result, const std::string& name,
                  RefineStatus code = kErrInfer) {
  if (result != BM_SUCCESS)
    throw Failure(code, name + " status=" + std::to_string(result));
}

// Each worker owns its handle and allocations, including partially initialized
// ones.
struct Runtime {
  bm_handle_t handle = nullptr;
  void* bmrt = nullptr;
  std::vector<bm_device_mem_t> owned;
  // Start empty so cleanup also works after a failed device request.
  Runtime() = default;
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  // Load model on dev_id and bind count consecutive cores from start.
  // Reject the wrong graph count (nets) before exposing any tensor views.
  // Initialization failures retain their individual status through Guard.
  void Open(const char* model, int start, int count, int nets, int dev_id) {
    Require(model && *model && dev_id >= 0, "model path or device ID",
            kErrInvalidArg);
    // Set the upstream packet layout before BMRT creates its context.
    // SDK 2.4 otherwise adds an incompatible field to IO_ALONE packets.
    Require(setenv("BMRT_CORE_FIXED_NEURON", "0", 1) == 0, "setenv", kErrEnv);
    Check(RequestIsolatedDevice(&handle, dev_id), "device", kErrDevice);
    // A queue assignment does not pin physical execution units. Bind
    // before loading the graphs so each model sees its own core range.
    Require(bm_set_core_affinity != nullptr, "SDK lacks core affinity",
            kErrAffinity);
    Check(bm_set_core_affinity(handle, start, count), "core affinity",
          kErrAffinity);
    bmrt = bmrt_create(handle);
    Require(bmrt, "bmrt_create", kErrRuntime);
    bmrt_set_flags(bmrt, BM_RUNTIME_SHARE_MEM);
    Require(bmrt_load_bmodel(bmrt, model),
            std::string("load BModel ") + model + kMemoryHint, kErrModel);
    Require(bmrt_get_network_number(bmrt) == nets, "network count", kErrModel);
    // The largest engine-owned set is CV's input and nine output heads.
    // Reserve before the first device allocation so tracking a successful
    // allocation does not require another host allocation.
    owned.reserve(10);
  }

  // Return a non-owning descriptor for bytes of device storage. Record
  // ownership here, or report kErrAlloc with the SDK result and ION hint.
  // Keep externally allocated tensors separate from runtime-owned IO_ALONE
  // memory.
  bm_device_mem_t Allocate(size_t bytes) {
    bm_device_mem_t m{};
    Check(bm_malloc_device_byte(handle, &m, bytes),
          std::string("allocate tensor") + kMemoryHint, kErrAlloc);
    owned.push_back(m);
    return m;
  }

  // Release tensors while their device handle is still valid. Destroy
  // the graph workspace before finally returning the HWQ to the driver.
  ~Runtime() {
    for (auto m : owned) bm_free_device(handle, m);
    if (bmrt) bmrt_destroy(bmrt);
    if (handle) bm_dev_free(handle);
  }
};
}  // namespace refine
