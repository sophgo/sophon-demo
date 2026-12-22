//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

// Minimal zero-header C ABI declarations for official cv84x6-gguf-jit v1.0.0
// .deb libraries, verified byte-for-byte against upstream ggml-org/llama.cpp
// v1.2.0 (commit 7b923e60).
// Target libraries in /opt/sophon/cv84x6-llama-cpp/lib/:
//   libggml-base.so.1.3.0, libggml.so.1.3.0, libllama.so.1.2.0,
//   libmtmd.so.1.2.0.

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- GGML / GGUF minimal ABI ----

struct ggml_tensor;
struct ggml_context;
struct gguf_context;
struct ggml_backend_device;
struct ggml_backend_buffer_type;

typedef struct ggml_backend_device* ggml_backend_dev_t;
typedef struct ggml_backend_buffer_type* ggml_backend_buffer_type_t;

enum ggml_type {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q4_1 = 3,
  GGML_TYPE_Q5_0 = 6,
  GGML_TYPE_Q5_1 = 7,
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q8_1 = 9,
  GGML_TYPE_Q2_K = 10,
  GGML_TYPE_Q3_K = 11,
  GGML_TYPE_Q4_K = 12,
  GGML_TYPE_Q5_K = 13,
  GGML_TYPE_Q6_K = 14,
  GGML_TYPE_Q8_K = 15,
  GGML_TYPE_IQ2_XXS = 16,
  GGML_TYPE_IQ2_XS = 17,
  GGML_TYPE_IQ3_XXS = 18,
  GGML_TYPE_IQ1_S = 19,
  GGML_TYPE_IQ4_NL = 20,
  GGML_TYPE_IQ3_S = 21,
  GGML_TYPE_IQ2_S = 22,
  GGML_TYPE_IQ4_XS = 23,
  GGML_TYPE_I8 = 24,
  GGML_TYPE_I16 = 25,
  GGML_TYPE_I32 = 26,
  GGML_TYPE_I64 = 27,
  GGML_TYPE_F64 = 28,
  GGML_TYPE_IQ1_M = 29,
  GGML_TYPE_BF16 = 30,
  GGML_TYPE_TQ1_0 = 34,
  GGML_TYPE_TQ2_0 = 35,
  GGML_TYPE_MXFP4 = 39,
  GGML_TYPE_NVFP4 = 40,
  GGML_TYPE_Q1_0 = 41,
  GGML_TYPE_Q2_0 = 42,
  GGML_TYPE_F8_E4M3 = 43,
  GGML_TYPE_PTQ1_0 = 143,
};

enum ggml_log_level {
  GGML_LOG_LEVEL_NONE = 0,
  GGML_LOG_LEVEL_DEBUG = 1,
  GGML_LOG_LEVEL_INFO = 2,
  GGML_LOG_LEVEL_WARN = 3,
  GGML_LOG_LEVEL_ERROR = 4,
  GGML_LOG_LEVEL_CONT = 5,
};

typedef void (*ggml_log_callback)(enum ggml_log_level level, const char* text,
                                  void* user_data);
typedef bool (*ggml_backend_sched_eval_callback)(struct ggml_tensor* t,
                                                 bool ask, void* user_data);
typedef bool (*ggml_abort_callback)(void* data);
typedef void (*ggml_to_float_t)(const void* x, float* y, int64_t k);
typedef void (*ggml_from_float_t)(const float* x, void* y, int64_t k);

struct ggml_type_traits {
  const char* type_name;
  int64_t blck_size;
  int64_t blck_size_interleave;
  size_t type_size;
  bool is_quantized;
  ggml_to_float_t to_float;
  ggml_from_float_t from_float_ref;
};

struct gguf_init_params {
  bool no_alloc;
  struct ggml_context** ctx;
};

// ---- libllama minimal ABI ----

struct llama_vocab;
struct llama_model;
struct llama_context;
struct llama_sampler;
struct llama_memory_i;
struct llama_batch_ext;
struct llama_model_kv_override;
struct llama_model_tensor_buft_override;

typedef struct llama_memory_i* llama_memory_t;
typedef int32_t llama_pos;
typedef int32_t llama_token;
typedef int32_t llama_seq_id;
typedef uint32_t llama_state_seq_flags;

#define LLAMA_TOKEN_NULL (-1)
#define LLAMA_STATE_SEQ_FLAGS_NONE 0u
#define LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY 1u
#define LLAMA_STATE_SEQ_FLAGS_ON_DEVICE 2u

enum llama_rope_scaling_type {
  LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED = -1,
  LLAMA_ROPE_SCALING_TYPE_NONE = 0,
  LLAMA_ROPE_SCALING_TYPE_LINEAR = 1,
  LLAMA_ROPE_SCALING_TYPE_YARN = 2,
  LLAMA_ROPE_SCALING_TYPE_LONGROPE = 3,
  LLAMA_ROPE_SCALING_TYPE_MAX_VALUE = 3,
};

enum llama_pooling_type {
  LLAMA_POOLING_TYPE_UNSPECIFIED = -1,
  LLAMA_POOLING_TYPE_NONE = 0,
  LLAMA_POOLING_TYPE_MEAN = 1,
  LLAMA_POOLING_TYPE_CLS = 2,
  LLAMA_POOLING_TYPE_LAST = 3,
  LLAMA_POOLING_TYPE_RANK = 4,
};

enum llama_attention_type {
  LLAMA_ATTENTION_TYPE_UNSPECIFIED = -1,
  LLAMA_ATTENTION_TYPE_CAUSAL = 0,
  LLAMA_ATTENTION_TYPE_NON_CAUSAL = 1,
};

enum llama_flash_attn_type {
  LLAMA_FLASH_ATTN_TYPE_AUTO = -1,
  LLAMA_FLASH_ATTN_TYPE_DISABLED = 0,
  LLAMA_FLASH_ATTN_TYPE_ENABLED = 1,
};

enum llama_split_mode {
  LLAMA_SPLIT_MODE_NONE = 0,
  LLAMA_SPLIT_MODE_LAYER = 1,
  LLAMA_SPLIT_MODE_ROW = 2,
  LLAMA_SPLIT_MODE_TENSOR = 3,
};

enum llama_load_mode {
  LLAMA_LOAD_MODE_AUTO = -1,
  LLAMA_LOAD_MODE_NONE = 0,
  LLAMA_LOAD_MODE_MMAP = 1,
  LLAMA_LOAD_MODE_MLOCK = 2,
  LLAMA_LOAD_MODE_MMAP_MLOCK = 3,
  LLAMA_LOAD_MODE_DIRECT_IO = 4,
};

enum llama_lazy_mode {
  LLAMA_LAZY_MODE_OFF = 0,
  LLAMA_LAZY_MODE_AUTO = 1,
  LLAMA_LAZY_MODE_ON = 2,
};

enum llama_context_type {
  LLAMA_CONTEXT_TYPE_DEFAULT = 0,
  LLAMA_CONTEXT_TYPE_MTP = 1,
};

enum llama_process_type {
  LLAMA_PROCESS_TYPE_ENCODE = 0,
  LLAMA_PROCESS_TYPE_DECODE = 1,
};

typedef bool (*llama_progress_callback)(float progress, void* user_data);

typedef struct llama_batch {
  int32_t n_tokens;
  llama_token* token;
  float* embd;
  llama_pos* pos;
  int32_t* n_seq_id;
  llama_seq_id** seq_id;
  int8_t* logits;
} llama_batch;

struct llama_embd {
  const float* data;
  size_t n_rows;
  size_t n_embd;
};

struct llama_model_params {
  ggml_backend_dev_t* devices;
  const struct llama_model_tensor_buft_override* tensor_buft_overrides;
  int32_t n_gpu_layers;
  enum llama_split_mode split_mode;
  enum llama_load_mode load_mode;
  enum llama_lazy_mode lazy_mode;
  int32_t main_gpu;
  const float* tensor_split;
  llama_progress_callback progress_callback;
  void* progress_callback_user_data;
  const struct llama_model_kv_override* kv_overrides;
  bool vocab_only;
  bool check_tensors;
  bool use_extra_bufts;
  bool no_host;
  bool no_alloc;
  bool load_mtp;
};

struct llama_sampler_seq_config {
  llama_seq_id seq_id;
  struct llama_sampler* sampler;
};

struct llama_context_params {
  uint32_t n_ctx;
  uint32_t n_batch;
  uint32_t n_ubatch;
  uint32_t n_seq_max;
  uint32_t n_rs_seq;
  uint32_t n_outputs_max;
  uint32_t n_outputs_max_per_seq;
  int32_t n_threads;
  int32_t n_threads_batch;

  enum llama_context_type ctx_type;
  enum llama_rope_scaling_type rope_scaling_type;
  enum llama_pooling_type pooling_type;
  enum llama_attention_type attention_type;
  enum llama_flash_attn_type flash_attn_type;

  float rope_freq_base;
  float rope_freq_scale;
  float yarn_ext_factor;
  float yarn_attn_factor;
  float yarn_beta_fast;
  float yarn_beta_slow;
  uint32_t yarn_orig_ctx;

  ggml_backend_sched_eval_callback cb_eval;
  void* cb_eval_user_data;

  enum ggml_type type_k;
  enum ggml_type type_v;

  size_t moe_cache_size;
  float moe_cache_cpu_share;

  ggml_abort_callback abort_callback;
  void* abort_callback_data;

  bool embeddings;
  bool offload_kqv;
  bool no_perf;
  bool op_offload;
  bool swa_full;
  bool kv_unified;

  struct llama_sampler_seq_config* samplers;
  size_t n_samplers;

  struct llama_context* ctx_other;
};

// ---- libmtmd minimal ABI ----

struct mtmd_context;
struct mtmd_bitmap;
struct mtmd_image_tokens;
struct mtmd_input_chunk;
struct mtmd_input_chunks;
struct mtmd_batch;

enum mtmd_input_chunk_type {
  MTMD_INPUT_CHUNK_TYPE_TEXT = 0,
  MTMD_INPUT_CHUNK_TYPE_IMAGE = 1,
  MTMD_INPUT_CHUNK_TYPE_AUDIO = 2,
  MTMD_INPUT_CHUNK_TYPE_COUNT = 3,
};

struct mtmd_input_text {
  const char* text;
  size_t text_len;
  bool add_special;
  bool parse_special;
};

typedef bool (*mtmd_progress_callback)(float progress, void* user_data);

struct mtmd_context_params {
  bool use_gpu;
  ggml_backend_dev_t device;
  bool print_timings;
  int n_threads;
  const char* image_marker;
  const char* media_marker;
  enum llama_flash_attn_type flash_attn_type;
  bool warmup;
  int image_min_tokens;
  int image_max_tokens;
  ggml_backend_sched_eval_callback cb_eval;
  void* cb_eval_user_data;
  int32_t batch_max_tokens;
  mtmd_progress_callback progress_callback;
  void* progress_callback_user_data;
};

struct mtmd_decoder_pos {
  uint32_t t;
  uint32_t x;
  uint32_t y;
  uint32_t z;
};

#ifdef __cplusplus
}
#endif
