//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

// Direct C++ dlopen/dlsym VLM engine for official cv84x6-gguf-jit v1.0.0 .deb
// libraries (libggml-base + libggml + libllama + libmtmd + libggml-cv84x6).
// Zero .deb header dependency and zero Sophon SDK header dependency.

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "llamacpp_direct_abi.h"
#include "status.h"

using refine::Failure;
using refine::Guard;
using refine::kErrAlloc;
using refine::kErrEnv;
using refine::kErrInfer;
using refine::kErrInvalidArg;
using refine::kErrModel;
using refine::kErrRuntime;
using refine::Require;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kImageSize = 448;
constexpr size_t kImageRgbBytes =
    static_cast<size_t>(kImageSize) * kImageSize * 3;
constexpr const char* kDefaultLibDir = "/opt/sophon/cv84x6-llama-cpp/lib";
constexpr const char* kCanonicalMarker = "<__media__>";

double MillisecondsSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string RTrimAscii(const char* text) {
  std::string out(text);
  while (!out.empty()) {
    const char c = out.back();
    if (c == '\n' || c == '\r' || c == ' ' || c == '\t') {
      out.pop_back();
    } else {
      break;
    }
  }
  return out;
}

std::string ReplaceAll(std::string s, const std::string& from,
                       const std::string& to) {
  if (from.empty() || from == to) return s;
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
  return s;
}

struct DirectApi {
  void* h_ggml_base = nullptr;
  void* h_ggml = nullptr;
  void* h_llama = nullptr;
  void* h_mtmd = nullptr;

  // libggml-base (Path 2B)
  const struct ggml_type_traits* (*ggml_get_type_traits)(enum ggml_type) =
      nullptr;
  size_t (*ggml_row_size)(enum ggml_type, int64_t) = nullptr;
  const char* (*ggml_type_name)(enum ggml_type) = nullptr;
  struct gguf_context* (*gguf_init_from_file)(
      const char*, struct gguf_init_params) = nullptr;
  void (*gguf_free)(struct gguf_context*) = nullptr;
  size_t (*gguf_get_data_offset)(const struct gguf_context*) = nullptr;
  int64_t (*gguf_find_tensor)(const struct gguf_context*,
                              const char*) = nullptr;
  size_t (*gguf_get_tensor_offset)(const struct gguf_context*,
                                   int64_t) = nullptr;
  const int64_t* (*gguf_get_tensor_ne)(const struct gguf_context*,
                                       int64_t) = nullptr;
  enum ggml_type (*gguf_get_tensor_type)(const struct gguf_context*,
                                         int64_t) = nullptr;

  // libggml
  void (*ggml_backend_load_all_from_path)(const char*) = nullptr;
  void* (*ggml_backend_load)(const char*) = nullptr;

  // libllama
  void (*llama_backend_init)(void) = nullptr;
  void (*llama_backend_free)(void) = nullptr;
  struct llama_model_params (*llama_model_default_params)(void) = nullptr;
  struct llama_context_params (*llama_context_default_params)(void) = nullptr;
  struct llama_model* (*llama_model_load_from_file)(
      const char*, struct llama_model_params) = nullptr;
  void (*llama_model_free)(struct llama_model*) = nullptr;
  const struct llama_vocab* (*llama_model_get_vocab)(
      const struct llama_model*) = nullptr;
  int32_t (*llama_model_n_embd_inp)(const struct llama_model*) = nullptr;
  struct llama_context* (*llama_init_from_model)(
      struct llama_model*, struct llama_context_params) = nullptr;
  void (*llama_free)(struct llama_context*) = nullptr;
  llama_memory_t (*llama_get_memory)(const struct llama_context*) = nullptr;
  void (*llama_memory_clear)(llama_memory_t, bool) = nullptr;
  llama_pos (*llama_memory_seq_pos_max)(llama_memory_t, llama_seq_id) = nullptr;
  size_t (*llama_state_seq_get_size_ext)(struct llama_context*, llama_seq_id,
                                         llama_state_seq_flags) = nullptr;
  size_t (*llama_state_seq_get_data_ext)(struct llama_context*, uint8_t*,
                                         size_t, llama_seq_id,
                                         llama_state_seq_flags) = nullptr;
  size_t (*llama_state_seq_set_data_ext)(struct llama_context*, const uint8_t*,
                                         size_t, llama_seq_id,
                                         llama_state_seq_flags) = nullptr;
  int32_t (*llama_tokenize)(const struct llama_vocab*, const char*, int32_t,
                            llama_token*, int32_t, bool, bool) = nullptr;
  int32_t (*llama_decode)(struct llama_context*, struct llama_batch) = nullptr;
  float* (*llama_get_logits_ith)(struct llama_context*, int32_t) = nullptr;

  // libllama Path 2A
  struct llama_batch_ext* (*llama_batch_ext_init)(struct llama_context*) =
      nullptr;
  void (*llama_batch_ext_free)(struct llama_batch_ext*) = nullptr;
  void (*llama_batch_ext_clear)(struct llama_batch_ext*) = nullptr;
  int32_t (*llama_batch_ext_add_token)(struct llama_batch_ext*, llama_seq_id,
                                       llama_token) = nullptr;
  int32_t (*llama_batch_ext_add_embd)(struct llama_batch_ext*, llama_seq_id,
                                      struct llama_embd) = nullptr;
  bool (*llama_batch_ext_set_pos)(struct llama_batch_ext*, int32_t,
                                  const llama_pos*) = nullptr;
  bool (*llama_batch_ext_set_output_logits)(struct llama_batch_ext*, int32_t,
                                            bool) = nullptr;
  int32_t (*llama_process)(struct llama_context*, enum llama_process_type,
                           struct llama_batch_ext*) = nullptr;

  // libmtmd
  struct mtmd_context_params (*mtmd_context_params_default)(void) = nullptr;
  const char* (*mtmd_default_marker)(void) = nullptr;
  struct mtmd_context* (*mtmd_init_from_file)(
      const char*, const struct llama_model*,
      struct mtmd_context_params) = nullptr;
  void (*mtmd_free)(struct mtmd_context*) = nullptr;
  bool (*mtmd_decode_use_mrope)(const struct mtmd_context*) = nullptr;
  struct mtmd_bitmap* (*mtmd_bitmap_init)(uint32_t, uint32_t,
                                          const unsigned char*) = nullptr;
  void (*mtmd_bitmap_free)(struct mtmd_bitmap*) = nullptr;
  struct mtmd_input_chunks* (*mtmd_input_chunks_init)(void) = nullptr;
  size_t (*mtmd_input_chunks_size)(const struct mtmd_input_chunks*) = nullptr;
  const struct mtmd_input_chunk* (*mtmd_input_chunks_get)(
      const struct mtmd_input_chunks*, size_t) = nullptr;
  void (*mtmd_input_chunks_free)(struct mtmd_input_chunks*) = nullptr;
  enum mtmd_input_chunk_type (*mtmd_input_chunk_get_type)(
      const struct mtmd_input_chunk*) = nullptr;
  const llama_token* (*mtmd_input_chunk_get_tokens_text)(
      const struct mtmd_input_chunk*, size_t*) = nullptr;
  const struct mtmd_image_tokens* (*mtmd_input_chunk_get_tokens_image)(
      const struct mtmd_input_chunk*) = nullptr;
  size_t (*mtmd_input_chunk_get_n_tokens)(const struct mtmd_input_chunk*) =
      nullptr;
  llama_pos (*mtmd_input_chunk_get_n_pos)(const struct mtmd_input_chunk*) =
      nullptr;
  struct mtmd_decoder_pos (*mtmd_image_tokens_get_decoder_pos)(
      const struct mtmd_image_tokens*, llama_pos, size_t) = nullptr;
  int32_t (*mtmd_tokenize)(const struct mtmd_context*,
                           struct mtmd_input_chunks*,
                           const struct mtmd_input_text*,
                           const struct mtmd_bitmap* const*, size_t) = nullptr;
  int32_t (*mtmd_encode_chunk)(struct mtmd_context*,
                               const struct mtmd_input_chunk*) = nullptr;
  float* (*mtmd_get_output_embd)(struct mtmd_context*) = nullptr;

  template <typename Fn>
  void LoadSym(void* handle, const char* lib_tag, const char* name, Fn& out) {
    dlerror();
    void* p = dlsym(handle, name);
    if (!p) {
      const char* err = dlerror();
      throw Failure(kErrEnv, std::string("dlsym(") + lib_tag + ", " + name +
                                 ") failed: " + (err ? err : "unknown"));
    }
    out = reinterpret_cast<Fn>(p);
  }

  static void* OpenWithFallback(const std::string& lib_dir, const char* primary,
                                const char* fallback1, const char* fallback2) {
    const char* names[3] = {primary, fallback1, fallback2};
    std::string last_err;
    for (const char* name : names) {
      if (!name || !*name) continue;
      const std::string path = lib_dir + "/" + name;
      dlerror();
      void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
      if (h) return h;
      const char* err = dlerror();
      if (err) last_err = err;
    }
    throw Failure(
        kErrEnv, "dlopen(" + lib_dir + "/" + primary + ") failed: " + last_err);
  }

  void Load(const std::string& lib_dir, bool need_2b, bool need_2a,
            bool need_clear) {
    h_ggml_base = OpenWithFallback(lib_dir, "libggml-base.so.1.3.0",
                                   "libggml-base.so.1", "libggml-base.so");
    h_ggml = OpenWithFallback(lib_dir, "libggml.so.1.3.0", "libggml.so.1",
                              "libggml.so");
    h_llama = OpenWithFallback(lib_dir, "libllama.so.1.2.0", "libllama.so.1",
                               "libllama.so");
    h_mtmd = OpenWithFallback(lib_dir, "libmtmd.so.1.2.0", "libmtmd.so.1",
                              "libmtmd.so");

#define LOAD_SYM(H, TAG, NAME) LoadSym(H, TAG, #NAME, NAME)
    if (need_2b) {
      LOAD_SYM(h_ggml_base, "libggml-base", ggml_get_type_traits);
      LOAD_SYM(h_ggml_base, "libggml-base", ggml_row_size);
      LOAD_SYM(h_ggml_base, "libggml-base", ggml_type_name);
      LOAD_SYM(h_ggml_base, "libggml-base", gguf_init_from_file);
      LOAD_SYM(h_ggml_base, "libggml-base", gguf_free);
      LOAD_SYM(h_ggml_base, "libggml-base", gguf_get_data_offset);
      LOAD_SYM(h_ggml_base, "libggml-base", gguf_find_tensor);
      LOAD_SYM(h_ggml_base, "libggml-base", gguf_get_tensor_offset);
      LOAD_SYM(h_ggml_base, "libggml-base", gguf_get_tensor_ne);
      LOAD_SYM(h_ggml_base, "libggml-base", gguf_get_tensor_type);
    }

    LOAD_SYM(h_ggml, "libggml", ggml_backend_load_all_from_path);
    LOAD_SYM(h_ggml, "libggml", ggml_backend_load);

    LOAD_SYM(h_llama, "libllama", llama_backend_init);
    LOAD_SYM(h_llama, "libllama", llama_backend_free);
    LOAD_SYM(h_llama, "libllama", llama_model_default_params);
    LOAD_SYM(h_llama, "libllama", llama_context_default_params);
    LOAD_SYM(h_llama, "libllama", llama_model_load_from_file);
    LOAD_SYM(h_llama, "libllama", llama_model_free);
    LOAD_SYM(h_llama, "libllama", llama_model_get_vocab);
    LOAD_SYM(h_llama, "libllama", llama_model_n_embd_inp);
    LOAD_SYM(h_llama, "libllama", llama_init_from_model);
    LOAD_SYM(h_llama, "libllama", llama_free);
    LOAD_SYM(h_llama, "libllama", llama_get_memory);
    LOAD_SYM(h_llama, "libllama", llama_memory_seq_pos_max);
    LOAD_SYM(h_llama, "libllama", llama_state_seq_get_size_ext);
    LOAD_SYM(h_llama, "libllama", llama_state_seq_get_data_ext);
    LOAD_SYM(h_llama, "libllama", llama_state_seq_set_data_ext);
    LOAD_SYM(h_llama, "libllama", llama_tokenize);
    LOAD_SYM(h_llama, "libllama", llama_decode);
    LOAD_SYM(h_llama, "libllama", llama_get_logits_ith);

    if (need_clear) {
      LOAD_SYM(h_llama, "libllama", llama_memory_clear);
    }

    if (need_2a) {
      LOAD_SYM(h_llama, "libllama", llama_batch_ext_init);
      LOAD_SYM(h_llama, "libllama", llama_batch_ext_free);
      LOAD_SYM(h_llama, "libllama", llama_batch_ext_clear);
      LOAD_SYM(h_llama, "libllama", llama_batch_ext_add_token);
      LOAD_SYM(h_llama, "libllama", llama_batch_ext_add_embd);
      LOAD_SYM(h_llama, "libllama", llama_batch_ext_set_pos);
      LOAD_SYM(h_llama, "libllama", llama_batch_ext_set_output_logits);
      LOAD_SYM(h_llama, "libllama", llama_process);
    }

    LOAD_SYM(h_mtmd, "libmtmd", mtmd_context_params_default);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_default_marker);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_init_from_file);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_free);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_decode_use_mrope);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_bitmap_init);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_bitmap_free);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_input_chunks_init);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_input_chunks_size);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_input_chunks_get);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_input_chunks_free);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_input_chunk_get_type);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_input_chunk_get_tokens_text);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_input_chunk_get_tokens_image);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_input_chunk_get_n_tokens);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_input_chunk_get_n_pos);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_image_tokens_get_decoder_pos);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_tokenize);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_encode_chunk);
    LOAD_SYM(h_mtmd, "libmtmd", mtmd_get_output_embd);
#undef LOAD_SYM
  }
};

// Read-only mmap reader for GGUF token_embd.weight dequantization (Path 2B).
struct TokenEmbdTable {
  int fd = -1;
  uint8_t* mapped = nullptr;
  size_t file_size = 0;
  size_t data_offset = 0;
  size_t row_bytes = 0;
  int64_t n_embd = 0;
  int64_t n_vocab = 0;
  enum ggml_type type = GGML_TYPE_F32;
  ggml_to_float_t to_float = nullptr;

  TokenEmbdTable() = default;
  TokenEmbdTable(const TokenEmbdTable&) = delete;
  TokenEmbdTable& operator=(const TokenEmbdTable&) = delete;

  void Init(const DirectApi& api, const std::string& model_path) {
    struct gguf_init_params gp = {true, nullptr};
    struct gguf_context* gctx = api.gguf_init_from_file(model_path.c_str(), gp);
    Require(gctx != nullptr, "gguf_init_from_file failed for " + model_path,
            kErrModel);
    const int64_t tid = api.gguf_find_tensor(gctx, "token_embd.weight");
    if (tid < 0) {
      api.gguf_free(gctx);
      throw Failure(kErrModel,
                    "tensor token_embd.weight not found in " + model_path);
    }
    const int64_t* ne = api.gguf_get_tensor_ne(gctx, tid);
    Require(ne != nullptr && ne[0] > 0 && ne[1] > 0,
            "invalid token_embd.weight shape", kErrModel);
    n_embd = ne[0];
    n_vocab = ne[1];
    type = api.gguf_get_tensor_type(gctx, tid);
    const char* tname = api.ggml_type_name(type);
    row_bytes = api.ggml_row_size(type, n_embd);
    data_offset =
        api.gguf_get_data_offset(gctx) + api.gguf_get_tensor_offset(gctx, tid);
    const struct ggml_type_traits* tr = api.ggml_get_type_traits(type);
    to_float = tr ? tr->to_float : nullptr;
    api.gguf_free(gctx);

    Require(type == GGML_TYPE_F32 || to_float != nullptr,
            std::string("missing dequantizer to_float for type ") +
                (tname ? tname : "unknown"),
            kErrModel);

    fd = open(model_path.c_str(), O_RDONLY);
    Require(fd >= 0, "open failed for " + model_path, kErrModel);
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
      close(fd);
      fd = -1;
      throw Failure(kErrModel, "fstat failed for " + model_path);
    }
    file_size = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
      close(fd);
      fd = -1;
      throw Failure(kErrAlloc, "mmap failed for " + model_path);
    }
    mapped = static_cast<uint8_t*>(p);
    Require(
        row_bytes > 0 &&
            data_offset + static_cast<size_t>(n_vocab) * row_bytes <= file_size,
        "token_embd.weight exceeds GGUF file size", kErrModel);
  }

  void DequantRow(llama_token tok, float* dst) const {
    Require(tok >= 0 && static_cast<int64_t>(tok) < n_vocab,
            "token ID out of token_embd vocabulary bounds", kErrInfer);
    const uint8_t* src =
        mapped + data_offset + static_cast<size_t>(tok) * row_bytes;
    if (type == GGML_TYPE_F32) {
      std::memcpy(dst, src, static_cast<size_t>(n_embd) * sizeof(float));
    } else {
      to_float(src, dst, n_embd);
    }
  }

  ~TokenEmbdTable() {
    if (mapped && mapped != MAP_FAILED) munmap(mapped, file_size);
    if (fd >= 0) close(fd);
  }
};

struct LlamaCppEngine {
  DirectApi api;
  TokenEmbdTable embd_tbl;

  bool backend_initialized = false;
  struct llama_model* model = nullptr;
  struct llama_context* ctx = nullptr;
  struct mtmd_context* mctx = nullptr;
  struct llama_batch_ext* batch_ext = nullptr;
  const struct llama_vocab* vocab = nullptr;
  llama_memory_t mem = nullptr;

  std::string prefill_mode = "2b";
  std::string decode_mode = "d3";
  std::string restore_mode = "device";
  std::string marker = kCanonicalMarker;
  int32_t n_embd = 0;
  bool use_mrope = false;
  llama_token tok_yes = -1;
  llama_token tok_no = -1;
  llama_token tok_sep = -1;
  int32_t n_sys = 0;
  llama_state_seq_flags snap_flags = LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
  std::vector<uint8_t> snap_buf;

  LlamaCppEngine() = default;
  LlamaCppEngine(const LlamaCppEngine&) = delete;
  LlamaCppEngine& operator=(const LlamaCppEngine&) = delete;

  ~LlamaCppEngine() {
    if (batch_ext && api.llama_batch_ext_free) {
      api.llama_batch_ext_free(batch_ext);
    }
    if (mctx && api.mtmd_free) {
      api.mtmd_free(mctx);
    }
    if (ctx && api.llama_free) {
      api.llama_free(ctx);
    }
    if (model && api.llama_model_free) {
      api.llama_model_free(model);
    }
    if (backend_initialized && api.llama_backend_free) {
      api.llama_backend_free();
    }
  }

  std::vector<llama_token> Tokenize(const std::string& text, bool add_special,
                                    bool parse_special) const {
    int32_t n = api.llama_tokenize(vocab, text.c_str(),
                                   static_cast<int32_t>(text.size()), nullptr,
                                   0, add_special, parse_special);
    if (n < 0) n = -n;
    Require(n > 0, "llama_tokenize returned empty sequence", kErrInfer);
    std::vector<llama_token> toks(static_cast<size_t>(n));
    const int32_t r = api.llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()), toks.data(), n,
        add_special, parse_special);
    Require(r > 0, "llama_tokenize failed", kErrInfer);
    toks.resize(static_cast<size_t>(r));
    return toks;
  }

  void Init(const char* lib_dir, const char* backend_lib,
            const char* model_path, const char* mmproj_path,
            const char* system_prompt, const char* prefill_mode_in,
            const char* decode_mode_in, const char* restore_mode_in,
            int32_t n_ctx, int32_t n_batch, int32_t n_ubatch, int32_t ngl,
            int32_t n_threads, int32_t vit_threads, int32_t mtmd_warmup) {
    Require(model_path && *model_path, "model_path must not be empty",
            kErrInvalidArg);
    Require(mmproj_path && *mmproj_path, "mmproj_path must not be empty",
            kErrInvalidArg);
    Require(system_prompt && *system_prompt, "system_prompt must not be empty",
            kErrInvalidArg);
    Require(n_ctx > 0 && n_batch > 0 && n_ubatch > 0,
            "n_ctx, n_batch and n_ubatch must be positive", kErrInvalidArg);
    Require(ngl >= 0 && n_threads > 0 && vit_threads > 0,
            "invalid ngl/n_threads/vit_threads", kErrInvalidArg);

    prefill_mode =
        (prefill_mode_in && *prefill_mode_in) ? prefill_mode_in : "2b";
    decode_mode = (decode_mode_in && *decode_mode_in) ? decode_mode_in : "d3";
    restore_mode =
        (restore_mode_in && *restore_mode_in) ? restore_mode_in : "device";
    Require(prefill_mode == "2b" || prefill_mode == "2a",
            "unsupported prefill_mode: " + prefill_mode, kErrInvalidArg);
    Require(decode_mode == "d3" || decode_mode == "d6",
            "unsupported decode_mode: " + decode_mode, kErrInvalidArg);
    Require(restore_mode == "device" || restore_mode == "direct" ||
                restore_mode == "clear",
            "unsupported restore_mode: " + restore_mode, kErrInvalidArg);

    const std::string lib_dir_str = (lib_dir && *lib_dir)
                                        ? std::string(lib_dir)
                                        : std::string(kDefaultLibDir);

    api.Load(lib_dir_str, prefill_mode == "2b", prefill_mode == "2a",
             restore_mode == "clear");

    // Zero-env plugin loading: call ggml_backend_load_all_from_path(lib_dir),
    // then explicitly load CV84X6 backend plugin when GGML_BACKEND_PATH is not
    // already pointing to it.
    api.ggml_backend_load_all_from_path(lib_dir_str.c_str());
    const char* env_bp = std::getenv("GGML_BACKEND_PATH");
    const bool env_has_bp = (env_bp && *env_bp);
    const std::string target_plugin =
        (backend_lib && *backend_lib) ? std::string(backend_lib)
                                      : (lib_dir_str + "/libggml-cv84x6.so");
    if (!env_has_bp ||
        (backend_lib && *backend_lib && target_plugin != env_bp)) {
      void* reg = api.ggml_backend_load(target_plugin.c_str());
      Require(reg != nullptr, "ggml_backend_load failed for " + target_plugin,
              kErrEnv);
    }

    api.llama_backend_init();
    backend_initialized = true;

    struct llama_model_params mparams = api.llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    model = api.llama_model_load_from_file(model_path, mparams);
    Require(model != nullptr,
            std::string("llama_model_load_from_file failed: ") + model_path,
            kErrModel);

    struct llama_context_params cparams = api.llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(n_ubatch);
    cparams.n_seq_max = 1;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.kv_unified = false;
    ctx = api.llama_init_from_model(model, cparams);
    Require(ctx != nullptr, "llama_init_from_model failed", kErrRuntime);

    struct mtmd_context_params mtmd_params = api.mtmd_context_params_default();
    mtmd_params.use_gpu = true;
    mtmd_params.print_timings = false;
    mtmd_params.n_threads = vit_threads;
    mtmd_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    mtmd_params.warmup = (mtmd_warmup != 0);
    mtmd_params.batch_max_tokens = 1024;
    mctx = api.mtmd_init_from_file(mmproj_path, model, mtmd_params);
    Require(mctx != nullptr,
            std::string("mtmd_init_from_file failed: ") + mmproj_path,
            kErrModel);

    vocab = api.llama_model_get_vocab(model);
    Require(vocab != nullptr, "llama_model_get_vocab returned null", kErrModel);
    n_embd = api.llama_model_n_embd_inp(model);
    Require(n_embd > 0, "llama_model_n_embd_inp must be positive", kErrModel);
    use_mrope = api.mtmd_decode_use_mrope(mctx);
    const char* default_mk = api.mtmd_default_marker();
    marker = (default_mk && *default_mk) ? default_mk : kCanonicalMarker;
    mem = api.llama_get_memory(ctx);
    Require(mem != nullptr, "llama_get_memory returned null", kErrRuntime);

    // Dynamically resolve verdict & separator token IDs (no hardcoded IDs).
    const auto tok_yes_v = Tokenize("\xe6\x98\xaf", false, false);  // "是"
    const auto tok_no_v = Tokenize("\xe5\x90\xa6", false, false);   // "否"
    const auto tok_sep_v = Tokenize("\",\"", false, false);
    Require(
        tok_yes_v.size() == 1 && tok_no_v.size() == 1 && tok_sep_v.size() == 1,
        "verdict/separator tokens must each tokenize to a single token",
        kErrModel);
    tok_yes = tok_yes_v[0];
    tok_no = tok_no_v[0];
    tok_sep = tok_sep_v[0];

    if (prefill_mode == "2b") {
      embd_tbl.Init(api, model_path);
      Require(embd_tbl.n_embd == n_embd,
              "GGUF token_embd.weight n_embd mismatches model n_embd_inp",
              kErrModel);
    } else {
      batch_ext = api.llama_batch_ext_init(ctx);
      Require(batch_ext != nullptr, "llama_batch_ext_init failed", kErrAlloc);
    }

    // Prefill system prompt once and snapshot KV + GDN state.
    const std::string sys_text =
        std::string("<|im_start|>system\n") + system_prompt + "<|im_end|>\n";
    auto sys_toks = Tokenize(sys_text, false, true);
    n_sys = static_cast<int32_t>(sys_toks.size());
    std::vector<llama_pos> sys_pos(static_cast<size_t>(n_sys));
    std::vector<int32_t> sys_n_seq(static_cast<size_t>(n_sys), 1);
    llama_seq_id seq0 = 0;
    std::vector<llama_seq_id*> sys_seq(static_cast<size_t>(n_sys), &seq0);
    std::vector<int8_t> sys_logits(static_cast<size_t>(n_sys), 0);
    for (int32_t i = 0; i < n_sys; ++i) sys_pos[static_cast<size_t>(i)] = i;
    struct llama_batch sb{};
    sb.n_tokens = n_sys;
    sb.token = sys_toks.data();
    sb.embd = nullptr;
    sb.pos = sys_pos.data();
    sb.n_seq_id = sys_n_seq.data();
    sb.seq_id = sys_seq.data();
    sb.logits = sys_logits.data();
    const int32_t rc = api.llama_decode(ctx, sb);
    Require(rc == 0, "system prompt llama_decode rc=" + std::to_string(rc),
            kErrInfer);

    snap_flags = (restore_mode == "device") ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE
                                            : LLAMA_STATE_SEQ_FLAGS_NONE;
    const size_t snap_size =
        api.llama_state_seq_get_size_ext(ctx, 0, snap_flags);
    Require(snap_size > 0, "llama_state_seq_get_size_ext returned 0",
            kErrRuntime);
    snap_buf.resize(snap_size);
    const size_t written = api.llama_state_seq_get_data_ext(
        ctx, snap_buf.data(), snap_buf.size(), 0, snap_flags);
    Require(written > 0 && written <= snap_size,
            "llama_state_seq_get_data_ext failed", kErrRuntime);
    snap_buf.resize(written);
  }

  int Run(const uint8_t* rgb448_concat, int32_t count, const char* user_text,
          int32_t* out_verdicts, double* out_margins, double* out_times_ms,
          int32_t* out_counts) {
    Require(rgb448_concat != nullptr && user_text != nullptr && *user_text &&
                out_verdicts != nullptr && out_times_ms != nullptr,
            "null llamacpp_vlm_run argument", kErrInvalidArg);
    Require(count >= 1 && count <= 4, "count must be in 1..4", kErrInvalidArg);

    const auto t_total0 = Clock::now();

    // Step A: Restore cached system prompt KV + GDN state.
    const auto t_rst0 = Clock::now();
    if (restore_mode == "clear") {
      api.llama_memory_clear(mem, false);
    }
    const size_t restored = api.llama_state_seq_set_data_ext(
        ctx, snap_buf.data(), snap_buf.size(), 0, snap_flags);
    Require(restored == snap_buf.size(),
            "llama_state_seq_set_data_ext size mismatch", kErrInfer);
    llama_pos pos_cur = api.llama_memory_seq_pos_max(mem, 0) + 1;
    const double restore_ms = MillisecondsSince(t_rst0);

    // Step B: Frame user prompt (exact |trim + assistant prefix '["') and
    // tokenize raw 448x448 RGB888 bitmaps.
    const auto t_tok0 = Clock::now();
    std::string trimmed_user =
        ReplaceAll(RTrimAscii(user_text), kCanonicalMarker, marker);
    const std::string user_asst_prompt =
        "<|im_start|>user\n" + trimmed_user +
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n[\"";

    std::vector<struct mtmd_bitmap*> bitmaps(static_cast<size_t>(count),
                                             nullptr);
    std::vector<const struct mtmd_bitmap*> bitmap_ptrs(
        static_cast<size_t>(count), nullptr);
    struct BitmapGuard {
      const DirectApi& api;
      std::vector<struct mtmd_bitmap*>& bitmaps;
      ~BitmapGuard() {
        for (auto* b : bitmaps) {
          if (b) api.mtmd_bitmap_free(b);
        }
      }
    } bitmap_guard{api, bitmaps};

    for (int32_t fi = 0; fi < count; ++fi) {
      const uint8_t* ptr =
          rgb448_concat + static_cast<size_t>(fi) * kImageRgbBytes;
      bitmaps[static_cast<size_t>(fi)] =
          api.mtmd_bitmap_init(kImageSize, kImageSize, ptr);
      Require(bitmaps[static_cast<size_t>(fi)] != nullptr,
              "mtmd_bitmap_init failed", kErrAlloc);
      bitmap_ptrs[static_cast<size_t>(fi)] = bitmaps[static_cast<size_t>(fi)];
    }

    struct mtmd_input_chunks* chunks = api.mtmd_input_chunks_init();
    Require(chunks != nullptr, "mtmd_input_chunks_init failed", kErrAlloc);
    struct ChunksGuard {
      const DirectApi& api;
      struct mtmd_input_chunks* chunks;
      ~ChunksGuard() {
        if (chunks) api.mtmd_input_chunks_free(chunks);
      }
    } chunks_guard{api, chunks};

    struct mtmd_input_text inp_txt{user_asst_prompt.c_str(),
                                   user_asst_prompt.size(), false, true};
    const int32_t tok_rc = api.mtmd_tokenize(
        mctx, chunks, &inp_txt, bitmap_ptrs.data(), bitmap_ptrs.size());
    Require(tok_rc == 0, "mtmd_tokenize rc=" + std::to_string(tok_rc),
            kErrInfer);
    const double tokenize_ms = MillisecondsSince(t_tok0);

    // Step C: Encode each image chunk with mtmd_encode_chunk.
    const auto t_vit0 = Clock::now();
    const size_t n_chunks = api.mtmd_input_chunks_size(chunks);
    std::vector<std::vector<float>> single_embd_storage;
    int32_t vit_calls = 0;
    size_t total_prefill_tokens = 0;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
      const auto* ch = api.mtmd_input_chunks_get(chunks, ci);
      Require(ch != nullptr, "mtmd_input_chunks_get returned null", kErrInfer);
      const size_t nt = api.mtmd_input_chunk_get_n_tokens(ch);
      total_prefill_tokens += nt;
      if (api.mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        const int32_t erc = api.mtmd_encode_chunk(mctx, ch);
        Require(erc == 0, "mtmd_encode_chunk rc=" + std::to_string(erc),
                kErrInfer);
        const float* ptr = api.mtmd_get_output_embd(mctx);
        Require(ptr != nullptr, "mtmd_get_output_embd returned null",
                kErrInfer);
        single_embd_storage.emplace_back(
            ptr, ptr + nt * static_cast<size_t>(n_embd));
        ++vit_calls;
      }
    }
    Require(vit_calls == count,
            "encoded image chunk count mismatches input count", kErrInfer);
    Require(total_prefill_tokens > 0, "empty prefill chunk sequence",
            kErrInfer);
    const double vit_ms = MillisecondsSince(t_vit0);

    // Step D: Single-batch Prefill (Path 2B default vs Path 2A).
    const auto t_bld0 = Clock::now();
    double prefill_build_ms = 0.0;
    double prefill_ms = 0.0;

    if (prefill_mode == "2a") {
      api.llama_batch_ext_clear(batch_ext);
      size_t img_idx = 0;
      int32_t last_idx = -1;
      for (size_t ci = 0; ci < n_chunks; ++ci) {
        const auto* ch = api.mtmd_input_chunks_get(chunks, ci);
        const auto ctype = api.mtmd_input_chunk_get_type(ch);
        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
          size_t nt = 0;
          const llama_token* toks =
              api.mtmd_input_chunk_get_tokens_text(ch, &nt);
          Require(toks != nullptr || nt == 0, "null text tokens in chunk",
                  kErrInfer);
          for (size_t k = 0; k < nt; ++k) {
            const int32_t idx =
                api.llama_batch_ext_add_token(batch_ext, 0, toks[k]);
            Require(idx >= 0,
                    "llama_batch_ext_add_token rc=" + std::to_string(idx),
                    kErrInfer);
            llama_pos p = pos_cur++;
            Require(api.llama_batch_ext_set_pos(batch_ext, idx, &p),
                    "llama_batch_ext_set_pos(text) failed", kErrInfer);
            last_idx = idx;
          }
        } else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
          const auto* img_toks = api.mtmd_input_chunk_get_tokens_image(ch);
          const size_t nt = api.mtmd_input_chunk_get_n_tokens(ch);
          const float* embd_base = single_embd_storage[img_idx++].data();
          for (size_t k = 0; k < nt; ++k) {
            struct llama_embd e{embd_base + k * static_cast<size_t>(n_embd), 1,
                                static_cast<size_t>(n_embd)};
            const int32_t idx = api.llama_batch_ext_add_embd(batch_ext, 0, e);
            Require(idx >= 0,
                    "llama_batch_ext_add_embd rc=" + std::to_string(idx),
                    kErrInfer);
            llama_pos pos4[4] = {pos_cur + static_cast<llama_pos>(k),
                                 pos_cur + static_cast<llama_pos>(k),
                                 pos_cur + static_cast<llama_pos>(k), 0};
            if (use_mrope && img_toks) {
              const auto rel =
                  api.mtmd_image_tokens_get_decoder_pos(img_toks, pos_cur, k);
              pos4[0] = static_cast<llama_pos>(rel.t);
              pos4[1] = static_cast<llama_pos>(rel.y);
              pos4[2] = static_cast<llama_pos>(rel.x);
              pos4[3] = static_cast<llama_pos>(rel.z);
            }
            Require(api.llama_batch_ext_set_pos(batch_ext, idx, pos4),
                    "llama_batch_ext_set_pos(image) failed", kErrInfer);
            last_idx = idx;
          }
          pos_cur += api.mtmd_input_chunk_get_n_pos(ch);
        }
      }
      Require(last_idx >= 0, "empty Path 2A batch", kErrInfer);
      Require(api.llama_batch_ext_set_output_logits(batch_ext, last_idx, true),
              "llama_batch_ext_set_output_logits failed", kErrInfer);
      prefill_build_ms = MillisecondsSince(t_bld0);

      const auto t_pp0 = Clock::now();
      const int32_t prc =
          api.llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_ext);
      prefill_ms = MillisecondsSince(t_pp0);
      Require(prc == 0,
              "Path 2A llama_process(DECODE) rc=" + std::to_string(prc),
              kErrInfer);
    } else {
      // Path 2B: contiguous float32 batch.embd + section-major 4D M-RoPE
      // [t, y, x, z].
      const size_t n_tot = total_prefill_tokens;
      const size_t n_pos_dim = use_mrope ? 4 : 1;
      std::vector<float> flat_embd(n_tot * static_cast<size_t>(n_embd));
      std::vector<llama_pos> flat_pos(n_tot * n_pos_dim, 0);
      std::vector<int32_t> n_seq_id(n_tot, 1);
      llama_seq_id seq0 = 0;
      std::vector<llama_seq_id*> seq_id_ptrs(n_tot, &seq0);
      std::vector<int8_t> logits_flags(n_tot, 0);
      logits_flags[n_tot - 1] = 1;

      size_t row = 0;
      size_t img_idx = 0;
      for (size_t ci = 0; ci < n_chunks; ++ci) {
        const auto* ch = api.mtmd_input_chunks_get(chunks, ci);
        const auto ctype = api.mtmd_input_chunk_get_type(ch);
        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
          size_t nt = 0;
          const llama_token* toks =
              api.mtmd_input_chunk_get_tokens_text(ch, &nt);
          Require(toks != nullptr || nt == 0, "null text tokens in chunk",
                  kErrInfer);
          for (size_t k = 0; k < nt; ++k) {
            embd_tbl.DequantRow(
                toks[k], flat_embd.data() + row * static_cast<size_t>(n_embd));
            const llama_pos p = pos_cur++;
            if (use_mrope) {
              flat_pos[0 * n_tot + row] = p;
              flat_pos[1 * n_tot + row] = p;
              flat_pos[2 * n_tot + row] = p;
              flat_pos[3 * n_tot + row] = 0;
            } else {
              flat_pos[row] = p;
            }
            ++row;
          }
        } else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
          const auto* img_toks = api.mtmd_input_chunk_get_tokens_image(ch);
          const size_t nt = api.mtmd_input_chunk_get_n_tokens(ch);
          const float* embd_base = single_embd_storage[img_idx++].data();
          std::memcpy(flat_embd.data() + row * static_cast<size_t>(n_embd),
                      embd_base,
                      nt * static_cast<size_t>(n_embd) * sizeof(float));
          for (size_t k = 0; k < nt; ++k) {
            if (use_mrope && img_toks) {
              const auto rel =
                  api.mtmd_image_tokens_get_decoder_pos(img_toks, pos_cur, k);
              flat_pos[0 * n_tot + row] = static_cast<llama_pos>(rel.t);
              flat_pos[1 * n_tot + row] = static_cast<llama_pos>(rel.y);
              flat_pos[2 * n_tot + row] = static_cast<llama_pos>(rel.x);
              flat_pos[3 * n_tot + row] = static_cast<llama_pos>(rel.z);
            } else {
              flat_pos[row] = pos_cur + static_cast<llama_pos>(k);
            }
            ++row;
          }
          pos_cur += api.mtmd_input_chunk_get_n_pos(ch);
        }
      }
      prefill_build_ms = MillisecondsSince(t_bld0);

      struct llama_batch pb{};
      pb.n_tokens = static_cast<int32_t>(n_tot);
      pb.token = nullptr;
      pb.embd = flat_embd.data();
      pb.pos = flat_pos.data();
      pb.n_seq_id = n_seq_id.data();
      pb.seq_id = seq_id_ptrs.data();
      pb.logits = logits_flags.data();

      const auto t_pp0 = Clock::now();
      const int32_t prc = api.llama_decode(ctx, pb);
      prefill_ms = MillisecondsSince(t_pp0);
      Require(prc == 0, "Path 2B llama_decode rc=" + std::to_string(prc),
              kErrInfer);
    }

    // Step E: Direct 2-Logit constrained Decode (D3 default vs D6),
    // naturally supporting count in [1, 4].
    const auto t_dec0 = Clock::now();
    llama_token v_toks[4] = {};

    auto pick_verdict = [&](int32_t slot) {
      float* logits = api.llama_get_logits_ith(ctx, -1);
      Require(logits != nullptr, "llama_get_logits_ith(-1) returned null",
              kErrInfer);
      const float ly = logits[tok_yes];
      const float ln = logits[tok_no];
      Require(std::isfinite(ly) && std::isfinite(ln),
              "non-finite verdict logits", kErrInfer);
      if (out_margins) {
        out_margins[slot] = static_cast<double>(ly) - static_cast<double>(ln);
      }
      if (ly >= ln) {
        out_verdicts[slot] = 1;
        v_toks[slot] = tok_yes;
      } else {
        out_verdicts[slot] = 0;
        v_toks[slot] = tok_no;
      }
    };

    pick_verdict(0);

    llama_seq_id seq0 = 0;
    int32_t dec_calls = 0;
    if (decode_mode == "d3") {
      for (int32_t step = 0; step < count - 1; ++step) {
        llama_token pair_tok[2] = {v_toks[step], tok_sep};
        llama_pos pair_pos[2] = {pos_cur, pos_cur + 1};
        int32_t pair_nseq[2] = {1, 1};
        llama_seq_id* pair_seq[2] = {&seq0, &seq0};
        int8_t pair_logits[2] = {0, 1};
        struct llama_batch db{};
        db.n_tokens = 2;
        db.token = pair_tok;
        db.embd = nullptr;
        db.pos = pair_pos;
        db.n_seq_id = pair_nseq;
        db.seq_id = pair_seq;
        db.logits = pair_logits;
        const int32_t drc = api.llama_decode(ctx, db);
        Require(drc == 0, "D3 llama_decode rc=" + std::to_string(drc),
                kErrInfer);
        pos_cur += 2;
        ++dec_calls;
        pick_verdict(step + 1);
      }
    } else {
      for (int32_t step = 0; step < count - 1; ++step) {
        {
          llama_token t1 = v_toks[step];
          llama_pos p1 = pos_cur++;
          int32_t ns1 = 1;
          llama_seq_id* sp1 = &seq0;
          int8_t lg1 = 0;
          struct llama_batch db{1, &t1, nullptr, &p1, &ns1, &sp1, &lg1};
          const int32_t drc = api.llama_decode(ctx, db);
          Require(drc == 0, "D6 verdict llama_decode rc=" + std::to_string(drc),
                  kErrInfer);
          ++dec_calls;
        }
        {
          llama_token t2 = tok_sep;
          llama_pos p2 = pos_cur++;
          int32_t ns2 = 1;
          llama_seq_id* sp2 = &seq0;
          int8_t lg2 = 1;
          struct llama_batch db{1, &t2, nullptr, &p2, &ns2, &sp2, &lg2};
          const int32_t drc = api.llama_decode(ctx, db);
          Require(drc == 0, "D6 sep llama_decode rc=" + std::to_string(drc),
                  kErrInfer);
          ++dec_calls;
        }
        pick_verdict(step + 1);
      }
    }

    const double decode_ms = MillisecondsSince(t_dec0);
    const double total_ms = MillisecondsSince(t_total0);

    out_times_ms[0] = restore_ms;
    out_times_ms[1] = tokenize_ms;
    out_times_ms[2] = vit_ms;
    out_times_ms[3] = prefill_build_ms;
    out_times_ms[4] = prefill_ms;
    out_times_ms[5] = decode_ms;
    out_times_ms[6] = total_ms;

    if (out_counts) {
      out_counts[0] = n_sys;
      out_counts[1] = static_cast<int32_t>(total_prefill_tokens);
      out_counts[2] = dec_calls;
      out_counts[3] = vit_calls;
    }
    return count;
  }
};

}  // namespace

extern "C" {

// Weak fallbacks allow compiling vlm_llamacpp.cpp standalone on host without
// Sophon SDK headers while linking seamlessly with source.cpp in librefine.so.
__attribute__((weak)) const char* refine_error() {
  if (refine::status != refine::kOk && refine::error.empty()) {
    return "Diagnostic unavailable";
  }
  return refine::error.c_str();
}

__attribute__((weak)) int refine_status() { return refine::status; }

void* llamacpp_vlm_open(const char* lib_dir, const char* backend_lib,
                        const char* model_path, const char* mmproj_path,
                        const char* system_prompt, const char* prefill_mode,
                        const char* decode_mode, const char* restore_mode,
                        int32_t n_ctx, int32_t n_batch, int32_t n_ubatch,
                        int32_t ngl, int32_t n_threads, int32_t vit_threads,
                        int32_t mtmd_warmup) {
  return Guard([&]() -> void* {
    auto engine = std::make_unique<LlamaCppEngine>();
    engine->Init(lib_dir, backend_lib, model_path, mmproj_path, system_prompt,
                 prefill_mode, decode_mode, restore_mode, n_ctx, n_batch,
                 n_ubatch, ngl, n_threads, vit_threads, mtmd_warmup);
    return engine.release();
  });
}

int llamacpp_vlm_run(void* handle, const uint8_t* rgb448_concat, int32_t count,
                     const char* user_text, int32_t* out_verdicts,
                     double* out_margins, double* out_times_ms,
                     int32_t* out_counts) {
  return Guard([&]() -> int {
    Require(handle != nullptr, "null llamacpp VLM handle", kErrInvalidArg);
    auto* engine = static_cast<LlamaCppEngine*>(handle);
    return engine->Run(rgb448_concat, count, user_text, out_verdicts,
                       out_margins, out_times_ms, out_counts);
  });
}

void llamacpp_vlm_close(void* handle) {
  delete static_cast<LlamaCppEngine*>(handle);
}

}  // extern "C"
