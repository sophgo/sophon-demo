//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include <bmcv_api_ext.h>

#include <chrono>

#include "box.h"
#include "runtime.h"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}
using refine::Check;
using refine::Guard;
using refine::kErrAlloc;
using refine::kErrDecode;
using refine::kErrInvalidArg;
using refine::kErrModel;
using refine::kErrVpp;
using refine::Require;
using refine::Runtime;
namespace {
using Clock = std::chrono::steady_clock;
// Each input has independent demux and codec state, even when several
// logical streams loop the same file. Only the decode thread feeds packets.
// Frame references may outlive that thread during teardown.
struct Reader {
  AVFormatContext* demux = nullptr;
  AVCodecContext* codec = nullptr;
  AVPacket* packet = nullptr;
  int stream = -1;
  bool draining = false;
  Clock::time_point deadline;
  // Release FFmpeg resources after the last frame drops its reference.
  // All three free functions accept partially initialized readers.
  ~Reader() {
    av_packet_free(&packet);
    avcodec_free_context(&codec);
    avformat_close_input(&demux);
  }
};
using Handle = std::shared_ptr<Reader>;
struct Frame {
  Handle reader;
  AVFrame* value = av_frame_alloc();
  // Keep handle alive while CV borrows the decoder's physical addresses.
  // Allocate only an AVFrame descriptor. Guard maps allocation failure.
  explicit Frame(const Handle& handle) : reader(handle) {
    if (!value) throw std::bad_alloc();
  }
  // Unref the hardware surface before dropping the reader reference.
  ~Frame() { av_frame_free(&value); }
};
// Translate a negative FFmpeg status into a diagnostic for the caller.
// Nonnegative rc is success. On failure append the FFmpeg reason and
// optional hardware hint to op, then raise kErrDecode for Guard.
void CheckAv(int rc, const char* op, const char* hint = "") {
  if (rc >= 0) return;
  char msg[AV_ERROR_MAX_STRING_SIZE];
  av_strerror(rc, msg, sizeof(msg));
  throw refine::Failure(kErrDecode, std::string(op) + ": " + msg + hint);
}
struct Options {
  AVDictionary* value = nullptr;
  // Copy key and val into the option dictionary or report the FFmpeg error.
  // FFmpeg consumes recognized entries when opening a stream or codec.
  void set(const char* key, const char* val) {
    CheckAv(av_dict_set(&value, key, val, 0), key);
  }
  // Free any options left unconsumed, including on open failure.
  ~Options() { av_dict_free(&value); }
};

// Bound RTSP shutdown time even when the peer stops responding.
// FFmpeg passes the owning Reader as opaque. Return nonzero after its
// deadline so a stalled read cannot hold up mode changes indefinitely.
int Expired(void* opaque) {
  return Clock::now() > static_cast<Reader*>(opaque)->deadline;
}
}  // namespace

extern "C" {
// All entry points report errors on the calling thread.
// Return borrowed diagnostic text until the next guarded call on this
// thread. Empty means success. Copy it before starting another request.
const char* refine_error() {
  if (refine::status != refine::kOk && refine::error.empty())
    return "Diagnostic unavailable";
  return refine::error.c_str();
}

// Return the last guarded call's status, including failures of
// pointer-returning factories. Inspecting either diagnostic leaves both values
// intact.
int refine_status() { return refine::status; }

// A frame retains its decoder across EOF, replacement and asynchronous CV.
// Open a local file or RTSP URL and write its nominal frame rate to fps
// or zero when unknown. Return a reader owned by the caller, or nullptr.
// On failure inspect refine_status() and refine_error() on this thread.
Handle* source_open(const char* url, double* fps) {
  return Guard([&] {
    Require(url && *url && fps, "input or FPS pointer", kErrInvalidArg);
    auto r = std::make_shared<Reader>();
    r->demux = avformat_alloc_context();
    if (!r->demux) throw std::bad_alloc();
    r->deadline = Clock::now() + std::chrono::seconds(15);
    r->demux->interrupt_callback = {Expired, r.get()};
    Options opts;

    // The network timeout covers individual I/O calls. The interrupt
    // callback also bounds time spent probing streams during startup.
    opts.set("rtsp_transport", "tcp");
    opts.set("timeout", "5000000");
    CheckAv(avformat_open_input(&r->demux, url, nullptr, &opts.value),
            "open input");
    CheckAv(avformat_find_stream_info(r->demux, nullptr), "stream info");
    r->stream =
        av_find_best_stream(r->demux, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    CheckAv(r->stream, "video stream");
    auto* stream = r->demux->streams[r->stream];
    // Select a hardware decoder explicitly. A software fallback would
    // return host pointers where Prepare expects physical plane addresses.
    const char* name = nullptr;
    switch (stream->codecpar->codec_id) {
      case AV_CODEC_ID_H264:
        name = "h264_bm";
        break;
      case AV_CODEC_ID_HEVC:
        name = "hevc_bm";
        break;
      default:
        throw refine::Failure(kErrDecode,
                              "hardware source requires H.264 or H.265");
    }
    auto* decoder = avcodec_find_decoder_by_name(name);
    if (!decoder)
      throw refine::Failure(kErrDecode,
                            std::string(name) + " decoder unavailable");
    r->codec = avcodec_alloc_context3(decoder);
    if (!r->codec) throw std::bad_alloc();
    CheckAv(avcodec_parameters_to_context(r->codec, stream->codecpar),
            "codec parameters");
    // Keep the packet time base from the selected video stream. Demuxed
    // packets are sent directly without rescaling their timestamps.
    r->codec->pkt_timebase = stream->time_base;
    Options dec;
    dec.set("cbcr_interleave", "0");

    // Keep decoded frames in VPP memory. Format 101 exposes compressed
    // planes and offset tables rather than CPU-addressable YUV.
    // Leave room for one queued frame and one in-flight CV read.
    dec.set("zero_copy", "1");
    dec.set("output_format", "101");
    dec.set("extra_frame_buffer_num", "2");
    dec.set("size_input_buffer", "2097152");
    CheckAv(avcodec_open2(r->codec, decoder, &dec.value), name,
            refine::kMemoryHint);
    r->packet = av_packet_alloc();
    if (!r->packet) throw std::bad_alloc();
    // A missing rate is legal for live inputs. File pacing supplies its
    // own fallback and RTSP uses the sender's clock.
    *fps = stream->avg_frame_rate.den ? av_q2d(stream->avg_frame_rate) : 0;
    return new Handle(std::move(r));
  });
}
// Drop the caller's reader reference. Outstanding frames remain valid.
void source_close(Handle* h) { delete h; }
// Release a frame returned by source_next exactly once. Null is safe.
void frame_free(Frame* f) { delete f; }

// Return 1 for a retained FBC frame, 0 on EOF or a negative RefineStatus.
// Read from handle into out. The caller owns *out only on success.
// A null packet flushes delayed pictures once at EOF. Do not reopen a
// looping file until the decoder has returned those final frames.
int source_next(Handle* handle, Frame** out) {
  return Guard([&] {
    Require(handle && *handle && out, "reader or frame pointer",
            kErrInvalidArg);
    *out = nullptr;
    auto& r = **handle;
    auto frame = std::make_unique<Frame>(*handle);
    r.deadline = Clock::now() + std::chrono::seconds(15);
    for (;;) {
      auto* f = frame->value;
      int rc = avcodec_receive_frame(r.codec, f);
      if (rc == 0) {
        Require(f->channel_layout == 101, "decoder did not return FBC",
                kErrDecode);
        *out = frame.release();
        return 1;
      }
      // Drain available frames before requesting another packet. EAGAIN
      // means the codec needs input, whereas EOF ends the stream.
      if (rc == AVERROR_EOF) return 0;
      if (rc != AVERROR(EAGAIN)) CheckAv(rc, "receive frame");
      if (r.draining)
        throw refine::Failure(kErrDecode,
                              "decoder requested input after flush");
      // Skip audio and other video tracks. Drop the previous packet
      // reference even on the last iteration before flushing.
      do {
        av_packet_unref(r.packet);
        rc = av_read_frame(r.demux, r.packet);
      } while (rc >= 0 && r.packet->stream_index != r.stream);
      if (rc == AVERROR_EOF)
        r.draining = true;
      else
        CheckAv(rc, "read packet");
      CheckAv(avcodec_send_packet(r.codec, r.draining ? nullptr : r.packet),
              "send packet");
    }
  });
}
}

namespace {
// Attach FBC tables and data in BMCV order, retaining ownership in FFmpeg.
struct Image {
  bm_image data{};
  bool ready = false;
  Image() = default;
  Image(const Image&) = delete;
  Image& operator=(const Image&) = delete;
  // Create an image descriptor on h with the given dimensions and format.
  // Optional byte strides describe the destination planes. Destroy any old
  // descriptor first and report kErrVpp if replacement fails.
  void Create(bm_handle_t h, int w, int height, bm_image_format_ext fmt,
              int* strides = nullptr) {
    if (ready) {
      bm_image_destroy(&data);
      ready = false;
    }
    Check(bm_image_create(h, height, w, fmt, DATA_TYPE_EXT_1N_BYTE, &data,
                          strides),
          "create image", kErrVpp);
    ready = true;
  }
  // Release owned storage or detach a borrowed descriptor without freeing
  // the AVFrame or tensor that backs its planes.
  ~Image() {
    if (ready) bm_image_destroy(&data);
  }
};

struct LetterboxGeom {
  decltype(bmcv_padding_attr_t::dst_crop_w) dst_crop_w = 0;
  decltype(bmcv_padding_attr_t::dst_crop_h) dst_crop_h = 0;
  decltype(bmcv_padding_attr_t::dst_crop_stx) dst_crop_stx = 0;
  decltype(bmcv_padding_attr_t::dst_crop_sty) dst_crop_sty = 0;
  bool valid = false;
};

// One independent pipeline slot owning its input/output tensors, host output
// mappings, RGB slice descriptors, letterbox cache, and FBD scratch image.
struct Slot {
  bm_tensor_t input{};
  bm_tensor_t output[9]{};
  float* mapped[9]{};
  Image rgb[8];
  Image scratch;
  LetterboxGeom last_geom[8]{};
};

// A detector reserves one physical core with 1..4 independent pipeline slots.
// Each slot keeps private input/output tensors and its own FBD scratch surface
// so VPP preprocessing, dedicated-thread TPU inference, and CPU postprocessing
// overlap safely across distinct slots without buffer contention.
struct Detector : Runtime {
  static constexpr int kMaxSlots = 4;
  int batch = 0;
  int slot_count = 0;
  const bm_net_info_t* net = nullptr;
  std::array<Slot, kMaxSlots> slots;

  // Mappings must disappear in reverse order before Slot destructors destroy
  // bm_images and Runtime frees the associated ION buffers.
  ~Detector() {
    for (int s = kMaxSlots - 1; s >= 0; --s) {
      for (int i = 8; i >= 0; --i) {
        if (slots[s].mapped[i]) {
          bm_mem_unmap_device_mem(
              handle, slots[s].mapped[i],
              bm_mem_get_device_size(slots[s].output[i].device_mem));
          slots[s].mapped[i] = nullptr;
        }
      }
    }
  }

  // IO_TAG uses synthetic stage addresses. Allocate all ten tensors per slot.
  // Load path for count RGB slices and num_slots slots on one core of dev_id.
  // Reject mismatched BModel metadata before indexing stage tensors.
  // Allocation and image attachment errors unwind through the destructor.
  void Init(const char* path, int core, int count, int dev_id, int num_slots) {
    Require(core >= 1 && core <= 3 && (count == 1 || count == 8) &&
                num_slots >= 1 && num_slots <= kMaxSlots,
            "CV layout", kErrInvalidArg);
    batch = count;
    slot_count = num_slots;
    Open(path, core, 1, 1, dev_id);
    owned.reserve(static_cast<size_t>(slot_count) * 10);
    std::string name =
        "ppyoloe_m_int8_1core_b" + std::to_string(batch) + "_u8in";
    net = bmrt_get_network_info(bmrt, name.c_str());
    Require(net && net->core_num == 1 && net->addr_mode == 2 &&
                net->stage_num == 1 && net->input_num == 1 &&
                net->output_num == 9 && net->input_dtypes[0] == BM_UINT8,
            "PP-YOLOE-M metadata", kErrModel);
    auto& stage = net->stages[0];
    auto shape = stage.input_shapes[0];
    Require(shape.num_dims == 4 && shape.dims[0] == batch &&
                shape.dims[1] == 3 && shape.dims[2] == 640 &&
                shape.dims[3] == 640,
            "RGB_PLANAR", kErrModel);
    constexpr int bytes = 3 * 640 * 640;
    for (int s = 0; s < slot_count; ++s) {
      auto& slot = slots[s];
      auto buffer = Allocate(batch * bytes);
      // Zero-initialize the slot input tensor once and flush so letterbox
      // borders remain clean when subsequent frames reuse identical geometry
      // with if_memset=0.
      unsigned long long in_addr = 0;
      Check(bm_mem_mmap_device_mem(handle, &buffer, &in_addr), "map input",
            kErrAlloc);
      std::memset(reinterpret_cast<void*>(in_addr), 0,
                  static_cast<size_t>(batch * bytes));
      const bm_status_t flush_rc = bm_mem_flush_device_mem(handle, &buffer);
      bm_mem_unmap_device_mem(handle, reinterpret_cast<void*>(in_addr),
                              static_cast<size_t>(batch * bytes));
      Check(flush_rc, "flush input", kErrAlloc);
      bmrt_tensor_with_device(&slot.input, buffer, BM_UINT8, shape);
      for (int i = 0; i < batch; ++i) {
        int strides[] = {640, 640, 640};
        slot.rgb[i].Create(handle, 640, 640, FORMAT_RGB_PLANAR, strides);
        slot.last_geom[i] = LetterboxGeom{};
        // VPP writes directly into a batch slice. The input graph applies
        // normalization, so no second float tensor is needed on the host.
        auto slice = bm_mem_from_device(
            bm_mem_get_device_addr(buffer) + i * bytes, bytes);
        Check(bm_image_attach(slot.rgb[i].data, &slice), "attach RGB", kErrVpp);
      }
      for (int i = 0; i < 9; ++i) {
        int side = 20 << (i / 3);
        // The nine outputs are three scales of distance logits (4 x 17),
        // COCO scores (80) and a per-location score bound (1).
        constexpr int channels[] = {68, 80, 1};
        int c = channels[i % 3];
        auto out_shape = stage.output_shapes[i];
        Require(net->output_dtypes[i] == BM_FLOAT32 &&
                    out_shape.num_dims == 4 && out_shape.dims[0] == batch &&
                    out_shape.dims[1] == c && out_shape.dims[2] == side &&
                    out_shape.dims[3] == side,
                "FPN layout", kErrModel);
        auto mem = Allocate(batch * c * side * side * sizeof(float));
        bmrt_tensor_with_device(&slot.output[i], mem, BM_FLOAT32, out_shape);
        // Map once at setup. Each batch invalidates the host cache before
        // postprocessing. The device buffer stays owned by Runtime.
        unsigned long long address = 0;
        Check(bm_mem_mmap_device_mem(handle, &mem, &address), "map head",
              kErrAlloc);
        slot.mapped[i] = reinterpret_cast<float*>(address);
      }
    }
  }

  // Decompress to per-slot reusable aligned YUV, then crop visible pixels and
  // letterbox into slot.rgb[batch_idx]. Use if_memset=0 when geometry matches
  // the last completed write for (slot, batch_idx); set if_memset=1 on first
  // write or geometry changes to avoid aspect-ratio ghosting.
  void PrepareOne(Slot& slot, Frame* frame, int batch_idx) {
    auto* f = frame->value;
    auto* codec = frame->reader->codec;
    // Use padded decoder dimensions to size compressed memory. The visible
    // width and height are applied only after decompression.
    int w = std::max(codec->coded_width, f->width),
        h = std::max(codec->coded_height, f->height);
    Require(f->width > 0 && f->height > 0 && w % 32 == 0 && h % 2 == 0,
            "FBC alignment", kErrVpp);
    Image compressed;
    compressed.Create(handle, w, h, FORMAT_COMPRESSED);
    // Wrap a device address without mapping or copying it. A table uses
    // one linesize entry, while pixel data spans the coded plane height.
    auto plane = [&](int i, int rows) {
      Require(f->data[i] && f->linesize[i] > 0, "FBC plane", kErrVpp);
      return bm_mem_from_device(reinterpret_cast<uint64_t>(f->data[i]),
                                rows * f->linesize[i]);
    };
    // Sophon FFmpeg stores Y/UV payloads at 4/5 and their tables at 6/7.
    // BMCV expects Y table, Y payload, UV table, UV payload in that order.
    // The retained frame owns all four until the synchronous VPP call ends.
    bm_device_mem_t planes[] = {plane(6, 1), plane(4, h), plane(7, 1),
                                plane(5, h / 2)};
    Check(bm_image_attach(compressed.data, planes), "attach FBC", kErrVpp);
    if (!slot.scratch.ready || slot.scratch.data.width != w ||
        slot.scratch.data.height != h) {
      // Keep one scratch image per slot to prevent multi-slot contention.
      // Align chroma rows to 16 bytes and derive luma stride from chroma.
      int pitch = ((w / 2) + 15) & ~15;
      int strides[] = {pitch * 2, pitch, pitch};
      slot.scratch.Create(handle, w, h, FORMAT_YUV420P, strides);
      Check(bm_image_alloc_dev_mem(slot.scratch.data, BMCV_HEAP1_ID),
            std::string("FBD scratch") + refine::kMemoryHint, kErrAlloc);
    }
    // Decompress at the coded resolution first. Resizing this padded
    // rectangle directly would include invisible decoder rows in the
    // aspect ratio used to project bounding boxes.
    Check(bmcv_image_vpp_convert(handle, 1, compressed.data, &slot.scratch.data,
                                 nullptr, BMCV_INTER_NEAREST),
          "decompress", kErrVpp);
    // SDK revisions differ in the signedness of the rectangle fields.
    bmcv_rect_t crop{};
    crop.crop_w = f->width;
    crop.crop_h = f->height;
    bmcv_padding_attr_t padding{};
    // Preserve aspect ratio and force even output dimensions so the
    // 4:2:0 chroma grid remains aligned. Center within the 640px square.
    int edge = std::max(f->width, f->height);
    padding.dst_crop_w = (640 * f->width / edge) & ~1;
    padding.dst_crop_h = (640 * f->height / edge) & ~1;
    padding.dst_crop_stx = (640 - padding.dst_crop_w) / 2;
    padding.dst_crop_sty = (640 - padding.dst_crop_h) / 2;
    auto& prev = slot.last_geom[batch_idx];
    const bool same_geom = prev.valid &&
                           prev.dst_crop_w == padding.dst_crop_w &&
                           prev.dst_crop_h == padding.dst_crop_h &&
                           prev.dst_crop_stx == padding.dst_crop_stx &&
                           prev.dst_crop_sty == padding.dst_crop_sty;
    padding.if_memset = same_geom ? 0 : 1;
    // Choose both the color matrix and signal range from this frame.
    // Limited-range and full-range inputs use different offsets.
    bool full = f->color_range == AVCOL_RANGE_JPEG;
    auto csc = f->colorspace == AVCOL_SPC_BT709
                   ? (full ? CSC_YPbPr2RGB_BT709 : CSC_YCbCr2RGB_BT709)
                   : (full ? CSC_YPbPr2RGB_BT601 : CSC_YCbCr2RGB_BT601);
    // Invalidate cached geometry before CSC so a failed write on an already
    // warmed slot forces if_memset=1 on the next write.
    prev.valid = false;
    int count = 1;
    Check(bmcv_image_csc_convert_to(
              handle, 1, &slot.scratch.data, &slot.rgb[batch_idx].data, &count,
              &crop, &padding, BMCV_INTER_LINEAR, csc, nullptr, nullptr),
          "letterbox", kErrVpp);
    prev.dst_crop_w = padding.dst_crop_w;
    prev.dst_crop_h = padding.dst_crop_h;
    prev.dst_crop_stx = padding.dst_crop_stx;
    prev.dst_crop_sty = padding.dst_crop_sty;
    prev.valid = true;
  }

  // Stage 1: VPP preprocess n borrowed frames into slot_id.
  // Repeat real frames to satisfy the static batch graph.
  void PrepareSlot(int slot_id, Frame** frames, int n) {
    Require(
        slot_id >= 0 && slot_id < slot_count && frames && n > 0 && n <= batch,
        "CV slot or batch", kErrInvalidArg);
    for (int i = 0; i < n; ++i)
      Require(frames[i], "null frame", kErrInvalidArg);
    auto& slot = slots[slot_id];
    for (int i = 0; i < batch; ++i) PrepareOne(slot, frames[i % n], i);
  }

  // Stage 2: Launch and synchronize static TPU inference for slot_id on the
  // dedicated SDK thread.
  void InferSlot(int slot_id) {
    Require(slot_id >= 0 && slot_id < slot_count, "CV slot", kErrInvalidArg);
    auto& slot = slots[slot_id];
    Require(bmrt_launch_tensor_ex(bmrt, net->name, &slot.input, 1, slot.output,
                                  9, true, false),
            "detect");
    Check(bm_thread_sync(handle), "CV sync");
  }

  // Stage 3: Invalidate mapped output heads for slot_id and decode top boxes.
  void PostprocessSlot(int slot_id, int n, float threshold, float* boxes) {
    Require(slot_id >= 0 && slot_id < slot_count && boxes && n > 0 &&
                n <= batch && threshold > 0 && threshold <= 1,
            "CV postprocess arguments", kErrInvalidArg);
    auto& slot = slots[slot_id];
    // CPU reads of mapped heads require TPU completion followed by cache
    // invalidation. This avoids copying nine outputs to host buffers.
    for (auto& t : slot.output)
      Check(bm_mem_invalidate_device_mem(handle, &t.device_mem),
            "invalidate head");
    // Start each real frame with score zero. Pyramid levels compete for
    // the same output row, while padded entries have no output row.
    std::fill_n(boxes, n * 6, 0.f);
    for (int i = 0; i < 9; i += 3) {
      int side = 20 << (i / 3);
      for (int b = 0; b < n; ++b) {
        // Each tensor is NCHW. Skip b complete channel stacks for this
        // scale, using the channel count of the corresponding head.
        int off = b * side * side;
        SelectBox(slot.mapped[i + 1] + off * 80, slot.mapped[i] + off * 68,
                  slot.mapped[i + 2] + off, side, threshold, boxes + b * 6);
      }
    }
  }

  // Copy one 640x640 RGB planar slice (slot_id, batch_idx) into caller rgb.
  void ReadSlot(int slot_id, int batch_idx, unsigned char* rgb) {
    Require(rgb && slot_id >= 0 && slot_id < slot_count && batch_idx >= 0 &&
                batch_idx < batch,
            "slot", kErrInvalidArg);
    constexpr int bytes = 3 * 640 * 640;
    Check(bm_memcpy_d2s_partial_offset(handle, rgb,
                                       slots[slot_id].input.device_mem, bytes,
                                       bytes * batch_idx),
          "preview");
  }

  // Legacy single-slot synchronous entry point on slot 0.
  void Run(Frame** frames, int n, float threshold, float* boxes) {
    PrepareSlot(0, frames, n);
    InferSlot(0);
    PostprocessSlot(0, n, threshold, boxes);
  }
};
}  // namespace

extern "C" {
// Create one detector per reserved physical core with slots (1..4) buffers.
Detector* cv_open_slots(const char* path, int core, int batch, int dev_id,
                        int slots) {
  return Guard([&] {
    auto d = std::make_unique<Detector>();
    d->Init(path, core, batch, dev_id, slots);
    return d.release();
  });
}
// Create one single-slot detector per reserved physical core.
// Use the BModel at path for batch 1 or 8 on core of dev_id.
// Return an owning detector or nullptr with a thread-local status.
Detector* cv_open(const char* path, int core, int batch, int dev_id) {
  return cv_open_slots(path, core, batch, dev_id, 1);
}
// Release the detector after all pipeline stages stop. Null is safe.
void cv_close(Detector* d) { delete d; }
// Stage 1: VPP-preprocess frames[0..n) into slot_id.
int cv_prepare_slot(Detector* d, int slot_id, Frame** frames, int n) {
  return Guard([&] {
    Require(d, "CV detector", kErrInvalidArg);
    d->PrepareSlot(slot_id, frames, n);
    return 0;
  });
}
// Stage 2: Execute synchronous TPU inference on slot_id.
int cv_infer_slot(Detector* d, int slot_id) {
  return Guard([&] {
    Require(d, "CV detector", kErrInvalidArg);
    d->InferSlot(slot_id);
    return 0;
  });
}
// Stage 3: Invalidate outputs and decode boxes for slot_id.
int cv_postprocess_slot(Detector* d, int slot_id, int n, float threshold,
                        float* boxes) {
  return Guard([&] {
    Require(d, "CV detector", kErrInvalidArg);
    d->PostprocessSlot(slot_id, n, threshold, boxes);
    return 0;
  });
}
// Read back one 640x640 RGB planar slice from (slot_id, batch_idx).
int cv_read_slot(Detector* d, int slot_id, int batch_idx, unsigned char* rgb) {
  return Guard([&] {
    Require(d, "CV detector", kErrInvalidArg);
    d->ReadSlot(slot_id, batch_idx, rgb);
    return 0;
  });
}
// Legacy single-slot synchronous entry point on slot 0.
int cv_run(Detector* d, Frame** frames, int n, float threshold, float* boxes) {
  return Guard([&] {
    Require(d && frames && boxes && threshold > 0 && threshold <= 1,
            "CV arguments", kErrInvalidArg);
    d->Run(frames, n, threshold, boxes);
    return 0;
  });
}
// Legacy single-slot readback from slot 0, batch slice batch_idx.
int cv_read(Detector* d, int batch_idx, unsigned char* rgb) {
  return cv_read_slot(d, 0, batch_idx, rgb);
}
}
