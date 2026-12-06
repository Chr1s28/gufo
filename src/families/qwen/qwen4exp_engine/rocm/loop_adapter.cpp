#include "src/families/qwen/qwen4exp_engine/rocm/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/safetensors.hpp>
#include <gufo/ext/sha256.hpp>
#include <sstream>
#include <unordered_map>

#include "src/formats/json/cpp/json.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

bool SetError(std::string* error_msg, const std::string& msg) {
  if (error_msg != nullptr)
    *error_msg = msg;
  return false;
}

bool ReadWholeFile(const std::filesystem::path& path,
                   std::vector<std::byte>* out, std::string* error_msg) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    return SetError(error_msg,
                    "cannot open loop adapter file: " + path.string());
  const std::streamoff size = in.tellg();
  if (size <= 0)
    return SetError(error_msg, "empty loop adapter file: " + path.string());
  out->resize(static_cast<std::size_t>(size));
  in.seekg(0, std::ios::beg);
  if (!in.read(reinterpret_cast<char*>(out->data()), size))
    return SetError(error_msg,
                    "failed reading loop adapter file: " + path.string());
  return true;
}

bool ResolveAdapterPaths(const std::string& raw_path,
                         std::filesystem::path* st_path,
                         std::filesystem::path* json_path,
                         std::string* error_msg) {
  const std::filesystem::path p(raw_path);
  if (std::filesystem::is_directory(p)) {
    const auto mlx_st = p / "loop_adapter_mlx.safetensors";
    const auto mlx_js = p / "loop_adapter_mlx.json";
    if (std::filesystem::exists(mlx_st) && std::filesystem::exists(mlx_js)) {
      *st_path = mlx_st;
      *json_path = mlx_js;
      return true;
    }
    const auto ckpt_st = p / "ckpt_best.safetensors";
    const auto ckpt_js = p / "ckpt_best.json";
    if (std::filesystem::exists(ckpt_st) && std::filesystem::exists(ckpt_js)) {
      *st_path = ckpt_st;
      *json_path = ckpt_js;
      return true;
    }
    return SetError(
        error_msg,
        "loop adapter directory missing loop_adapter_mlx.safetensors "
        "and loop_adapter_mlx.json: " +
            raw_path);
  }
  if (!std::filesystem::exists(p))
    return SetError(error_msg, "loop adapter path does not exist: " + raw_path);
  *st_path = p;
  auto js = p;
  js.replace_extension(".json");
  if (!std::filesystem::exists(js))
    return SetError(error_msg,
                    "missing sibling loop adapter JSON: " + js.string());
  *json_path = js;
  return true;
}

const json::Value* FindKey(const json::Value& obj, std::string_view key) {
  if (!obj.is_object())
    return nullptr;
  for (const auto& [k, v] : obj.members()) {
    if (k == key)
      return &v;
  }
  return nullptr;
}

std::uint32_t JsonUint(const json::Value& obj, std::string_view key,
                       std::uint32_t def) {
  const auto* v = FindKey(obj, key);
  if (v == nullptr || !v->is_number())
    return def;
  const double d = v->as_double(static_cast<double>(def));
  return d >= 0.0 ? static_cast<std::uint32_t>(d) : def;
}

bool JsonBool(const json::Value& obj, std::string_view key, bool def) {
  const auto* v = FindKey(obj, key);
  return (v != nullptr && v->is_bool()) ? v->as_bool(def) : def;
}

std::string JsonString(const json::Value& obj, std::string_view key,
                       std::string_view def) {
  const auto* v = FindKey(obj, key);
  return (v != nullptr && v->is_string()) ? v->str() : std::string(def);
}

std::size_t AlignUp(std::size_t value, std::size_t align) {
  return (value + align - 1) & ~(align - 1);
}

}  // namespace

DeviceLoopAdapter::~DeviceLoopAdapter() {
  if (device_buf_ != nullptr) {
    (void)hipFree(device_buf_);
    device_buf_ = nullptr;
  }
}

const DeviceLoopAdapter::LayerMixer* DeviceLoopAdapter::FindMixer(
    std::uint32_t layer_id) const noexcept {
  for (const auto& m : mixers_) {
    if (m.layer_id == layer_id)
      return &m;
  }
  return nullptr;
}

const DeviceLoopAdapter::LayerLora* DeviceLoopAdapter::FindLora(
    std::uint32_t pass_idx, std::uint32_t layer_id) const noexcept {
  if (pass_idx >= 1 && layer_id >= schedule_.core_start &&
      layer_id < schedule_.core_end && !core_loras_.empty()) {
    const std::size_t pidx =
        std::min<std::size_t>(pass_idx - 1, core_loras_.size() - 1);
    if (layer_id < core_loras_[pidx].size() &&
        core_loras_[pidx][layer_id].has_any) {
      return &core_loras_[pidx][layer_id];
    }
    return nullptr;
  }
  if (layer_id >= schedule_.core_end && layer_id < coda_loras_.size() &&
      coda_loras_[layer_id].has_any) {
    return &coda_loras_[layer_id];
  }
  return nullptr;
}

std::unique_ptr<DeviceLoopAdapter> DeviceLoopAdapter::Load(
    const std::string& path, std::uint32_t loop_passes, const Config& config,
    std::string* error_msg) {
  if (loop_passes < 1 || loop_passes > 8) {
    SetError(error_msg, "loop_passes must be in 1..8");
    return nullptr;
  }
  std::filesystem::path st_path;
  std::filesystem::path js_path;
  if (!ResolveAdapterPaths(path, &st_path, &js_path, error_msg))
    return nullptr;

  std::vector<std::byte> js_bytes;
  if (!ReadWholeFile(js_path, &js_bytes, error_msg))
    return nullptr;
  json::Value meta;
  try {
    meta = json::parse(std::string_view(
        reinterpret_cast<const char*>(js_bytes.data()), js_bytes.size()));
  } catch (const std::exception& e) {
    SetError(error_msg, std::string("invalid loop adapter JSON: ") + e.what());
    return nullptr;
  }

  const std::uint32_t core_start = JsonUint(meta, "core_start", 12);
  const std::uint32_t core_end = JsonUint(meta, "core_end", 28);
  const std::uint32_t hc_count = JsonUint(meta, "hc_count", config.hc_count);
  const std::uint32_t hidden =
      JsonUint(meta, "hidden_size", config.hidden_size);
  const bool delta_rms = JsonBool(meta, "delta_rms_match", true);
  const std::string s_hat_mode = JsonString(meta, "s_hat_mode", "rms_match");
  const std::string mixer_src = JsonString(meta, "mixer_source", "core_exit");
  const std::uint32_t meta_passes = JsonUint(meta, "num_passes", 3);

  if (hc_count != config.hc_count || hidden != config.hidden_size) {
    SetError(error_msg, "loop adapter geometry does not match model");
    return nullptr;
  }
  if (core_start == 0 || core_start >= core_end ||
      core_end > config.num_layers) {
    SetError(error_msg, "loop adapter core_start/core_end out of range");
    return nullptr;
  }
  if (mixer_src != "core_exit") {
    SetError(error_msg, "unsupported loop adapter mixer_source: " + mixer_src);
    return nullptr;
  }

  std::vector<std::uint32_t> mixer_layers;
  if (const auto* arr = FindKey(meta, "mixer_layers");
      arr != nullptr && arr->is_array()) {
    for (const auto& el : arr->items()) {
      if (el.is_number())
        mixer_layers.push_back(static_cast<std::uint32_t>(el.as_double(0.0)));
    }
  }

  std::vector<std::byte> st_bytes;
  if (!ReadWholeFile(st_path, &st_bytes, error_msg))
    return nullptr;

  safetensors::Header hdr;
  try {
    hdr = safetensors::Parse(st_bytes);
  } catch (const std::exception& e) {
    SetError(error_msg,
             std::string("invalid loop adapter safetensors: ") + e.what());
    return nullptr;
  }

  std::unordered_map<std::string, const safetensors::Tensor*> by_name;
  for (const auto& t : hdr.tensors)
    by_name.emplace(t.name, &t);

  auto find_tensor =
      [&](const std::string& name) -> const safetensors::Tensor* {
    const auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : it->second;
  };

  const auto* t_entry_a = find_tensor("workspace_entry.entry_a_t");
  const auto* t_entry_b = find_tensor("workspace_entry.entry_b_t");
  const auto* t_norm_a = find_tensor("workspace_entry.norm_a.weight");
  const auto* t_norm_s = find_tensor("workspace_entry.norm_s.weight");
  if (!t_entry_a || !t_entry_b || !t_norm_a || !t_norm_s) {
    SetError(
        error_msg,
        "loop adapter missing workspace_entry tensors (expected pre-folded "
        "mlx/sushi safetensors format)");
    return nullptr;
  }
  if (t_entry_a->shape.size() != 2 || t_entry_b->shape.size() != 2 ||
      t_entry_a->dtype != safetensors::Dtype::kBF16 ||
      t_entry_b->dtype != safetensors::Dtype::kBF16 ||
      t_norm_a->dtype != safetensors::Dtype::kF32 ||
      t_norm_s->dtype != safetensors::Dtype::kF32) {
    SetError(error_msg, "unexpected workspace_entry tensor dtypes/shapes");
    return nullptr;
  }

  const std::uint32_t hc_dim = hc_count * hidden;
  const std::uint32_t rank = static_cast<std::uint32_t>(t_entry_a->shape[1]);
  if (t_entry_a->shape[0] != 2ULL * hc_dim || t_entry_b->shape[0] != rank ||
      t_entry_b->shape[1] != hc_dim) {
    SetError(error_msg, "workspace_entry projection shape mismatch");
    return nullptr;
  }

  auto adapter = std::unique_ptr<DeviceLoopAdapter>(new DeviceLoopAdapter());
  adapter->schedule_ = LoopSchedule{core_start, core_end, loop_passes};
  adapter->sha256_ = crypto::Sha256Hex(std::span<const unsigned char>(
      reinterpret_cast<const unsigned char*>(st_bytes.data()),
      st_bytes.size()));
  adapter->rank_ = rank;
  adapter->hc_count_ = hc_count;
  adapter->hidden_size_ = hidden;
  adapter->delta_rms_match_ = delta_rms;
  adapter->s_hat_rms_match_ = (s_hat_mode == "rms_match");

  // Stage all required tensors into one contiguous host buffer, then copy once.
  std::vector<std::byte> host_stage;
  struct PendingCopy {
    std::size_t offset = 0;
    const void** dst_ptr = nullptr;
  };
  std::vector<PendingCopy> fixups;

  auto stage_tensor = [&](const safetensors::Tensor* t,
                          const void** dst_ptr) -> bool {
    if (t == nullptr)
      return false;
    const std::size_t nbytes = static_cast<std::size_t>(t->end - t->begin);
    const std::size_t off = AlignUp(host_stage.size(), 256);
    host_stage.resize(off + nbytes);
    std::memcpy(host_stage.data() + off,
                st_bytes.data() + hdr.payload_offset + t->begin, nbytes);
    fixups.push_back({off, dst_ptr});
    return true;
  };

  auto stage_f32_or_tanh = [&](const std::string& pref_key,
                               const std::string& fallback_key,
                               const float** dst_ptr) -> bool {
    const auto* t = find_tensor(pref_key);
    if (t == nullptr)
      t = find_tensor(fallback_key);
    if (t == nullptr || t->dtype != safetensors::Dtype::kF32) {
      SetError(error_msg, "missing F32 tensor: " + pref_key);
      return false;
    }
    return stage_tensor(t, reinterpret_cast<const void**>(dst_ptr));
  };

  stage_tensor(t_norm_a,
               reinterpret_cast<const void**>(&adapter->entry_norm_a_));
  stage_tensor(t_norm_s,
               reinterpret_cast<const void**>(&adapter->entry_norm_s_));
  stage_tensor(t_entry_a, &adapter->entry_a_t_);
  stage_tensor(t_entry_b, &adapter->entry_b_t_);

  // Determine how many extra passes exist in the safetensors file (pass.1,
  // pass.2, ...).
  std::uint32_t max_file_pass = 0;
  for (std::uint32_t p = 1; p <= std::max(meta_passes, loop_passes); ++p) {
    if (find_tensor("pass." + std::to_string(p) + ".workspace_entry.gs_tanh") !=
        nullptr) {
      max_file_pass = p;
    }
  }
  if (loop_passes > 1 && max_file_pass == 0) {
    SetError(error_msg, "loop adapter has no pass.1.workspace_entry.gs_tanh");
    return nullptr;
  }

  const std::uint32_t extra_passes = loop_passes > 1 ? loop_passes - 1 : 1;
  adapter->entry_passes_.resize(extra_passes);
  for (std::uint32_t idx = 0; idx < extra_passes; ++idx) {
    const std::uint32_t fp =
        std::min(idx + 1, std::max<std::uint32_t>(max_file_pass, 1));
    const std::string pfx = "pass." + std::to_string(fp) + ".workspace_entry.";
    if (!stage_f32_or_tanh(pfx + "gs_tanh", pfx + "gs_tanh",
                           &adapter->entry_passes_[idx].gs_tanh) ||
        !stage_f32_or_tanh(delta_rms ? pfx + "gm_tanh" : pfx + "gm", pfx + "gm",
                           &adapter->entry_passes_[idx].gm_eff)) {
      return nullptr;
    }
  }

  adapter->mixers_.resize(mixer_layers.size());
  for (std::size_t mi = 0; mi < mixer_layers.size(); ++mi) {
    const std::uint32_t lid = mixer_layers[mi];
    auto& m = adapter->mixers_[mi];
    m.layer_id = lid;
    const std::string mpfx = "mixer." + std::to_string(lid) + ".";
    const auto* t_mn = find_tensor(mpfx + "norm.weight");
    const auto* t_ma = find_tensor(mpfx + "mix_a_t");
    const auto* t_mb = find_tensor(mpfx + "mix_b_t");
    if (!t_mn || !t_ma || !t_mb || t_mn->dtype != safetensors::Dtype::kF32 ||
        t_ma->dtype != safetensors::Dtype::kBF16 ||
        t_mb->dtype != safetensors::Dtype::kBF16) {
      SetError(error_msg, "missing or invalid mixer tensors for layer " +
                              std::to_string(lid));
      return nullptr;
    }
    stage_tensor(t_mn, reinterpret_cast<const void**>(&m.norm_w));
    stage_tensor(t_ma, &m.mix_a_t);
    stage_tensor(t_mb, &m.mix_b_t);
    m.passes.resize(extra_passes);
    for (std::uint32_t idx = 0; idx < extra_passes; ++idx) {
      const std::uint32_t fp =
          std::min(idx + 1, std::max<std::uint32_t>(max_file_pass, 1));
      const std::string ppfx =
          "pass." + std::to_string(fp) + ".mixer." + std::to_string(lid) + ".";
      if (!stage_f32_or_tanh(delta_rms ? ppfx + "gamma_tanh" : ppfx + "gamma",
                             ppfx + "gamma", &m.passes[idx].gamma_eff) ||
          !stage_f32_or_tanh(delta_rms ? ppfx + "one_plus_dkappa_tanh"
                                       : ppfx + "one_plus_dkappa",
                             ppfx + "one_plus_dkappa",
                             &m.passes[idx].one_plus_dkappa_eff)) {
        return nullptr;
      }
    }
  }

  auto try_stage_lora = [&](const std::string& pfx, LoraPair* out,
                            bool* any_flag) -> bool {
    const auto* ta = find_tensor(pfx + ".a_t");
    const auto* tb = find_tensor(pfx + ".b_eff_t");
    if (ta == nullptr || tb == nullptr)
      return true;
    if (ta->shape.size() != 2 || tb->shape.size() != 2 ||
        ta->dtype != safetensors::Dtype::kBF16 ||
        tb->dtype != safetensors::Dtype::kBF16 ||
        ta->shape[1] != tb->shape[0] || ta->shape[1] > 128) {
      SetError(error_msg, "invalid LoRA tensor shape/dtype for " + pfx);
      return false;
    }
    out->in_dim = static_cast<std::uint32_t>(ta->shape[0]);
    out->rank = static_cast<std::uint32_t>(ta->shape[1]);
    out->out_dim = static_cast<std::uint32_t>(tb->shape[1]);
    stage_tensor(ta, &out->a_t);
    stage_tensor(tb, &out->b_eff_t);
    *any_flag = true;
    return true;
  };

  auto load_layer_lora = [&](const std::string& base_pfx,
                             LayerLora* dst) -> bool {
    bool any = false;
    const bool ok =
        try_stage_lora(base_pfx + "linear_attn.in_proj_qkv", &dst->ssm_qkv,
                       &any) &&
        try_stage_lora(base_pfx + "linear_attn.in_proj_z", &dst->ssm_z, &any) &&
        try_stage_lora(base_pfx + "linear_attn.in_proj_a", &dst->ssm_a, &any) &&
        try_stage_lora(base_pfx + "linear_attn.in_proj_b", &dst->ssm_b, &any) &&
        try_stage_lora(base_pfx + "linear_attn.out_proj", &dst->ssm_out,
                       &any) &&
        try_stage_lora(base_pfx + "self_attn.q_proj", &dst->attn_q, &any) &&
        try_stage_lora(base_pfx + "self_attn.k_proj", &dst->attn_k, &any) &&
        try_stage_lora(base_pfx + "self_attn.v_proj", &dst->attn_v, &any) &&
        try_stage_lora(base_pfx + "self_attn.o_proj", &dst->attn_out, &any) &&
        try_stage_lora(base_pfx + "mlp.gate.lora_proj", &dst->mlp_gate, &any) &&
        try_stage_lora(base_pfx + "mlp.shared_expert.gate_proj",
                       &dst->shexp_gate, &any) &&
        try_stage_lora(base_pfx + "mlp.shared_expert.up_proj", &dst->shexp_up,
                       &any) &&
        try_stage_lora(base_pfx + "mlp.shared_expert.down_proj",
                       &dst->shexp_down, &any);
    dst->has_any = any;
    return ok;
  };

  adapter->core_loras_.resize(extra_passes);
  for (std::uint32_t idx = 0; idx < extra_passes; ++idx) {
    adapter->core_loras_[idx].resize(config.num_layers);
    const std::uint32_t fp =
        std::min(idx + 1, std::max<std::uint32_t>(max_file_pass, 1));
    for (std::uint32_t lid = core_start; lid < core_end; ++lid) {
      const std::string pfx =
          "pass." + std::to_string(fp) + ".layers." + std::to_string(lid) + ".";
      if (!load_layer_lora(pfx, &adapter->core_loras_[idx][lid]))
        return nullptr;
    }
  }
  adapter->coda_loras_.resize(config.num_layers);
  for (std::uint32_t lid = core_end; lid < config.num_layers; ++lid) {
    const std::string pfx = "coda.layers." + std::to_string(lid) + ".";
    if (!load_layer_lora(pfx, &adapter->coda_loras_[lid]))
      return nullptr;
  }

  const hipError_t alloc_err =
      hipMalloc(&adapter->device_buf_, host_stage.size());
  if (alloc_err != hipSuccess) {
    SetError(error_msg, std::string("hipMalloc for loop adapter failed: ") +
                            hipGetErrorString(alloc_err));
    return nullptr;
  }
  const hipError_t copy_err =
      hipMemcpy(adapter->device_buf_, host_stage.data(), host_stage.size(),
                hipMemcpyHostToDevice);
  if (copy_err != hipSuccess) {
    SetError(error_msg, std::string("hipMemcpy for loop adapter failed: ") +
                            hipGetErrorString(copy_err));
    return nullptr;
  }

  auto* base = static_cast<std::byte*>(adapter->device_buf_);
  for (const auto& f : fixups)
    *f.dst_ptr = base + f.offset;

  return adapter;
}

}  // namespace gufo::models::qwen4exp::rocm
