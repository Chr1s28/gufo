#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_LOOP_ADAPTER_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_LOOP_ADAPTER_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/loop_schedule.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace gufo::models::qwen4exp::rocm {

/// GPU-resident Open-Channel v4 pure-recurrence loop adapter (zero layer
/// LoRAs). Holds HCWorkspaceEntry (before `core_start`) and per-layer
/// HCCrossPassMixers for passes `p = 1 .. passes - 1`, folded at load time so
/// decode graphs have no dynamic indexing.
class DeviceLoopAdapter {
public:
  struct PassEntryGates {
    const float* gs_tanh = nullptr;  // [hc_count, hidden_size]
    const float* gm_eff = nullptr;   // [hc_count, hidden_size]
  };

  struct PassMixerGates {
    const float* gamma_eff = nullptr;            // [hc_count, hidden_size]
    const float* one_plus_dkappa_eff = nullptr;  // [hc_count, hidden_size]
  };

  struct LayerMixer {
    std::uint32_t layer_id = 0;
    const float* norm_w = nullptr;       // [hc_count, hidden_size] F32
    const void* mix_a_t = nullptr;       // [hc_dim, rank] BF16
    const void* mix_b_t = nullptr;       // [rank, hc_dim] BF16
    std::vector<PassMixerGates> passes;  // indexed by pass_idx - 1 (0..T-2)
  };

  struct LoraPair {
    const void* a_t = nullptr;      // [in_dim, rank] BF16
    const void* b_eff_t = nullptr;  // [rank, out_dim] BF16
    std::uint32_t in_dim = 0;
    std::uint32_t out_dim = 0;
    std::uint32_t rank = 0;
    [[nodiscard]] bool empty() const noexcept {
      return a_t == nullptr || b_eff_t == nullptr;
    }
  };

  struct LayerLora {
    LoraPair ssm_qkv;
    LoraPair ssm_z;
    LoraPair ssm_a;
    LoraPair ssm_b;
    LoraPair ssm_out;
    LoraPair attn_q;
    LoraPair attn_k;
    LoraPair attn_v;
    LoraPair attn_out;
    LoraPair mlp_gate;
    LoraPair shexp_gate;
    LoraPair shexp_up;
    LoraPair shexp_down;
    bool has_any = false;
    [[nodiscard]] bool any_ssm_in() const noexcept {
      return !ssm_qkv.empty() || !ssm_z.empty();
    }
    [[nodiscard]] bool any_ssm_ab() const noexcept {
      return !ssm_a.empty() || !ssm_b.empty();
    }
    [[nodiscard]] bool any_attn_qkv() const noexcept {
      return !attn_q.empty() || !attn_k.empty() || !attn_v.empty();
    }
    [[nodiscard]] bool any_shexp() const noexcept {
      return !shexp_gate.empty() || !shexp_up.empty() || !shexp_down.empty();
    }
  };

  ~DeviceLoopAdapter();
  DeviceLoopAdapter(const DeviceLoopAdapter&) = delete;
  DeviceLoopAdapter& operator=(const DeviceLoopAdapter&) = delete;

  /// Loads a loop adapter directory or `.safetensors` file (with sibling JSON),
  /// validates against `config`, computes its SHA-256 fingerprint, and uploads
  /// all tensors to the active HIP device.
  static std::unique_ptr<DeviceLoopAdapter> Load(const std::string& path,
                                                 std::uint32_t loop_passes,
                                                 const Config& config,
                                                 std::string* error_msg);

  [[nodiscard]] const LoopSchedule& schedule() const noexcept {
    return schedule_;
  }
  [[nodiscard]] const std::string& sha256() const noexcept { return sha256_; }
  [[nodiscard]] std::uint32_t rank() const noexcept { return rank_; }
  [[nodiscard]] std::uint32_t hc_count() const noexcept { return hc_count_; }
  [[nodiscard]] std::uint32_t hidden_size() const noexcept {
    return hidden_size_;
  }
  [[nodiscard]] bool delta_rms_match() const noexcept {
    return delta_rms_match_;
  }
  [[nodiscard]] bool s_hat_rms_match() const noexcept {
    return s_hat_rms_match_;
  }

  // WorkspaceEntry weights (before core_start on pass p >= 1).
  [[nodiscard]] const float* entry_norm_a() const noexcept {
    return entry_norm_a_;
  }
  [[nodiscard]] const float* entry_norm_s() const noexcept {
    return entry_norm_s_;
  }
  [[nodiscard]] const void* entry_a_t() const noexcept { return entry_a_t_; }
  [[nodiscard]] const void* entry_b_t() const noexcept { return entry_b_t_; }
  [[nodiscard]] const PassEntryGates& entry_pass(
      std::uint32_t pass_idx) const noexcept {
    const std::size_t idx =
        pass_idx > 0
            ? std::min<std::size_t>(pass_idx - 1, entry_passes_.size() - 1)
            : 0;
    return entry_passes_[idx];
  }

  /// Returns the mixer for physical layer `layer_id`, or nullptr if none.
  [[nodiscard]] const LayerMixer* FindMixer(
      std::uint32_t layer_id) const noexcept;

  [[nodiscard]] bool HasMixer(std::uint32_t layer_id) const noexcept {
    return FindMixer(layer_id) != nullptr;
  }

  /// Returns active Core (`pass_idx >= 1`) or Coda (`layer_id >= core_end`)
  /// LoRA weights for `(pass_idx, layer_id)`, or nullptr if none.
  [[nodiscard]] const LayerLora* FindLora(
      std::uint32_t pass_idx, std::uint32_t layer_id) const noexcept;

private:
  DeviceLoopAdapter() = default;

  LoopSchedule schedule_{};
  std::string sha256_;
  std::uint32_t rank_ = 128;
  std::uint32_t hc_count_ = 4;
  std::uint32_t hidden_size_ = 2048;
  bool delta_rms_match_ = true;
  bool s_hat_rms_match_ = true;

  void* device_buf_ = nullptr;
  const float* entry_norm_a_ = nullptr;
  const float* entry_norm_s_ = nullptr;
  const void* entry_a_t_ = nullptr;
  const void* entry_b_t_ = nullptr;
  std::vector<PassEntryGates> entry_passes_;
  std::vector<LayerMixer> mixers_;
  std::vector<std::vector<LayerLora>> core_loras_;  // [pass_idx - 1][layer_id]
  std::vector<LayerLora> coda_loras_;               // [layer_id]
};

/// Launches HCWorkspaceEntry on pass `pass_idx >= 1`:
///   out = anchor + gs_tanh * (s_hat - anchor) + gm_eff * delta_matched
/// `cat_buf` needs `2 * n_tokens * hc_dim` floats; `s_hat_buf` needs
/// `n_tokens * hc_dim` floats; `rank_buf` needs `n_tokens * rank` floats;
/// `delta_buf` needs `n_tokens * hc_dim` floats; `rms_a_buf` needs
/// `n_tokens * hc_count` floats.
void LaunchLoopWorkspaceEntry(const DeviceLoopAdapter& adapter,
                              std::uint32_t pass_idx, const float* anchor,
                              const float* s_prev, float* out, float* cat_buf,
                              float* s_hat_buf, float* rank_buf,
                              float* delta_buf, float* rms_a_buf,
                              std::uint32_t n_tokens, hipStream_t stream);

/// Launches HCCrossPassMixer on pass `pass_idx >= 1` for physical `layer_id`:
///   out = one_plus_dkappa_eff * x + gamma_eff * delta_matched
/// `norm_buf` needs `n_tokens * hc_dim` floats; `rank_buf` needs
/// `n_tokens * rank` floats; `delta_buf` needs `n_tokens * hc_dim` floats.
void LaunchLoopCrossPassMixer(const DeviceLoopAdapter& adapter,
                              const DeviceLoopAdapter::LayerMixer& mixer,
                              std::uint32_t pass_idx, const float* x,
                              const float* s_prev, float* out, float* norm_buf,
                              float* rank_buf, float* delta_buf,
                              std::uint32_t n_tokens, hipStream_t stream);

/// Adds low-rank BF16 LoRA delta `(x @ a_t) @ b_eff_t` in-place into
/// `out[tok * out_stride + out_offset .. + out_dim)`.
/// `rank_buf` needs `n_tokens * lora.rank` floats.
void LaunchLoopLoraAdd(const DeviceLoopAdapter::LoraPair& lora, const float* x,
                       float* out, std::uint32_t out_offset,
                       std::uint32_t out_stride, float* rank_buf,
                       std::uint32_t n_tokens, hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_LOOP_ADAPTER_HPP_
