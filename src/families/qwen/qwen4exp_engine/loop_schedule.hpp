#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_LOOP_SCHEDULE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_LOOP_SCHEDULE_HPP_

#include <cstdint>

#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace gufo::models::qwen4exp {

/// Maps virtual layer visits to physical trunk layers when a recurrent-depth
/// loop adapter re-runs [core_start, core_end) for `passes` iterations.
/// When `passes <= 1` (or `core_end <= core_start`), every visit equals its
/// physical layer index and `NumVisits(L) == L`.
struct LoopSchedule {
  std::uint32_t core_start = 0;
  std::uint32_t core_end = 0;
  std::uint32_t passes = 1;

  [[nodiscard]] bool Active() const noexcept {
    return passes > 1 && core_end > core_start;
  }

  [[nodiscard]] std::uint32_t CoreLayers() const noexcept {
    return core_end > core_start ? core_end - core_start : 0;
  }

  [[nodiscard]] std::uint32_t NumVisits(
      std::uint32_t num_layers) const noexcept {
    if (!Active())
      return num_layers;
    return num_layers + (passes - 1) * CoreLayers();
  }

  [[nodiscard]] std::uint32_t PhysOfVisit(std::uint32_t v) const noexcept {
    if (!Active() || v < core_start)
      return v;
    const std::uint32_t core = CoreLayers();
    const std::uint32_t looped_end = core_start + passes * core;
    if (v < looped_end)
      return core_start + (v - core_start) % core;
    return v - (passes - 1) * core;
  }

  /// 0-based pass index inside the looped core (`0 .. passes-1`); 0 outside.
  [[nodiscard]] std::uint32_t PassOfVisit(std::uint32_t v) const noexcept {
    if (!Active() || v < core_start)
      return 0;
    const std::uint32_t core = CoreLayers();
    const std::uint32_t looped_end = core_start + passes * core;
    if (v < looped_end)
      return (v - core_start) / core;
    return 0;
  }

  [[nodiscard]] bool IsCoreEntry(std::uint32_t v) const noexcept {
    if (!Active() || v < core_start)
      return false;
    const std::uint32_t core = CoreLayers();
    return v < core_start + passes * core && (v - core_start) % core == 0;
  }

  [[nodiscard]] bool IsCoreExit(std::uint32_t v) const noexcept {
    if (!Active() || v < core_start)
      return false;
    const std::uint32_t core = CoreLayers();
    return v < core_start + passes * core && (v - core_start + 1) % core == 0;
  }

  [[nodiscard]] std::uint32_t LinearVisits(const Config& c) const noexcept {
    const std::uint32_t n = NumVisits(c.num_layers);
    std::uint32_t count = 0;
    for (std::uint32_t v = 0; v < n; ++v)
      count += c.IsLinearLayer(PhysOfVisit(v)) ? 1u : 0u;
    return count;
  }

  [[nodiscard]] std::uint32_t AttentionVisits(const Config& c) const noexcept {
    return NumVisits(c.num_layers) - LinearVisits(c);
  }
};

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_LOOP_SCHEDULE_HPP_
