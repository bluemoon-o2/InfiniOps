#ifndef INFINI_OPS_ASCEND_SPECULATIVE_MASK_REJECTED_SLOTS_KERNEL_H_
#define INFINI_OPS_ASCEND_SPECULATIVE_MASK_REJECTED_SLOTS_KERNEL_H_

#include <stdexcept>

#include "base/speculative_mask_rejected_slots.h"
#include "operator.h"

#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_speculative_mask_rejected_slots.h"
#include "native/ascend/error_.h"
#endif

namespace infini::ops {

template <>
class Operator<SpeculativeMaskRejectedSlots, Device::Type::kAscend, 0>
    : public SpeculativeMaskRejectedSlots {
 public:
  static bool supports(Tensor output, const Tensor slots,
                       const Tensor accepted_counts) {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    const auto device = slots.device();
    return device.type() == Device::Type::kAscend &&
           accepted_counts.device() == device && output.device() == device &&
           accepted_counts.ndim() == 1 && accepted_counts.numel() > 0 &&
           accepted_counts.dtype() == DataType::kInt32 &&
           accepted_counts.IsContiguous() && slots.IsContiguous() &&
           output.IsContiguous() && slots.dtype() == DataType::kInt64 &&
           output.dtype() == DataType::kInt64 &&
           output.shape() == slots.shape() &&
           slots.shape() == Tensor::Shape{2 * accepted_counts.numel()};
#else
    return false;
#endif
  }

  Operator(Tensor output, const Tensor slots, const Tensor accepted_counts)
      : SpeculativeMaskRejectedSlots(output, slots, accepted_counts) {
    if (!supports(output, slots, accepted_counts)) {
      throw std::invalid_argument("unsupported Ascend speculative slot layout");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor output, const Tensor slots,
                  const Tensor accepted_counts) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    ascend::CheckAcl(aclrtlaunch_speculative_mask_rejected_slots(
                         1, static_cast<aclrtStream>(stream_), output.data(),
                         const_cast<void*>(slots.data()),
                         const_cast<void*>(accepted_counts.data()),
                         static_cast<int64_t>(accepted_counts.numel())),
                     "Ascend speculative slot mask");
#else
    throw std::runtime_error("Ascend speculative slot mask requires AscendC");
#endif
  }
};

}  // namespace infini::ops

#endif
