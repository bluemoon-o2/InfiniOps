#ifndef INFINI_OPS_ASCEND_SPECULATIVE_PREPARE_INPUTS_KERNEL_H_
#define INFINI_OPS_ASCEND_SPECULATIVE_PREPARE_INPUTS_KERNEL_H_

#include <stdexcept>

#include "base/speculative_prepare_inputs.h"
#include "operator.h"

#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_speculative_prepare_inputs.h"
#include "native/ascend/error_.h"
#endif

namespace infini::ops {

template <>
class Operator<SpeculativePrepareInputs, Device::Type::kAscend, 0>
    : public SpeculativePrepareInputs {
 public:
  static bool supports(Tensor indices, Tensor rejected,
                       const Tensor cumulative_drafts,
                       const Tensor valid_counts, const Tensor query_offsets) {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    const auto device = valid_counts.device();
    const auto requests = valid_counts.numel();
    return device.type() == Device::Type::kAscend && requests > 0 &&
           is_vector(indices, device, requests) &&
           is_vector(rejected, device, requests) &&
           is_vector(cumulative_drafts, device, requests) &&
           is_vector(valid_counts, device, requests) &&
           is_vector(query_offsets, device, requests + 1);
#else
    return false;
#endif
  }

  Operator(Tensor indices, Tensor rejected, const Tensor cumulative_drafts,
           const Tensor valid_counts, const Tensor query_offsets)
      : SpeculativePrepareInputs(indices, rejected, cumulative_drafts,
                                 valid_counts, query_offsets) {
    if (!supports(indices, rejected, cumulative_drafts, valid_counts,
                  query_offsets)) {
      throw std::invalid_argument(
          "unsupported Ascend speculative draft inputs");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor indices, Tensor rejected,
                  const Tensor cumulative_drafts, const Tensor valid_counts,
                  const Tensor query_offsets) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    ascend::CheckAcl(
        aclrtlaunch_speculative_prepare_inputs(
            1, static_cast<aclrtStream>(stream_), indices.data(),
            rejected.data(), const_cast<void*>(cumulative_drafts.data()),
            const_cast<void*>(valid_counts.data()),
            const_cast<void*>(query_offsets.data()),
            static_cast<int64_t>(valid_counts.numel())),
        "Ascend speculative draft inputs");
#else
    throw std::runtime_error("Ascend speculative draft inputs require AscendC");
#endif
  }

 private:
  static bool is_vector(const Tensor& tensor, Device device, size_t size) {
    return tensor.device() == device && tensor.dtype() == DataType::kInt32 &&
           tensor.ndim() == 1 && tensor.numel() == size &&
           tensor.IsContiguous();
  }
};

}  // namespace infini::ops

#endif
