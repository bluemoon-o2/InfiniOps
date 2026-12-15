#ifndef INFINI_OPS_ASCEND_SPECULATIVE_PREPARE_SINGLE_DRAFT_KERNEL_H_
#define INFINI_OPS_ASCEND_SPECULATIVE_PREPARE_SINGLE_DRAFT_KERNEL_H_

#include <stdexcept>

#include "base/speculative_prepare_single_draft.h"
#include "operator.h"

#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_speculative_prepare_single_draft.h"
#include "native/ascend/error_.h"
#endif

namespace infini::ops {

template <>
class Operator<SpeculativePrepareSingleDraft, Device::Type::kAscend, 0>
    : public SpeculativePrepareSingleDraft {
 public:
  static bool supports(Tensor masked_slots, Tensor indices, const Tensor slots,
                       const Tensor input_ids, const Tensor target_ids) {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    const auto device = slots.device();
    const auto requests = indices.numel();
    const auto row_shape = Tensor::Shape{2 * requests};
    auto is_vector = [&](const Tensor& tensor, DataType dtype,
                         const Tensor::Shape& shape) {
      return tensor.device() == device && tensor.dtype() == dtype &&
             tensor.shape() == shape && tensor.IsContiguous();
    };
    return device.type() == Device::Type::kAscend && requests > 0 &&
           requests <= 16 &&
           is_vector(indices, DataType::kInt32, Tensor::Shape{requests}) &&
           is_vector(masked_slots, DataType::kInt64, row_shape) &&
           is_vector(slots, DataType::kInt64, row_shape) &&
           is_vector(input_ids, DataType::kInt64, row_shape) &&
           is_vector(target_ids, DataType::kInt64, row_shape);
#else
    return false;
#endif
  }

  Operator(Tensor masked_slots, Tensor indices, const Tensor slots,
           const Tensor input_ids, const Tensor target_ids)
      : SpeculativePrepareSingleDraft(masked_slots, indices, slots, input_ids,
                                      target_ids) {
    if (!supports(masked_slots, indices, slots, input_ids, target_ids)) {
      throw std::invalid_argument("unsupported single-draft input layout");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor masked_slots, Tensor indices, const Tensor slots,
                  const Tensor input_ids,
                  const Tensor target_ids) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    ascend::CheckAcl(
        aclrtlaunch_speculative_prepare_single_draft(
            1, static_cast<aclrtStream>(stream_), masked_slots.data(),
            indices.data(), const_cast<void*>(slots.data()),
            const_cast<void*>(input_ids.data()),
            const_cast<void*>(target_ids.data()),
            static_cast<int64_t>(indices.numel())),
        "Ascend single-draft input preparation");
#else
    throw std::runtime_error(
        "Ascend single-draft preparation requires AscendC");
#endif
  }
};

}  // namespace infini::ops

#endif
