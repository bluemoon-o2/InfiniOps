#ifndef INFINI_OPS_NVIDIA_ROTARY_EMBEDDING_STAGED_H_
#define INFINI_OPS_NVIDIA_ROTARY_EMBEDDING_STAGED_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/rotary_embedding/kernel.h"

namespace infini::ops {

// Matches the intermediate dtype rounding of HF apply_rotary_pos_emb.
template <>
class Operator<RotaryEmbedding, Device::Type::kNvidia, 1>
    : public CudaRotaryEmbedding<Runtime<Device::Type::kNvidia>, true> {
 public:
  using CudaRotaryEmbedding<Runtime<Device::Type::kNvidia>, true>::CudaRotaryEmbedding;
};

}  // namespace infini::ops
#endif
