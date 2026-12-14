#pragma once

#include "operator.h"

namespace infini::ops {

class DequantSwigluQuantDense : public Operator<DequantSwigluQuantDense> {
 public:
  static constexpr bool kAutomaticDefault = true;
  DequantSwigluQuantDense(Tensor packed, Tensor scale, const Tensor accumulator,
                          const Tensor weight_scale,
                          const Tensor activation_scale, double clamp) {}
  virtual void operator()(Tensor packed, Tensor scale, const Tensor accumulator,
                          const Tensor weight_scale,
                          const Tensor activation_scale,
                          double clamp) const = 0;
};

}  // namespace infini::ops
