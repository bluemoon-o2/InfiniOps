#ifndef INFINI_OPS_BASE_SPECULATIVE_PREPARE_INPUTS_H_
#define INFINI_OPS_BASE_SPECULATIVE_PREPARE_INPUTS_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// Compute the last valid query row and rejected draft count per request.
// Query offsets are exclusive; cumulative_drafts contains inclusive counts.
class SpeculativePrepareInputs : public Operator<SpeculativePrepareInputs> {
 public:
  static constexpr bool kAutomaticDefault = true;

  SpeculativePrepareInputs(Tensor indices, Tensor rejected,
                           const Tensor cumulative_drafts,
                           const Tensor valid_counts,
                           const Tensor query_offsets) {}

  virtual void operator()(Tensor indices, Tensor rejected,
                          const Tensor cumulative_drafts,
                          const Tensor valid_counts,
                          const Tensor query_offsets) const = 0;
};

}  // namespace infini::ops

#endif
