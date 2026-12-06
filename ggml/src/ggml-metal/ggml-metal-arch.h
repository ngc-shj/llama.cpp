// The Metal side of a model architecture under arch/<name>/ (see FORK.md): its fusions, their encoders and kernels.
//
// A fusion of a subgraph that only one model builds lives in arch/<name>/*.cpp and registers at load time:
//   static const bool registered = ggml_metal_register_fusion({ ops, outs, check, encode, keep_alive });
// Its kernels go in arch/<name>/<name>.metal (a library of its own, found by kernel name with
// ggml_metal_library_get_pipeline_named()), their arguments in arch/<name>/<name>-impl.h.
// (a static build must link the Metal backend whole, or the unreferenced registrations are dropped)

#pragma once

#include "ggml-metal-fusion.h"
#include "ggml-metal-ops-impl.h"

#include <vector>

typedef bool (*ggml_metal_fusion_check_fn)(
        const struct ggml_metal_fusion   * fusion,
        const struct ggml_tensor * const * nodes,
        const struct ggml_cgraph         * gf,
        const int                        * node_idxs,
              int                          idx,
              ggml_metal_fusion_mode       mode);

// encodes the n_fuse nodes from idx (positions of the non-empty nodes, see ggml_metal_op::node()), returns n_fuse
typedef int (*ggml_metal_fusion_encode_fn)(ggml_metal_op_t ctx, int idx, int n_fuse);

struct ggml_metal_fusion_desc {
    std::vector<ggml_op> ops_all; // the raw op sequence, empty nodes (views, reshapes) included
    std::vector<int>     outs;    // additional fused outputs, relative to the non-empty ops

    // the only validator of a match: nothing of the generic element-wise chain checks applies (see
    // ggml_metal_fusion_uses_confined() for the uses of the intermediate nodes)
    ggml_metal_fusion_check_fn  check;
    ggml_metal_fusion_encode_fn encode;

    // the encoder reads sources of early nodes after later nodes of the group would have run: every node and source
    // of the group stays allocated until its last node
    bool keep_alive;
};

bool ggml_metal_register_fusion(const ggml_metal_fusion_desc & desc);

// the uses of the graph node at raw index t: each one is a node of the fused group or an empty node (view, reshape)
// whose own uses are, all of them between t and the raw index hi
bool ggml_metal_fusion_uses_confined(
        const ggml_cgraph * gf, int t, int hi, const ggml_tensor * const * fused, int n_fused);
