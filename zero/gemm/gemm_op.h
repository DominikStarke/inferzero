// The shared GEMM layer, Phase 1 (docs/design-shared-gemm.md 3.1, step 1; docs/plan-2026-11-30.md item 4): the
// description of one product (GemmOp), the routes today's code has (Route), the GPU kinds (Kind) and the catalogs that
// list each kind's routes (zero/gemm/catalog.h). Plain types, outside the Engine class; the layer itself, the calls
// the model files make, is a part of the Engine class (zero/gemm/layer.h).
// Phase 1 wraps today's kernels and choices unchanged: a GemmOp is run by the same functions the model files called
// before (matmul, gemv_gu, xw_gu_matmul, ...), so every result is bit for bit as before, with ARC_GEMM_SHARED on or off.
// The planner that chooses a route from the catalog comes with Phase 2.
#pragma once
#include "../clrt.h"  // (cl_mem)
#include <cstddef>
#include <cstdint>
#include <source_location>

struct GpuWeight;

namespace gemm {

// The GPU kinds, one list everywhere (design 6.0a point 4); the names are the kit's and scripts/options.tsv's labels
enum class Kind : int {
  XeLP,       // Iris Xe / UHD (Tiger, Alder, Raptor Lake; DG1)
  XeLPG,      // Meteor Lake, Arrow Lake-S / U without XMX (the laptop's 125H)
  XeLPGPlus,  // Arrow Lake-H's Arc 140T / 130T: 8-lane XMX
  Xe2LPG,     // Lunar Lake's Arc 140V / 130V
  Xe3LPG,     // Panther Lake's Arc B390 / B370
  XeHPG,      // Alchemist (A770, A750, A380, A-series Pro)
  Xe2HPG,     // Battlemage (B580, B570, Pro B50 / B60 / B65 / B70)
  XeHPC,      // Data Center GPU Max
  Count
};
inline const char* kind_name(Kind k) {
  switch (k) {
    case Kind::XeLP: return "igpu-xe-lp";
    case Kind::XeLPG: return "igpu-xe-lpg";
    case Kind::XeLPGPlus: return "igpu-140t";
    case Kind::Xe2LPG: return "igpu-xe2";
    case Kind::Xe3LPG: return "igpu-xe3";
    case Kind::XeHPG: return "alchemist";
    case Kind::Xe2HPG: return "b-series";
    case Kind::XeHPC: return "xe-hpc";
    default: return "?";
  }
}

// What a product is (design 3.1's helpers): a dense layer's matrix, a stacked or fused gate and up, one MoE part, or
// one of the f32 / bf16 products, or an encoder's f16 GEMM
enum class OpKind : int { Dense, GateUp, Experts, F32, F16 };

// Today's routes, each a branch of today's code (design 3.3's strategies before they are merged; docs/routes.md has
// every kernel's row). Recorded per launch while the layer runs a product, so the catalog's spill record (branch 5)
// and ARC_GEMM_PLAN name the route as well as the kernel
enum class Route : int {
  None,
  HostCpuGemv,  // matmul1: a matrix in host memory computed by the CPU (ARC_HOST_CPU, zero/xe2/engine_hostcpu.h)
  Gemv,         // matmul1, T = 1: decode.cl gemv / gemv_v (+ SPLITK, Q2F, host pieces)
  GemvGu,       // gemv_gu: gate and up in one gemv launch (ARC_GEMV_GU)
  GemvMt,       // matmul1, T 2-8: gemv_mt / gemv_mt_v
  H8,           // h8_matmul: the H8R GEMM (gemm_xw / gemm_xw8, or gemm.cl QTYPE 110 / 111)
  XwGu,         // xw_gu_matmul / xw_gu_matmul8: gate + up + SwiGLU in one wide-tile launch
  X16,          // x16_matmul: the f16 XMX GEMM (gemm_x16.cl, ARC_X16)
  Tile,         // matmul1, T > 8: gemm_kernel (gemm.cl DP4a or -DXMX, gemm_x8.cl on 8-lane XMX) on the W8 form
  ExpertSmall,  // layer_moe: the per-tile expert kernels (decode_moe.cl moe_gateup_q / moe_down_q)
  ExpertRg,     // moe_rg: the expert GEMM decoding the raw rows itself (+ RG_XMX, zero/xe2/engine_moe_xw.h)
  ExpertGemm,   // moe_gemm: decode_w8 then gemm.cl -DMOE_TILES (gemm_x8.cl on 8-lane XMX)
  ExpertTile,   // layer_moe, GSQ experts (not moe_std): moe.cl moe_gateup / moe_down over the tiles
  ExpertCpu,    // xcpu_run: expert-cache misses computed by the CPU (ARC_XCPU)
  F32,          // gemv_bf16 / gemv_f32 / hc_gemm_f32 / ink_mm_f32
  VitF16,       // the vision / audio encoders: ops_vit.cl vit_gemm_f16 on f16 rows
  Count
};
inline const char* route_name(Route r) {
  switch (r) {
    case Route::None: return "-";
    case Route::HostCpuGemv: return "host_cpu_gemv";
    case Route::Gemv: return "gemv";
    case Route::GemvGu: return "gemv_gu";
    case Route::GemvMt: return "gemv_mt";
    case Route::H8: return "h8";
    case Route::XwGu: return "xw_gu";
    case Route::X16: return "x16";
    case Route::Tile: return "tile";
    case Route::ExpertSmall: return "expert_small";
    case Route::ExpertRg: return "expert_rg";
    case Route::ExpertGemm: return "expert_gemm";
    case Route::ExpertTile: return "expert_tile";
    case Route::ExpertCpu: return "expert_cpu";
    case Route::F32: return "f32";
    case Route::VitF16: return "vit_f16";
    default: return "?";
  }
}

// One product (design 3.1). Phase 1 carries what today's calls take; the fields Phase 2's planner needs (batching,
// epilogue kinds, exactness) are added as the routes move
struct GemmOp {
  OpKind op = OpKind::Dense;
  const char* name = "";         // the profile's row (gemm_q, gemm_gate, ...)
  const GpuWeight* w = nullptr;  // the weight (GateUp: the gate)
  const GpuWeight* w2 = nullptr; // GateUp: the up
  int Mp = 0;                    // the padded rows (tokens)
  cl_mem C = nullptr;            // the output
  int ldc = 0, c_off = 0;        // its row stride and first column
  int acc = 0;                   // 0 store, 1 add, 2 SwiGLU (today's matmul acc)
  bool act32 = false;            // per-32 activation scales
  bool fused = false;            // GateUp: the prompt form (gate's output and SwiGLU in up's epilogue)
  Route route = Route::None;     // Experts / F32 / F16: the branch of today's code that runs (gemm_run notes it)
  void (*body)(void*) = nullptr; // Experts / F32 / F16: today's code for the product, unchanged (Phase 1)
  void* ctx = nullptr;           // its captures
  const std::source_location* from = nullptr;  // the model file's line (ARC_GEMM_PLAN)
};

}  // namespace gemm
