// The catalogs, one per GPU kind (design 3.5; plan item 4): Phase 1's are today's routes as they stand, each with the
// kernels it can build on that kind. Today's code still decides between them (matmul1, layer_moe and the switches in
// zero/xe2/engine_xe2.h), unchanged; the catalog is the inventory the layer checks a route against and keeps each
// form's spill record in (branch 5), and the place Phase 2's per-kind strategies, parameters and measurements go.
// A route a kind cannot build (an XMX kernel on a GPU without XMX) has no entry there.
#pragma once
#include "gemm_op.h"

namespace gemm {

struct Entry {
  Route route;
  const char* kernels;  // the kernel files and kernels the route builds on this kind
};
struct Catalog {
  Kind kind;
  const Entry* entries;
  int n;
  bool has(Route r) const {
    for (int i = 0; i < n; ++i)
      if (entries[i].route == r) return true;
    return false;
  }
};

// (the routes every kind has: the GEMVs, the DP4a forms, the experts' kernels without XMX, the CPU's and the f32 ones)
#define GEMM_COMMON_ENTRIES                                                                                            \
  {Route::HostCpuGemv, "the CPU (zero/xe2/engine_hostcpu.h)"},                                                         \
  {Route::Gemv, "decode.cl gemv, gemv_v"},                                                                             \
  {Route::GemvGu, "decode.cl gemv / gemv_v -DGU2"},                                                                    \
  {Route::GemvMt, "decode.cl gemv_mt, gemv_mt_v"},                                                                     \
  {Route::ExpertSmall, "decode_moe.cl moe_gateup_q, moe_down_q"},                                                      \
  {Route::ExpertTile, "moe.cl moe_gateup, moe_down (GSQ experts)"},                                                    \
  {Route::ExpertCpu, "the CPU (zero/xe2/engine_xcpu.h)"},                                                              \
  {Route::F32, "decode.cl gemv_bf16, gemv_f32; ops_flashnext.cl hc_gemm_f32; Inkling's ink_mm_f32"},                   \
  {Route::VitF16, "ops_vit.cl vit_gemm_f16"}

// ---- Xe-LP: Iris Xe / UHD (no XMX, no 256-register mode)
inline const Entry kXeLP[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm.cl QTYPE 110 / 111 (DP4a)"},
    {Route::Tile, "gemm.cl gemm (DP4a)"},
    {Route::ExpertRg, "moe.cl moe_rg (DP4a)"},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES"},
};
// ---- Xe-LPG: Meteor Lake, Arrow Lake-S / U without XMX (the laptop's 125H)
inline const Entry kXeLPG[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm.cl QTYPE 110 / 111 (DP4a)"},
    {Route::Tile, "gemm.cl gemm (DP4a)"},
    {Route::ExpertRg, "moe.cl moe_rg (DP4a)"},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES"},
};
// ---- Xe-LPG+: Arrow Lake-H's Arc 140T (8-lane XMX)
inline const Entry kXeLPGPlus[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw8.cl; gemm.cl QTYPE 110 / 111"},
    {Route::XwGu, "gemm_xw8.cl -DXW_GU"},
    {Route::X16, "gemm_x16.cl"},
    {Route::Tile, "gemm_x8.cl gemm_x8; gemm.cl gemm (DP4a)"},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)"},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm_x8.cl / gemm.cl -DMOE_TILES"},
};
// ---- Xe2-LPG: Lunar Lake's Arc 140V (16-lane XMX)
inline const Entry kXe2LPG[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw.cl; gemm.cl QTYPE 110 / 111"},
    {Route::XwGu, "gemm_xw.cl -DXW_GU"},
    {Route::X16, "gemm_x16.cl"},
    {Route::Tile, "gemm.cl gemm -DXMX; gemm.cl gemm (DP4a)"},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)"},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES"},
};
// ---- Xe3-LPG: Panther Lake's Arc B390 (16-lane XMX)
inline const Entry kXe3LPG[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw.cl; gemm.cl QTYPE 110 / 111"},
    {Route::XwGu, "gemm_xw.cl -DXW_GU"},
    {Route::X16, "gemm_x16.cl"},
    {Route::Tile, "gemm.cl gemm -DXMX; gemm.cl gemm (DP4a)"},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)"},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES"},
};
// ---- Xe-HPG: Alchemist (8-lane XMX)
inline const Entry kXeHPG[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw8.cl; gemm.cl QTYPE 110 / 111"},
    {Route::XwGu, "gemm_xw8.cl -DXW_GU"},
    {Route::X16, "gemm_x16.cl"},
    {Route::Tile, "gemm_x8.cl gemm_x8; gemm.cl gemm (DP4a)"},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)"},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm_x8.cl / gemm.cl -DMOE_TILES"},
};
// ---- Xe2-HPG: Battlemage (16-lane XMX)
inline const Entry kXe2HPG[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw.cl; gemm.cl QTYPE 110 / 111"},
    {Route::XwGu, "gemm_xw.cl -DXW_GU"},
    {Route::X16, "gemm_x16.cl"},
    {Route::Tile, "gemm.cl gemm -DXMX; gemm.cl gemm (DP4a)"},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)"},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES"},
};
// ---- Xe-HPC: Data Center GPU Max (16-lane XMX; presets only, zero/xe2/engine_xe2.h xehpc_on)
inline const Entry kXeHPC[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw.cl; gemm.cl QTYPE 110 / 111"},
    {Route::XwGu, "gemm_xw.cl -DXW_GU"},
    {Route::X16, "gemm_x16.cl"},
    {Route::Tile, "gemm.cl gemm -DXMX; gemm.cl gemm (DP4a)"},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)"},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES"},
};
#undef GEMM_COMMON_ENTRIES

template <size_t N>
constexpr Catalog make_catalog(Kind k, const Entry (&e)[N]) { return Catalog{k, e, (int)N}; }
inline const Catalog& catalog(Kind k) {
  static const Catalog c[(int)Kind::Count] = {
      make_catalog(Kind::XeLP, kXeLP),       make_catalog(Kind::XeLPG, kXeLPG),   make_catalog(Kind::XeLPGPlus, kXeLPGPlus),
      make_catalog(Kind::Xe2LPG, kXe2LPG),   make_catalog(Kind::Xe3LPG, kXe3LPG), make_catalog(Kind::XeHPG, kXeHPG),
      make_catalog(Kind::Xe2HPG, kXe2HPG),   make_catalog(Kind::XeHPC, kXeHPC)};
  return c[(int)k < 0 || (int)k >= (int)Kind::Count ? 0 : (int)k];
}

}  // namespace gemm
