// attn_fx16: the prompt attention of Qwen4 / Flash Next's precise mode (QSA's selected blocks, f16 K / V cache) as
// flash attention on XMX in f16 (2026-12-08, opt-in: ARC_QSA_FX16=1; zero/engine_qwen.h qsa_float_attention). attn_fa
// (kernels/ops_attn.cl -DFA_QSA) computes the same in f32 FMAs, one token a sub-group; this kernel lays the work out as
// attn_fx does (8 query tokens a sub-group, the DPAS rows) with f16 operands and f32 sums:
//
//   scores  S[8 tokens][16 keys]  += Q[8][16 dims] . K[16 dims][16 keys]   16 DPAS per 16-key block (k = 16): q rows
//                                                                          held as the A operand (f16, from the f32
//                                                                          q), K as B straight from the cache rows
//   P . V   O[8 tokens][16 dims]  += P[8][16 keys] . V[16 keys][16 dims]   16 DPAS per block: P in f16 as A (lane =
//                                                                          key), V as B from block reads of the rows
//
// Precision (the laptop's emulation of exactly these roundings, q and P to f16 inside attn_fa: KL against f32 over 480
// tokens 0.00232 -> 0.00381 prose, 0.00121 -> 0.00130 code; int8 attn_q8 0.0114 / 0.0106, docs/before-after.md).
// The mask: a key is seen by row r when key <= its position and (it lies in the row's own tail block or the row's
// selected-block bit is set), as attn_fa's; a 16-key tile no row selects is skipped (no K / V read).
// The scores in the log2 domain (log2(e) applied to the f32 sums), exp2; the online softmax without a branch on "the
// max grew", as attn_fx.
// -D: HD (256), HPG (q heads per KV head), NT (token groups of 8 per work-group), NH (q heads per work-group, divides
// HPG); -DATTN_XMX_EMU: the DPAS emulated (tile.h.cl TILE_EMU), for GPUs without XMX (correctness only).
// grid (ceil(M / (8 NT)) * 16 NT NH, nkv * HPG / NH), local (16 NT NH, 1).

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define F16_RT 8
#define F16_KB (HD / 16)  // 16-dim slices of a row (the scores' DPAS depth)
#define F16_DG (HD / 16)  // 16-dim groups of the output (P . V: DPAS columns)
#if HD % 64 || HD > 256 || HPG % NH
#error "attn_fx16: HD a multiple of 64 up to 256, NH dividing HPG"
#endif

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_fx16(__global const float* q, __global const half* kc, __global const half* vc, int ctx, int nh,
                        int pos0, int M_valid, __global float* out, __global const uint* qmask, int qmw, int qr) {
  const int lid = get_local_id(0), sg = lid / 16, lane = lid % 16;
  const int tg = sg % NT, hh = sg / NT;
  const int wt = (int)get_num_groups(0) - 1 - (int)get_group_id(0);  // (the latest tokens, the most keys, first)
  const int g = (int)get_group_id(1) / (HPG / NH), h = g * HPG + ((int)get_group_id(1) % (HPG / NH)) * NH + hh;
  const int m0 = (wt * NT + tg) * F16_RT;
  if (m0 >= M_valid) return;
  const int nrow = min(F16_RT, M_valid - m0);
  const int pfirst = pos0 + m0, plast = pfirst + nrow - 1;
  __global const half* kbase = kc + (size_t)g * ctx * HD;
  __global const half* vbase = vc + (size_t)g * ctx * HD;

  // q as the scores' A operand: qa[kb] component r = row r's dim 16 kb + lane, in f16 (rows past M_valid zero); kept in
  // local memory (the output's 128 registers and q's 64 spilled on the B-series at 256 registers)
  __local short8 qsl[NT * NH][F16_KB][16];
  __local short8 (*qa)[16] = qsl[sg];
  {
    __global const float* qrow = q + ((size_t)m0 * nh + h) * HD + lane;
    const size_t qs = (size_t)nh * HD;
#pragma unroll
    for (int kb = 0; kb < F16_KB; ++kb) {
      float8 x;
      x.s0 = qrow[kb * 16];
      x.s1 = 1 < nrow ? qrow[qs + kb * 16] : 0.0f;
      x.s2 = 2 < nrow ? qrow[2 * qs + kb * 16] : 0.0f;
      x.s3 = 3 < nrow ? qrow[3 * qs + kb * 16] : 0.0f;
      x.s4 = 4 < nrow ? qrow[4 * qs + kb * 16] : 0.0f;
      x.s5 = 5 < nrow ? qrow[5 * qs + kb * 16] : 0.0f;
      x.s6 = 6 < nrow ? qrow[6 * qs + kb * 16] : 0.0f;
      x.s7 = 7 < nrow ? qrow[7 * qs + kb * 16] : 0.0f;
      qa[kb][lane] = as_short8(convert_half8_rte(x));  // (each lane reads back only its own: no barrier)
    }
  }

  float8 o[F16_DG];
#pragma unroll
  for (int i = 0; i < F16_DG; ++i) o[i] = (float8)0.0f;
  float8 mx = (float8)(-INFINITY), lp = (float8)0.0f;
  const int nblk = plast / 16 + 1;

  for (int b = 0; b < nblk; ++b) {
    const int key = 16 * b + lane;
    // which rows see this lane's key
    int sl[F16_RT];
#pragma unroll
    for (int r = 0; r < F16_RT; ++r) {
      const int pr = pfirst + r;
      bool ok = r < nrow && key <= pr;
      if (ok && qmw && key < (pr + 1) / qr * qr)
        ok = (qmask[(size_t)(m0 + r) * qmw + (key / qr) / 32] >> ((key / qr) & 31)) & 1u;
      sl[r] = ok ? -1 : 0;
    }
    const int8 sel = (int8)(sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]);
    if (!sub_group_any(any(sel))) continue;  // (no row selects this tile: its K / V are not read)

    // scores: lane = key, its K row's 16-dim slices as the B operand
    // (a key past plast reads plast's row: inside the buffer whatever ctx is; its score is masked below)
    __global const uint* krow = (__global const uint*)(kbase + (size_t)min(key, plast) * HD);
    float8 s = (float8)0.0f;
#pragma unroll
    for (int kb = 0; kb < F16_KB; ++kb) s = tile_f16_r8(qa[kb][lane], as_int8(vload8(0, krow + kb * 8)), s);
    s = select((float8)(-INFINITY), s * M_LOG2E_F, sel);

    // online softmax step per row (attn_fx's: the rescale folded into the P . V update)
    const float8 tm = tile_rmax8(s);
    const int8 grew = isgreater(tm, mx);
    const float8 mn = fmax(mx, tm);
    const float8 corr = select((float8)1.0f, exp2(mx - mn), grew);  // (mx = -inf: 0)
    lp *= corr;
    mx = mn;
    const float8 ms = select(mx, (float8)0.0f, isinf(mx));  // (a row that saw no key yet)
    const float8 p = exp2(s - ms);
    lp += p;
    const short8 pa = as_short8(convert_half8_rte(p));  // P as the A operand: lane = key, component r = row r

    // P . V per 16-dim group i: for key k a block read gives lane n the dim 16 i + n; keys paired into the B operand.
    // Keys past plast are not read (zero): this pass wrote no row there, so it may hold anything (in a DPAS 0 x NaN is
    // NaN) or lie past the buffer's end. The condition is the same for the whole sub-group
    __global const ushort* vblk = (__global const ushort*)(vbase + (size_t)(16 * b) * HD);
    const int vlim = plast - 16 * b;
#pragma unroll
    for (int i = 0; i < F16_DG; ++i) {
      uint vb[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint lo = 2 * k <= vlim ? (uint)intel_sub_group_block_read_us(vblk + (size_t)(2 * k) * HD + 16 * i) : 0u;
        const uint hi = 2 * k + 1 <= vlim ? (uint)intel_sub_group_block_read_us(vblk + (size_t)(2 * k + 1) * HD + 16 * i) : 0u;
        vb[k] = lo | hi << 16;
      }
      o[i] = tile_f16_r8(pa, as_int8((uint8)(vb[0], vb[1], vb[2], vb[3], vb[4], vb[5], vb[6], vb[7])), o[i] * corr);
    }
  }

  const float8 L = tile_rsum8(lp);
  const float8 inv = select((float8)0.0f, (float8)1.0f / L, isgreater(L, (float8)0.0f));  // (a row that saw no key: 0)
#define F16_WR(r, c)                                                                    \
  if (r < nrow) {                                                                       \
    __global float* dst = out + ((size_t)(m0 + r) * nh + h) * HD + lane;                \
    _Pragma("unroll") for (int i = 0; i < F16_DG; ++i) dst[16 * i] = o[i].c * inv.c;   \
  }
  F16_WR(0, s0) F16_WR(1, s1) F16_WR(2, s2) F16_WR(3, s3) F16_WR(4, s4) F16_WR(5, s5) F16_WR(6, s6) F16_WR(7, s7)
#undef F16_WR
}
