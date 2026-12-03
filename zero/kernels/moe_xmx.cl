// 16-lane XMX (Xe2 / Xe3) MoE NVFP4 kernels (ARC_MOE_NVFP4_XMX=1): 16-row interleaved NVFP4 superblocks read via
// coalesced intel_sub_group_block_read4 / intel_sub_group_block_read8 and multiplied with
// intel_sub_group_i8_i8_matrix_mad_k32 (DPAS). Exact per-16 NVFP4 scales (NV16: each 16-value half multiplied by its
// own UE4M3 scale, no per-32 fold).
#ifndef TM
#define TM 1
#endif
#ifndef HLD
#define HLD F
#endif

#ifdef MOE_SITU
#if !defined(SITU_B) || !defined(SITU_LB)
#error "MOE_SITU needs -DSITU_B and -DSITU_LB"
#endif
#define SITU_ARG , __global const float* esc_gu
inline float situ_act(float g, float u) {
  const float a = SITU_B * tanh(g / SITU_B) * (1.0f / (1.0f + exp(-g)));
  return a * (SITU_LB > 0.0f ? SITU_LB * tanh(u / SITU_LB) : u);
}
#else
#define SITU_ARG
#endif

inline void nv_init_kt(__local uint* kt) {
  const int lid = get_local_id(0);
  if (lid < 64) {
    const int k = lid & 15, sh = (lid >> 4) * 8;
    const uchar lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 255, 254, 253, 252, 250, 248, 244};
    kt[lid] = ((uint)lut[k]) << sh;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

inline uint nv_dec_lo(uint q, __local const uint* kt) {
  return kt[q & 15u] | kt[16 + ((q >> 8) & 15u)] | kt[32 + ((q >> 16) & 15u)] | kt[48 + ((q >> 24) & 15u)];
}

inline uint nv_dec_hi(uint q, __local const uint* kt) {
  return kt[(q >> 4) & 15u] | kt[16 + ((q >> 12) & 15u)] | kt[32 + ((q >> 20) & 15u)] | kt[48 + (q >> 28)];
}

inline float nv_sc(uint x) {
  const uint e = (x >> 3) & 15u, m = x & 7u;
  const bool z = x == 0u || x == 0x7Fu;
  const int M = z ? 0 : (e == 0u ? (int)m : 8 + (int)m), E = z || e == 0u ? 1 : (int)e;
  return ldexp((float)M, E - 11);
}

inline void nv_decode_blk(uint q0, uint q1, uint q2, uint q3, __local const uint* kt, int8* wlo, int8* whi) {
  const int w0 = as_int(nv_dec_lo(q0, kt));
  const int w1 = as_int(nv_dec_lo(q1, kt));
  const int w2 = as_int(nv_dec_hi(q0, kt));
  const int w3 = as_int(nv_dec_hi(q1, kt));
  const int w4 = as_int(nv_dec_lo(q2, kt));
  const int w5 = as_int(nv_dec_lo(q3, kt));
  const int w6 = as_int(nv_dec_hi(q2, kt));
  const int w7 = as_int(nv_dec_hi(q3, kt));
  *wlo = (int8)(w0, w1, w2, w3, 0, 0, 0, 0);
  *whi = (int8)(0, 0, 0, 0, w4, w5, w6, w7);
}

// grid (ceil(F / 256) * 256, max_tiles), local (256, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void moe_gateup_xmx_nvfp4(int F, int K, __global const char* restrict aq, __global const float* restrict asc,
                                   int M, __global const int* restrict tiles, __global const int* restrict stok,
                                   __global float* restrict h, __global const ulong* restrict xaddr, int xog,
                                   int xou SITU_ARG) {
  __local uint kt[64];
  nv_init_kt(kt);
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;
  __global const int* tp = tiles + 1 + 3 * ti;
  const int e = tp[0], r0 = tp[1], nr = tp[2];
  const int lane = get_sub_group_local_id();
  const int row_sg = get_global_id(0) / 16;
  const int n = row_sg * 16 + lane;
  if (row_sg * 16 >= F) return;
  const int nsb = K / 256;
  const int kb = K / 32;
  __global const uchar* eg = (__global const uchar*)xaddr[e] + xog;
  __global const uchar* eu = (__global const uchar*)xaddr[e] + xou;

#if TM == 1
  const int tok = stok[r0];
  __global const char* ap = aq + (size_t)tok * K;
  float ag = 0.0f, au = 0.0f;
  for (int s = 0; s < nsb; ++s) {
    __global const uint* tg = (__global const uint*)(eg + ((size_t)row_sg * nsb + s) * (16 * 144));
    __global const uint* tu = (__global const uint*)(eu + ((size_t)row_sg * nsb + s) * (16 * 144));
    const uint4 hg = intel_sub_group_block_read4(tg);
    const uint4 hu = intel_sub_group_block_read4(tu);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const short a0 = as_short(intel_sub_group_block_read_us((__global const ushort*)(ap + s * 256 + j * 64)));
      const short a1 = as_short(intel_sub_group_block_read_us((__global const ushort*)(ap + s * 256 + j * 64 + 32)));
      const int blk0 = s * 8 + 2 * j, blk1 = blk0 + 1;
      const float sa0 = asc[(size_t)blk0 * M + tok];
      const float sa1 = asc[(size_t)blk1 * M + tok];
      const uint hgj = j == 0 ? hg.x : j == 1 ? hg.y : j == 2 ? hg.z : hg.w;
      const uint huj = j == 0 ? hu.x : j == 1 ? hu.y : j == 2 ? hu.z : hu.w;

      const uint8 qg = intel_sub_group_block_read8(tg + 64 + j * 128);
      int8 wlo, whi;
      nv_decode_blk(qg.s0, qg.s1, qg.s2, qg.s3, kt, &wlo, &whi);
      ag += sa0 * (nv_sc(hgj & 0xFFu) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a0, wlo, 0) +
                   nv_sc((hgj >> 8) & 0xFFu) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a0, whi, 0));
      nv_decode_blk(qg.s4, qg.s5, qg.s6, qg.s7, kt, &wlo, &whi);
      ag += sa1 * (nv_sc((hgj >> 16) & 0xFFu) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a1, wlo, 0) +
                   nv_sc(hgj >> 24) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a1, whi, 0));

      const uint8 qu = intel_sub_group_block_read8(tu + 64 + j * 128);
      nv_decode_blk(qu.s0, qu.s1, qu.s2, qu.s3, kt, &wlo, &whi);
      au += sa0 * (nv_sc(huj & 0xFFu) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a0, wlo, 0) +
                   nv_sc((huj >> 8) & 0xFFu) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a0, whi, 0));
      nv_decode_blk(qu.s4, qu.s5, qu.s6, qu.s7, kt, &wlo, &whi);
      au += sa1 * (nv_sc((huj >> 16) & 0xFFu) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a1, wlo, 0) +
                   nv_sc(huj >> 24) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a1, whi, 0));
    }
  }
  if (n < F) {
#ifdef MOE_SITU
    const float sc = esc_gu[e];
    h[(size_t)r0 * HLD + n] = situ_act(ag * sc, au * sc);
#else
    h[(size_t)r0 * HLD + n] = (ag / (1.0f + exp(-ag))) * au;
#endif
  }
#else
  // TM == 4, 8, or 16: process in chunks of 8 slots (or 4 for TM == 4)
  const int C = TM <= 4 ? 4 : 8;
  for (int m0 = 0; m0 < nr; m0 += C) {
    int toks[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) toks[c] = stok[r0 + min(m0 + c, nr - 1)];
    float ag[8], au[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) ag[c] = au[c] = 0.0f;

    for (int s = 0; s < nsb; ++s) {
      __global const uint* tg = (__global const uint*)(eg + ((size_t)row_sg * nsb + s) * (16 * 144));
      __global const uint* tu = (__global const uint*)(eu + ((size_t)row_sg * nsb + s) * (16 * 144));
      const uint4 hg = intel_sub_group_block_read4(tg);
      const uint4 hu = intel_sub_group_block_read4(tu);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        short ta0[8], ta1[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          __global const char* rp = aq + (size_t)toks[c] * K + s * 256 + j * 64;
          ta0[c] = as_short(intel_sub_group_block_read_us((__global const ushort*)rp));
          ta1[c] = as_short(intel_sub_group_block_read_us((__global const ushort*)(rp + 32)));
        }
        const int blk0 = s * 8 + 2 * j, blk1 = blk0 + 1;
        float sa0[8], sa1[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
#ifdef ASCT
          sa0[c] = asc[(size_t)toks[c] * kb + blk0];
          sa1[c] = asc[(size_t)toks[c] * kb + blk1];
#else
          sa0[c] = asc[(size_t)blk0 * M + toks[c]];
          sa1[c] = asc[(size_t)blk1 * M + toks[c]];
#endif
        }
        const uint hgj = j == 0 ? hg.x : j == 1 ? hg.y : j == 2 ? hg.z : hg.w;
        const uint huj = j == 0 ? hu.x : j == 1 ? hu.y : j == 2 ? hu.z : hu.w;
        const float sg0l = nv_sc(hgj & 0xFFu), sg0h = nv_sc((hgj >> 8) & 0xFFu);
        const float sg1l = nv_sc((hgj >> 16) & 0xFFu), sg1h = nv_sc(hgj >> 24);
        const float su0l = nv_sc(huj & 0xFFu), su0h = nv_sc((huj >> 8) & 0xFFu);
        const float su1l = nv_sc((huj >> 16) & 0xFFu), su1h = nv_sc(huj >> 24);

        const uint8 qg = intel_sub_group_block_read8(tg + 64 + j * 128);
        const uint8 qu = intel_sub_group_block_read8(tu + 64 + j * 128);
        int8 wlo, whi;
#if TM <= 4
        const short4 a0 = (short4)(ta0[0], ta0[1], ta0[2], ta0[3]);
        const short4 a1 = (short4)(ta1[0], ta1[1], ta1[2], ta1[3]);
        nv_decode_blk(qg.s0, qg.s1, qg.s2, qg.s3, kt, &wlo, &whi);
        int4 dl = intel_sub_group_i8_i8_matrix_mad_k32(a0, wlo, (int4)(0));
        int4 dh = intel_sub_group_i8_i8_matrix_mad_k32(a0, whi, (int4)(0));
        ag[0] += sa0[0] * (sg0l * (float)dl.s0 + sg0h * (float)dh.s0);
        ag[1] += sa0[1] * (sg0l * (float)dl.s1 + sg0h * (float)dh.s1);
        ag[2] += sa0[2] * (sg0l * (float)dl.s2 + sg0h * (float)dh.s2);
        ag[3] += sa0[3] * (sg0l * (float)dl.s3 + sg0h * (float)dh.s3);
        nv_decode_blk(qg.s4, qg.s5, qg.s6, qg.s7, kt, &wlo, &whi);
        dl = intel_sub_group_i8_i8_matrix_mad_k32(a1, wlo, (int4)(0));
        dh = intel_sub_group_i8_i8_matrix_mad_k32(a1, whi, (int4)(0));
        ag[0] += sa1[0] * (sg1l * (float)dl.s0 + sg1h * (float)dh.s0);
        ag[1] += sa1[1] * (sg1l * (float)dl.s1 + sg1h * (float)dh.s1);
        ag[2] += sa1[2] * (sg1l * (float)dl.s2 + sg1h * (float)dh.s2);
        ag[3] += sa1[3] * (sg1l * (float)dl.s3 + sg1h * (float)dh.s3);

        nv_decode_blk(qu.s0, qu.s1, qu.s2, qu.s3, kt, &wlo, &whi);
        dl = intel_sub_group_i8_i8_matrix_mad_k32(a0, wlo, (int4)(0));
        dh = intel_sub_group_i8_i8_matrix_mad_k32(a0, whi, (int4)(0));
        au[0] += sa0[0] * (su0l * (float)dl.s0 + su0h * (float)dh.s0);
        au[1] += sa0[1] * (su0l * (float)dl.s1 + su0h * (float)dh.s1);
        au[2] += sa0[2] * (su0l * (float)dl.s2 + su0h * (float)dh.s2);
        au[3] += sa0[3] * (su0l * (float)dl.s3 + su0h * (float)dh.s3);
        nv_decode_blk(qu.s4, qu.s5, qu.s6, qu.s7, kt, &wlo, &whi);
        dl = intel_sub_group_i8_i8_matrix_mad_k32(a1, wlo, (int4)(0));
        dh = intel_sub_group_i8_i8_matrix_mad_k32(a1, whi, (int4)(0));
        au[0] += sa1[0] * (su1l * (float)dl.s0 + su1h * (float)dh.s0);
        au[1] += sa1[1] * (su1l * (float)dl.s1 + su1h * (float)dh.s1);
        au[2] += sa1[2] * (su1l * (float)dl.s2 + su1h * (float)dh.s2);
        au[3] += sa1[3] * (su1l * (float)dl.s3 + su1h * (float)dh.s3);
#else
        const short8 a0 = (short8)(ta0[0], ta0[1], ta0[2], ta0[3], ta0[4], ta0[5], ta0[6], ta0[7]);
        const short8 a1 = (short8)(ta1[0], ta1[1], ta1[2], ta1[3], ta1[4], ta1[5], ta1[6], ta1[7]);
        nv_decode_blk(qg.s0, qg.s1, qg.s2, qg.s3, kt, &wlo, &whi);
        int8 dl = intel_sub_group_i8_i8_matrix_mad_k32(a0, wlo, (int8)(0));
        int8 dh = intel_sub_group_i8_i8_matrix_mad_k32(a0, whi, (int8)(0));
        ag[0] += sa0[0] * (sg0l * (float)dl.s0 + sg0h * (float)dh.s0);
        ag[1] += sa0[1] * (sg0l * (float)dl.s1 + sg0h * (float)dh.s1);
        ag[2] += sa0[2] * (sg0l * (float)dl.s2 + sg0h * (float)dh.s2);
        ag[3] += sa0[3] * (sg0l * (float)dl.s3 + sg0h * (float)dh.s3);
        ag[4] += sa0[4] * (sg0l * (float)dl.s4 + sg0h * (float)dh.s4);
        ag[5] += sa0[5] * (sg0l * (float)dl.s5 + sg0h * (float)dh.s5);
        ag[6] += sa0[6] * (sg0l * (float)dl.s6 + sg0h * (float)dh.s6);
        ag[7] += sa0[7] * (sg0l * (float)dl.s7 + sg0h * (float)dh.s7);
        nv_decode_blk(qg.s4, qg.s5, qg.s6, qg.s7, kt, &wlo, &whi);
        dl = intel_sub_group_i8_i8_matrix_mad_k32(a1, wlo, (int8)(0));
        dh = intel_sub_group_i8_i8_matrix_mad_k32(a1, whi, (int8)(0));
        ag[0] += sa1[0] * (sg1l * (float)dl.s0 + sg1h * (float)dh.s0);
        ag[1] += sa1[1] * (sg1l * (float)dl.s1 + sg1h * (float)dh.s1);
        ag[2] += sa1[2] * (sg1l * (float)dl.s2 + sg1h * (float)dh.s2);
        ag[3] += sa1[3] * (sg1l * (float)dl.s3 + sg1h * (float)dh.s3);
        ag[4] += sa1[4] * (sg1l * (float)dl.s4 + sg1h * (float)dh.s4);
        ag[5] += sa1[5] * (sg1l * (float)dl.s5 + sg1h * (float)dh.s5);
        ag[6] += sa1[6] * (sg1l * (float)dl.s6 + sg1h * (float)dh.s6);
        ag[7] += sa1[7] * (sg1l * (float)dl.s7 + sg1h * (float)dh.s7);

        nv_decode_blk(qu.s0, qu.s1, qu.s2, qu.s3, kt, &wlo, &whi);
        dl = intel_sub_group_i8_i8_matrix_mad_k32(a0, wlo, (int8)(0));
        dh = intel_sub_group_i8_i8_matrix_mad_k32(a0, whi, (int8)(0));
        au[0] += sa0[0] * (su0l * (float)dl.s0 + su0h * (float)dh.s0);
        au[1] += sa0[1] * (su0l * (float)dl.s1 + su0h * (float)dh.s1);
        au[2] += sa0[2] * (su0l * (float)dl.s2 + su0h * (float)dh.s2);
        au[3] += sa0[3] * (su0l * (float)dl.s3 + su0h * (float)dh.s3);
        au[4] += sa0[4] * (su0l * (float)dl.s4 + su0h * (float)dh.s4);
        au[5] += sa0[5] * (su0l * (float)dl.s5 + su0h * (float)dh.s5);
        au[6] += sa0[6] * (su0l * (float)dl.s6 + su0h * (float)dh.s6);
        au[7] += sa0[7] * (su0l * (float)dl.s7 + su0h * (float)dh.s7);
        nv_decode_blk(qu.s4, qu.s5, qu.s6, qu.s7, kt, &wlo, &whi);
        dl = intel_sub_group_i8_i8_matrix_mad_k32(a1, wlo, (int8)(0));
        dh = intel_sub_group_i8_i8_matrix_mad_k32(a1, whi, (int8)(0));
        au[0] += sa1[0] * (su1l * (float)dl.s0 + su1h * (float)dh.s0);
        au[1] += sa1[1] * (su1l * (float)dl.s1 + su1h * (float)dh.s1);
        au[2] += sa1[2] * (su1l * (float)dl.s2 + su1h * (float)dh.s2);
        au[3] += sa1[3] * (su1l * (float)dl.s3 + su1h * (float)dh.s3);
        au[4] += sa1[4] * (su1l * (float)dl.s4 + su1h * (float)dh.s4);
        au[5] += sa1[5] * (su1l * (float)dl.s5 + su1h * (float)dh.s5);
        au[6] += sa1[6] * (su1l * (float)dl.s6 + su1h * (float)dh.s6);
        au[7] += sa1[7] * (su1l * (float)dl.s7 + su1h * (float)dh.s7);
#endif
      }
    }
    if (n < F) {
#ifdef MOE_SITU
      const float sc = esc_gu[e];
#endif
      const int mc = min(C, nr - m0);
      for (int c = 0; c < mc; ++c) {
#ifdef MOE_SITU
        h[(size_t)(r0 + m0 + c) * HLD + n] = situ_act(ag[c] * sc, au[c] * sc);
#else
        h[(size_t)(r0 + m0 + c) * HLD + n] = (ag[c] / (1.0f + exp(-ag[c]))) * au[c];
#endif
      }
    }
  }
#endif
}

// grid (ceil(N / 256) * 256, max_tiles), local (256, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void moe_down_xmx_nvfp4(int N, int K, __global const char* restrict hq, __global const float* restrict hsc,
                                 int S, __global const int* restrict tiles, __global const float* restrict swt,
                                 __global float* restrict my, __global const ulong* restrict xaddr, int xod) {
  __local uint kt[64];
  nv_init_kt(kt);
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;
  __global const int* tp = tiles + 1 + 3 * ti;
  const int e = tp[0], r0 = tp[1], nr = tp[2];
  const int lane = get_sub_group_local_id();
  const int row_sg = get_global_id(0) / 16;
  const int n = row_sg * 16 + lane;
  if (row_sg * 16 >= N) return;
  const int nsb = K / 256;
  __global const uchar* ed = (__global const uchar*)xaddr[e] + xod;

#if TM == 1
  __global const char* hp = hq + (size_t)r0 * K;
  float acc = 0.0f;
  for (int s = 0; s < nsb; ++s) {
    __global const uint* td = (__global const uint*)(ed + ((size_t)row_sg * nsb + s) * (16 * 144));
    const uint4 hd = intel_sub_group_block_read4(td);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const short a0 = as_short(intel_sub_group_block_read_us((__global const ushort*)(hp + s * 256 + j * 64)));
      const short a1 = as_short(intel_sub_group_block_read_us((__global const ushort*)(hp + s * 256 + j * 64 + 32)));
      const int blk0 = s * 8 + 2 * j, blk1 = blk0 + 1;
      const float sa0 = hsc[(size_t)blk0 * S + r0];
      const float sa1 = hsc[(size_t)blk1 * S + r0];
      const uint hdj = j == 0 ? hd.x : j == 1 ? hd.y : j == 2 ? hd.z : hd.w;

      const uint8 qd = intel_sub_group_block_read8(td + 64 + j * 128);
      int8 wlo, whi;
      nv_decode_blk(qd.s0, qd.s1, qd.s2, qd.s3, kt, &wlo, &whi);
      acc += sa0 * (nv_sc(hdj & 0xFFu) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a0, wlo, 0) +
                    nv_sc((hdj >> 8) & 0xFFu) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a0, whi, 0));
      nv_decode_blk(qd.s4, qd.s5, qd.s6, qd.s7, kt, &wlo, &whi);
      acc += sa1 * (nv_sc((hdj >> 16) & 0xFFu) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a1, wlo, 0) +
                    nv_sc(hdj >> 24) * (float)intel_sub_group_i8_i8_matrix_mad_k32(a1, whi, 0));
    }
  }
  if (n < N) my[(size_t)r0 * N + n] = swt[r0] * acc;
#else
  const int C = TM <= 4 ? 4 : 8;
  for (int m0 = 0; m0 < nr; m0 += C) {
    int sls[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) sls[c] = r0 + min(m0 + c, nr - 1);
    float acc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0.0f;

    for (int s = 0; s < nsb; ++s) {
      __global const uint* td = (__global const uint*)(ed + ((size_t)row_sg * nsb + s) * (16 * 144));
      const uint4 hd = intel_sub_group_block_read4(td);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        short ta0[8], ta1[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          __global const char* rp = hq + (size_t)sls[c] * K + s * 256 + j * 64;
          ta0[c] = as_short(intel_sub_group_block_read_us((__global const ushort*)rp));
          ta1[c] = as_short(intel_sub_group_block_read_us((__global const ushort*)(rp + 32)));
        }
        const int blk0 = s * 8 + 2 * j, blk1 = blk0 + 1;
        float sa0[8], sa1[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          sa0[c] = hsc[(size_t)blk0 * S + sls[c]];
          sa1[c] = hsc[(size_t)blk1 * S + sls[c]];
        }
        const uint hdj = j == 0 ? hd.x : j == 1 ? hd.y : j == 2 ? hd.z : hd.w;
        const float sd0l = nv_sc(hdj & 0xFFu), sd0h = nv_sc((hdj >> 8) & 0xFFu);
        const float sd1l = nv_sc((hdj >> 16) & 0xFFu), sd1h = nv_sc(hdj >> 24);

        const uint8 qd = intel_sub_group_block_read8(td + 64 + j * 128);
        int8 wlo, whi;
#if TM <= 4
        const short4 a0 = (short4)(ta0[0], ta0[1], ta0[2], ta0[3]);
        const short4 a1 = (short4)(ta1[0], ta1[1], ta1[2], ta1[3]);
        nv_decode_blk(qd.s0, qd.s1, qd.s2, qd.s3, kt, &wlo, &whi);
        int4 dl = intel_sub_group_i8_i8_matrix_mad_k32(a0, wlo, (int4)(0));
        int4 dh = intel_sub_group_i8_i8_matrix_mad_k32(a0, whi, (int4)(0));
        acc[0] += sa0[0] * (sd0l * (float)dl.s0 + sd0h * (float)dh.s0);
        acc[1] += sa0[1] * (sd0l * (float)dl.s1 + sd0h * (float)dh.s1);
        acc[2] += sa0[2] * (sd0l * (float)dl.s2 + sd0h * (float)dh.s2);
        acc[3] += sa0[3] * (sd0l * (float)dl.s3 + sd0h * (float)dh.s3);
        nv_decode_blk(qd.s4, qd.s5, qd.s6, qd.s7, kt, &wlo, &whi);
        dl = intel_sub_group_i8_i8_matrix_mad_k32(a1, wlo, (int4)(0));
        dh = intel_sub_group_i8_i8_matrix_mad_k32(a1, whi, (int4)(0));
        acc[0] += sa1[0] * (sd1l * (float)dl.s0 + sd1h * (float)dh.s0);
        acc[1] += sa1[1] * (sd1l * (float)dl.s1 + sd1h * (float)dh.s1);
        acc[2] += sa1[2] * (sd1l * (float)dl.s2 + sd1h * (float)dh.s2);
        acc[3] += sa1[3] * (sd1l * (float)dl.s3 + sd1h * (float)dh.s3);
#else
        const short8 a0 = (short8)(ta0[0], ta0[1], ta0[2], ta0[3], ta0[4], ta0[5], ta0[6], ta0[7]);
        const short8 a1 = (short8)(ta1[0], ta1[1], ta1[2], ta1[3], ta1[4], ta1[5], ta1[6], ta1[7]);
        nv_decode_blk(qd.s0, qd.s1, qd.s2, qd.s3, kt, &wlo, &whi);
        int8 dl = intel_sub_group_i8_i8_matrix_mad_k32(a0, wlo, (int8)(0));
        int8 dh = intel_sub_group_i8_i8_matrix_mad_k32(a0, whi, (int8)(0));
        acc[0] += sa0[0] * (sd0l * (float)dl.s0 + sd0h * (float)dh.s0);
        acc[1] += sa0[1] * (sd0l * (float)dl.s1 + sd0h * (float)dh.s1);
        acc[2] += sa0[2] * (sd0l * (float)dl.s2 + sd0h * (float)dh.s2);
        acc[3] += sa0[3] * (sd0l * (float)dl.s3 + sd0h * (float)dh.s3);
        acc[4] += sa0[4] * (sd0l * (float)dl.s4 + sd0h * (float)dh.s4);
        acc[5] += sa0[5] * (sd0l * (float)dl.s5 + sd0h * (float)dh.s5);
        acc[6] += sa0[6] * (sd0l * (float)dl.s6 + sd0h * (float)dh.s6);
        acc[7] += sa0[7] * (sd0l * (float)dl.s7 + sd0h * (float)dh.s7);
        nv_decode_blk(qd.s4, qd.s5, qd.s6, qd.s7, kt, &wlo, &whi);
        dl = intel_sub_group_i8_i8_matrix_mad_k32(a1, wlo, (int8)(0));
        dh = intel_sub_group_i8_i8_matrix_mad_k32(a1, whi, (int8)(0));
        acc[0] += sa1[0] * (sd1l * (float)dl.s0 + sd1h * (float)dh.s0);
        acc[1] += sa1[1] * (sd1l * (float)dl.s1 + sd1h * (float)dh.s1);
        acc[2] += sa1[2] * (sd1l * (float)dl.s2 + sd1h * (float)dh.s2);
        acc[3] += sa1[3] * (sd1l * (float)dl.s3 + sd1h * (float)dh.s3);
        acc[4] += sa1[4] * (sd1l * (float)dl.s4 + sd1h * (float)dh.s4);
        acc[5] += sa1[5] * (sd1l * (float)dl.s5 + sd1h * (float)dh.s5);
        acc[6] += sa1[6] * (sd1l * (float)dl.s6 + sd1h * (float)dh.s6);
        acc[7] += sa1[7] * (sd1l * (float)dl.s7 + sd1h * (float)dh.s7);
#endif
      }
    }
    if (n < N) {
      const int mc = min(C, nr - m0);
      for (int c = 0; c < mc; ++c) my[(size_t)(r0 + m0 + c) * N + n] = swt[r0 + m0 + c] * acc[c];
    }
  }
#endif
}
