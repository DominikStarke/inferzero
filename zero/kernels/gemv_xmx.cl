// 16-lane XMX (Xe2 / Xe3) multi-token Q4_K GEMV for small batches (T = 2..8: MTP verification, batched slots).
// Each 16-lane sub-group computes 16 output rows (one row per lane) across all TB tokens using
// intel_sub_group_i8_u8_matrix_mad_k32 (DPAS 8x32 x 32x16 -> 8x16 int32). No local memory, no barriers, no final
// reduction. Same per-block integer dot products and float scale/min terms as gemv_mt (different K-accumulation order
// across superblocks: KL-checked against f32 / gemv_mt).
#ifndef TB
#define TB 4
#endif
#ifndef SK
#define SK 1
#endif

inline float f16(uint h) { return as_float(vload_half(0, (const __private half*)&h)); }

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_mt_xmx_q4k(__global const uchar* restrict raw, int N, int K,
                              __global const char* restrict aq, __global const float* restrict asc,
                              __global const ushort* restrict absum, int M, int T,
                              __global float* restrict C, int ldc, int c_off, int accumulate) {
  const int lane = get_sub_group_local_id();
  const int sg = get_sub_group_id();
  const int k_id = sg % SK;
  const int r_loc = sg / SK;
  const int row_sg = get_group_id(0) * (get_num_sub_groups() / SK) + r_loc;
  const int n = row_sg * 16 + lane;
  const int nr = min(n, N - 1);
  const int nsb = K / 256;
  const int s0 = (nsb * k_id) / SK;
  const int s1 = (nsb * (k_id + 1)) / SK;
#ifndef Q4K_XMX
  __global const uchar* row_ptr = raw + (size_t)nr * nsb * 144;
#endif

  float acc[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

  for (int s = s0; s < s1; ++s) {
#ifdef Q4K_XMX
    // 16-row interleaved tile: 64 uints header + 512 uints qs = 576 uints (16 * 144 B)
    const int g = min(row_sg, (N / 16) - 1);
    __global const uint* tile = (__global const uint*)(raw + ((size_t)g * nsb + s) * (16 * 144));
    const uint4 h = (uint4)(intel_sub_group_block_read(tile),
                            intel_sub_group_block_read(tile + 16),
                            intel_sub_group_block_read(tile + 32),
                            intel_sub_group_block_read(tile + 48));
#else
    __global const uchar* p = row_ptr + (size_t)s * 144;
    const uint4 h = vload4(0, (__global const uint*)p);
#endif
    const float d = f16(h.x & 0xFFFFu);
    const float dmin = f16(h.x >> 16);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
#ifdef Q4K_XMX
      const uint8 q = intel_sub_group_block_read8(tile + 64 + j * 128);
#else
      const uint8 q = vload8(0, (__global const uint*)(p + 16 + 32 * j));
#endif
      const uint8 lo = q & 0x0F0F0F0Fu;
      const uint8 hi = (q >> 4) & 0x0F0F0F0Fu;

      short ta[8], tb[8];
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const int tc = t < T ? t : T - 1;
        __global const char* rp = aq + (size_t)tc * K + s * 256 + j * 64;
        ta[t] = as_short(intel_sub_group_block_read_us((__global const ushort*)rp));
        tb[t] = as_short(intel_sub_group_block_read_us((__global const ushort*)(rp + 32)));
      }
      const short8 al = (short8)(ta[0], ta[1], ta[2], ta[3], ta[4], ta[5], ta[6], ta[7]);
      const short8 ah = (short8)(tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], tb[6], tb[7]);

      const int8 r0 = intel_sub_group_i8_u8_matrix_mad_k32(al, lo, (int8)(0));
      const int8 r1 = intel_sub_group_i8_u8_matrix_mad_k32(ah, hi, (int8)(0));

      const int ib0 = 2 * j, ib1 = 2 * j + 1;
      const int sh0 = 8 * (ib0 & 3), sh1 = 8 * (ib1 & 3);
      const uint b00 = (h.y >> sh0) & 0xFFu, b01 = (h.z >> sh0) & 0xFFu, b02 = (h.w >> sh0) & 0xFFu;
      const uint b10 = (h.y >> sh1) & 0xFFu, b11 = (h.z >> sh1) & 0xFFu, b12 = (h.w >> sh1) & 0xFFu;
      const int sc0 = ib0 < 4 ? (int)(b00 & 63u) : (int)((b02 & 0xFu) | ((b00 >> 6) << 4));
      const int mn0 = ib0 < 4 ? (int)(b01 & 63u) : (int)((b02 >> 4) | ((b01 >> 6) << 4));
      const int sc1 = ib1 < 4 ? (int)(b10 & 63u) : (int)((b12 & 0xFu) | ((b10 >> 6) << 4));
      const int mn1 = ib1 < 4 ? (int)(b11 & 63u) : (int)((b12 >> 4) | ((b11 >> 6) << 4));

      const int blk0 = s * 8 + ib0, blk1 = s * 8 + ib1;
      __global const float* asc0 = asc + (size_t)blk0 * M;
      __global const float* asc1 = asc + (size_t)blk1 * M;
      __global const short* ab0a = (__global const short*)absum + (size_t)(2 * blk0) * M;
      __global const short* ab0b = ab0a + M;
      __global const short* ab1a = (__global const short*)absum + (size_t)(2 * blk1) * M;
      __global const short* ab1b = ab1a + M;

      const int c0[8] = {r0.s0, r0.s1, r0.s2, r0.s3, r0.s4, r0.s5, r0.s6, r0.s7};
      const int c1[8] = {r1.s0, r1.s1, r1.s2, r1.s3, r1.s4, r1.s5, r1.s6, r1.s7};
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        const int tc = t < T ? t : T - 1;
        const int ab0 = (int)ab0a[tc] + (int)ab0b[tc];
        const int ab1 = (int)ab1a[tc] + (int)ab1b[tc];
        acc[t] += asc0[tc] * (d * (float)(sc0 * c0[t]) - dmin * (float)(mn0 * ab0));
        acc[t] += asc1[tc] * (d * (float)(sc1 * c1[t]) - dmin * (float)(mn1 * ab1));
      }
    }
  }

#if SK > 1
  __local float red[16 / SK][SK][16][TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) red[r_loc][k_id][lane][t] = acc[t];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (k_id == 0 && n < N) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      if (t < T) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < SK; ++k) sum += red[r_loc][k][lane][t];
        __global float* dst = C + (size_t)t * ldc + c_off + n;
        *dst = accumulate ? *dst + sum : sum;
      }
    }
  }
#else
  if (n < N) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      if (t < T) {
        __global float* dst = C + (size_t)t * ldc + c_off + n;
        *dst = accumulate ? *dst + acc[t] : acc[t];
      }
    }
  }
#endif
}
