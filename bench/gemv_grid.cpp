// The one-token GEMV's grid, reading only: does the way the GEMV splits a matrix over the GPU (rows per sub-group,
// work-group size, so work-groups per Xe-core and waves of threads) cost bandwidth by itself, before any decode?
// (#121, 2026-12-07: Andr010's B60 read the 27B's IQ3_S gate at ~300 GB/s with the decode taken out, ARC_GV_PROBE=1,
//  ~67 % of its 456; no reads-ahead form did better. This separates the grid from the GEMV's own read pattern.)
//   bin\gemv_grid.exe [--rows 17408] [--row-bytes 2200] [--launches 200] [--mib 512]
// Two kernels over a matrix of the given shape (the default: the 27B's gate / up, IQ3_S, 5120 wide: 17,408 rows of
// 20 superblocks of 110 bytes, 38.3 MB):
//   stream  the matrix's bytes read once, 16-byte loads, 8 in flight a work-item, each step's loads contiguous over
//           the whole grid: membw_probe's pattern on one matrix, at the grid size given;
//   rows    the GEMV's split: each sub-group of 16 owns R consecutive rows and reads them, every row's next 16 bytes a
//           lane (256 bytes of a row a step, R rows a step), as many work-groups as the rows need, L work-items each.
// Every launch reads another copy of the matrix (--mib of copies in all, larger than any GPU's L2), many launches
// back to back on one command list with one wait at the end, as the engine's GEMVs run: a launch's time includes
// its share of the launch overhead. Rows are padded to 16 bytes (2200 -> 2208): the GB/s count the padded bytes.
// Reading: rows at the GEMV's R and L (2 rows, 256 for IQ3_S; 4 and 256 for IQ3_XXS's gemv_v) far below stream at
// its best grid -> the grid / split costs it, and a better R / L shows by how much; rows near the best stream, and
// the GEMV's own reads (gemv_probe's `reads` row) lower -> the GEMV's read pattern within a row is the limit.
#include "../zero/clrt.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

static const char* kSrc = R"CLC(
// 8 independent 16-byte loads a work-item, each step's loads contiguous over the grid (membw_probe's rd)
__kernel void stream(__global const uint4* xb, int base, int n4, __global uint* out) {
  __global const uint4* x = xb + base;
  uint4 a[8];
  for (int u = 0; u < 8; ++u) a[u] = (uint4)(0);
  const int g = get_global_size(0);
  int i = get_global_id(0);
  for (; i + 7 * g < n4; i += 8 * g)
    for (int u = 0; u < 8; ++u) a[u] += x[i + u * g];
  for (; i < n4; i += g) a[0] += x[i];
  for (int u = 1; u < 8; ++u) a[0] += a[u];
  if ((a[0].x ^ a[0].y ^ a[0].z ^ a[0].w) == 0x9e3779b9u) out[0] = 1;  // (keeps the reads; almost never true)
}
// the GEMV's split: sub-group s owns rows [s R, s R + R); a step reads 16 bytes of each of its rows a lane
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void rows(__global const uint4* xb, int base, int nrows, int rw, __global uint* out) {
  __global const uint4* x = xb + base;
  const int lane = get_sub_group_local_id();
  const int r0 = (int)(get_global_id(0) / 16) * R;
  uint4 a[R];
  for (int r = 0; r < R; ++r) a[r] = (uint4)(0);
  for (int j = lane; j < rw; j += 16)
    for (int r = 0; r < R; ++r)
      if (r0 + r < nrows) a[r] += x[(size_t)(r0 + r) * rw + j];
  for (int r = 1; r < R; ++r) a[0] += a[r];
  if ((a[0].x ^ a[0].y ^ a[0].z ^ a[0].w) == 0x9e3779b9u) out[0] = 1;
}
)CLC";

using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
  int nrows = 17408, row_bytes = 2200, launches = 200;
  double mib = 512;
  for (int i = 1; i < argc; ++i)
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      printf("usage: gemv_grid [--rows 17408] [--row-bytes 2200] [--launches 200] [--mib 512]\n"
             "The one-token GEMV's grid reading a matrix with no decode: a plain stream at several grid sizes, and\n"
             "the GEMV's split (R rows a sub-group, work-groups of L) for R = 1, 2, 4, 8 and L = 64, 128, 256.\n"
             "  --rows N        the matrix's rows (default 17408, the 27B's gate / up)\n"
             "  --row-bytes B   bytes a row (default 2200: 20 IQ3_S superblocks of 110 bytes; padded to 16)\n"
             "  --launches N    launches a test, back to back, each on another copy (default 200)\n"
             "  --mib M         the copies' total size in MiB, above the GPU's L2 (default 512)\n");
      return 0;
    }
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--rows") nrows = std::max(16, atoi(argv[i + 1]));
    else if (a == "--row-bytes") row_bytes = std::max(16, atoi(argv[i + 1]));
    else if (a == "--launches") launches = std::max(10, atoi(argv[i + 1]));
    else if (a == "--mib") mib = std::max(64.0, atof(argv[i + 1]));
  }
  const int rw = (row_bytes + 15) / 16;  // (16-byte words a row)
  const size_t mbytes = (size_t)nrows * rw * 16;
  const int copies = std::max(2, (int)(mib * 1048576.0 / (double)mbytes));

  ClRt cl;
  if (!cl.init()) return 1;
  const uint32_t hwt = zrt::hw_threads();
  // the copies: one buffer, random words (a buffer of one value reads faster than memory on the B-series, which
  // compress it; membw_probe)
  const size_t total = mbytes * copies;
  cl_mem dbuf = cl.buffer(CL_MEM_READ_WRITE, total), dout = cl.buffer(CL_MEM_READ_WRITE, 64);
  {
    std::vector<uint32_t> h(((size_t)64 << 20) / 4);
    uint64_t s = 0x9e3779b97f4a7c15ull;
    for (size_t off = 0; off < total; off += h.size() * 4) {
      for (auto& w : h) s ^= s << 13, s ^= s >> 7, s ^= s << 17, w = (uint32_t)(s >> 16);
      CL_CHECK(clEnqueueWriteBuffer(cl.queue, dbuf, CL_TRUE, off, std::min(h.size() * 4, total - off), h.data(), 0,
                                    nullptr, nullptr));
    }
    clFinish(cl.queue);
  }
  printf("gemv_grid: %d rows of %d bytes (%d padded), %.1f MB a matrix, %d copies (%.0f MiB), %d launches a test; "
         "GPU threads %u\n", nrows, row_bytes, rw * 16, mbytes / 1e6, copies, total / 1048576.0, launches, hwt);
  printf("%-8s %3s %4s %7s %7s %10s %9s\n", "kernel", "R", "L", "groups", "waves", "us/launch", "GB/s");

  // one test: `launches` launches of k on the copies in turn, appended to the immediate list, one wait at the end
  // (the first pass, not timed: the build's first launch and every copy's first touch)
  auto timed = [&](cl_kernel k, uint32_t lws, uint32_t groups, bool stream_args) {
    ZE_CHECK(zeKernelSetGroupSize(k->k, lws, 1, 1));
    ze_group_count_t gc{groups, 1, 1};
    double best = 1e30;
    for (int pass = 0; pass < 3; ++pass) {
      const auto t0 = clk::now();
      for (int l = 0; l < launches; ++l) {
        const int base = (int)((size_t)(l % copies) * mbytes / 16);
        if (stream_args) set_args(k, 0, dbuf, base, (int)(mbytes / 16), dout);
        else set_args(k, 0, dbuf, base, nrows, rw, dout);
        ZE_CHECK(zeCommandListAppendLaunchKernel(zrt::D().cl, k->k, &gc, nullptr, 0, nullptr));
      }
      zrt::sync();
      const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / launches;
      if (pass > 0) best = std::min(best, us);
    }
    return best;
  };
  auto row = [&](const char* name, int R, uint32_t lws, uint32_t groups, double us) {
    const double waves = hwt ? (double)groups * lws / 16.0 / hwt : 0.0;
    printf("%-8s %3s %4u %7u %7.2f %10.2f %9.1f\n", name, R ? std::to_string(R).c_str() : "-", lws, groups, waves, us,
           mbytes / (us * 1e3));
    fflush(stdout);
  };

  // stream: the grid sizes of a full card (2048 groups of 256, membw_probe's default) down to fewer
  {
    cl_program p = cl.build(kSrc, "-cl-std=CL3.0 -DR=1");
    cl_kernel k = cl.kernel(p, "stream");
    for (uint32_t groups : {4096u, 2048u, 1024u, 544u, 256u, 128u}) row("stream", 0, 256, groups, timed(k, 256, groups, true));
  }
  // rows: the GEMV's split, R rows a sub-group, work-groups of L
  for (int R : {1, 2, 4, 8}) {
    cl_program p = cl.build(kSrc, "-cl-std=CL3.0 -DR=" + std::to_string(R));
    cl_kernel k = cl.kernel(p, "rows");
    const uint32_t sgs = (uint32_t)((nrows + R - 1) / R);
    for (uint32_t lws : {64u, 128u, 256u}) {
      const uint32_t groups = (sgs * 16 + lws - 1) / lws;
      row("rows", R, lws, groups, timed(k, lws, groups, false));
    }
  }
  printf("(the GEMV's own grid for the 27B's IQ3_S gate / up: rows, R 2, L 256; IQ3_XXS through gemv_v: R 4, L 256)\n");
  return 0;
}
