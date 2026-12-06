// DeltaNet recurrence micro-benchmark for one generated token: the engine's gdn_recur (-DFUSE_GATES, as a generation
// step runs it) over GDN_LAYERS distinct states, so each layer's 2 MB state streams from memory as in a token, against
// two copies of the same bytes (the ceiling of a read + write of the state): one with gdn_recur's own access (a work-item
// a state row, vload16 / vstore16), one streaming (sub-group block reads / writes). A second source (GDN_FILE, a whole
// ops.cl) is checked bit for bit against the default (the state written and the output row) and timed the same way.
// Measure back to back (GDN_BUSY=1): with a wait after each kernel, the timestamps end before the state's writes have
// drained to memory, so a read + write kernel looks faster than memory allows. Back to back, gdn_recur and both copies
// sit at ~64-69 GB/s on the 125H (2026-12-06): gdn_recur is at its read + write ceiling.
// usage: gdn_bench [extra build options...]   (run it from the repository's root: it reads zero/kernels/ops.cl)
// env: GDN_NV (v heads, 32: the 35B-A3B; the 27B 48), GDN_NK (k heads, 16), GDN_LAYERS (30), GDN_ITERS (30),
//      GDN_T (tokens, 1), GDN_FILE (another ops.cl to check and time), GDN_LWS (local size, 64 as the engine),
//      GDN_SG16 (the 16-lane form, as Xe2 / Xe3 build it), GDN_FILL_MB (MB written between the states),
//      GDN_BUSY (1: the layers back to back)
#include "../src/clrt.h"
#include <algorithm>
#include <cstring>
#include <random>

static int env(const char* k, int def) { return getenv(k) ? atoi(getenv(k)) : def; }

static const char* kCopy = R"CLC(
// gdn_recur's access: a work-item a 512-byte state row, 8 x vload16 in, 8 x vstore16 out
__kernel void cp_row(__global float* S) {
  __global float* p = S + (size_t)get_global_id(0) * 128;
  float16 v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = vload16(i, p);
#pragma unroll
  for (int i = 0; i < 8; ++i) vstore16(v[i] * 1.0000001f, i, p);
}
// streaming: a sub-group a contiguous 128 x SG floats, block reads then block writes
__attribute__((intel_reqd_sub_group_size(SGW)))
__kernel void cp_blk(__global float* S) {
  __global uint* p = (__global uint*)S + (size_t)(get_global_id(0) / SGW) * 128 * SGW;
  uint8 v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = intel_sub_group_block_read8(p + i * 8 * SGW);
#pragma unroll
  for (int i = 0; i < 16; ++i) intel_sub_group_block_write8(p + i * 8 * SGW, v[i] ^ (uint8)1u);
}
)CLC";

int main(int argc, char** argv) {
  std::string extra;
  for (int i = 1; i < argc; ++i) extra += std::string(" ") + argv[i];
  const int nv = env("GDN_NV", 32), nk = env("GDN_NK", 16), nl = env("GDN_LAYERS", 30), iters = env("GDN_ITERS", 30);
  const int T = env("GDN_T", 1), lws = env("GDN_LWS", 64);
  const int C = (2 * nk + nv) * 128;
  ClRt cl;
  if (!cl.init()) return 1;
  const bool sg8 = !getenv("GDN_SG16");  // (GDN_SG16=1: the 16-lane form, -DNO_SG8, as on Xe2 / Xe3)
  const std::string base = std::string("-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread -DFUSE_GATES") +
                           (sg8 ? "" : " -DNO_SG8") + extra;
  const std::string src0 = read_file("zero/kernels/ops.cl");
  cl_kernel k0 = cl.kernel(cl.build(src0, base), "gdn_recur");
  cl_kernel k1 = nullptr;
  if (getenv("GDN_FILE")) k1 = cl.kernel(cl.build(read_file(getenv("GDN_FILE")), base), "gdn_recur");
  const std::string sgw = sg8 ? "8" : "16";
  cl_program pc = cl.build(kCopy, "-cl-std=CL3.0 -DSGW=" + sgw);
  cl_kernel kr = cl.kernel(pc, "cp_row"), kb = cl.kernel(pc, "cp_blk");
  printf("nv %d nk %d C %d | T %d | %d layers | lanes %s | gdn_recur spill %zu bytes%s\n", nv, nk, C, T, nl, sgw.c_str(),
         cl.spill_bytes(k0), k1 ? (", GDN_FILE spill " + std::to_string(cl.spill_bytes(k1)) + " bytes").c_str() : "");

  const size_t sn = (size_t)nv * 128 * 128;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::vector<float> x((size_t)T * C), ab((size_t)T * 2 * nv), s0(sn), dtb(nv), ssa(nv);
  for (auto& v : x) v = u(rng) * 0.1f;
  for (auto& v : ab) v = u(rng);
  for (auto& v : s0) v = u(rng) * 0.05f;
  for (auto& v : dtb) v = u(rng);
  for (auto& v : ssa) v = -0.5f - 0.5f * (u(rng) + 1.0f);
  cl_mem dx = cl.buffer(CL_MEM_READ_ONLY, x.size() * 4, x.data()), dab = cl.buffer(CL_MEM_READ_ONLY, ab.size() * 4, ab.data());
  cl_mem ddt = cl.buffer(CL_MEM_READ_ONLY, nv * 4, dtb.data()), dsa = cl.buffer(CL_MEM_READ_ONLY, nv * 4, ssa.data());
  cl_mem dout = cl.buffer(CL_MEM_READ_WRITE, (size_t)T * nv * 128 * 4);
  std::vector<cl_mem> st, fill;
  // (GDN_FILL_MB=N: N MB allocated and written between consecutive states, so the states sit in a large footprint as
  //  in the engine (a model's weights and caches around them): the address translation's share, if any)
  const size_t fill_b = (size_t)env("GDN_FILL_MB", 0) << 20;
  for (int l = 0; l < nl; ++l) {
    st.push_back(cl.buffer(CL_MEM_READ_WRITE, sn * 4, s0.data()));
    if (fill_b) {
      fill.push_back(cl.buffer(CL_MEM_READ_WRITE, fill_b));
      const uint32_t z = 0;
      CL_CHECK(clEnqueueFillBuffer(cl.queue, fill.back(), &z, 4, 0, fill_b, 0, nullptr, nullptr));
    }
  }
  CL_CHECK(clFinish(cl.queue));

  auto run = [&](cl_kernel k, cl_mem S, bool gdn, cl_event* ev) {
    size_t g = (size_t)nv * 128, l = (size_t)lws;
    if (gdn) {
      int c = C, nk_ = nk, nv_ = nv, t = T;
      set_args(k, 0, dx, c, dab, nk_, nv_, S, t, dout, S, ddt, dsa);
    } else {
      set_args(k, 0, S);
      if (k == kb) l = 64;
    }
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 1, nullptr, &g, &l, 0, nullptr, ev));
  };
  // bit for bit: both kernels from the same state, the state and the output compared
  if (k1) {
    std::vector<float> sa(sn), sb(sn), oa((size_t)T * nv * 128), ob(oa.size());
    for (int pass = 0; pass < 2; ++pass) {
      CL_CHECK(clEnqueueWriteBuffer(cl.queue, st[0], CL_TRUE, 0, sn * 4, s0.data(), 0, nullptr, nullptr));
      run(pass ? k1 : k0, st[0], true, nullptr);
      CL_CHECK(clEnqueueReadBuffer(cl.queue, st[0], CL_TRUE, 0, sn * 4, (pass ? sb : sa).data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl.queue, dout, CL_TRUE, 0, oa.size() * 4, (pass ? ob : oa).data(), 0, nullptr, nullptr));
    }
    size_t ds = 0, dO = 0;
    for (size_t i = 0; i < sn; ++i) ds += memcmp(&sa[i], &sb[i], 4) != 0;
    for (size_t i = 0; i < oa.size(); ++i) dO += memcmp(&oa[i], &ob[i], 4) != 0;
    printf("GDN_FILE against the default: %zu of %zu state values and %zu of %zu outputs differ -> %s\n", ds, sn, dO,
           oa.size(), ds || dO ? "DIFFERENT" : "bit for bit");
  }
  const double bytes = 2.0 * sn * 4 + (double)T * (C + 2 * nv + nv * 128) * 4;
  // (GDN_BUSY=1: the layers enqueued back to back, the events read after each pass: the GPU busy without gaps, as in
  //  a generation step, instead of a wait after each kernel)
  const bool busy = env("GDN_BUSY", 0) != 0;
  auto timeit = [&](const char* name, cl_kernel k, bool gdn) {
    std::vector<double> tt;
    for (int it = 0; it < iters + 1; ++it) {
      double a = 0;
      std::vector<cl_event> ev(nl);
      for (int l = 0; l < nl; ++l) {
        run(k, st[l], gdn, &ev[l]);
        if (!busy) CL_CHECK(clWaitForEvents(1, &ev[l]));
      }
      CL_CHECK(clFinish(cl.queue));
      for (auto e : ev) { a += ClRt::event_ms(e); clReleaseEvent(e); }
      if (it) tt.push_back(a / nl);
    }
    std::sort(tt.begin(), tt.end());
    const double med = tt[tt.size() / 2], lo = tt[0];
    printf("%-22s %7.1f us a layer (best %.1f) -> %5.1f GB/s\n", name, med * 1e3, lo * 1e3, bytes / med / 1e6);
  };
  timeit("gdn_recur (default)", k0, true);
  if (k1) timeit("gdn_recur (GDN_FILE)", k1, true);
  timeit("copy, gdn's access", kr, false);
  timeit("copy, block streaming", kb, false);
  if (k1) timeit("gdn_recur (default)", k0, true);
  return 0;
}
