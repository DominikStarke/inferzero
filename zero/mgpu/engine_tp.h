// inferzero tensor parallel: one model split over several GPUs (--gpus N), each GPU running an Engine shard
// (zero/mgpu/engine_tp_shard.h says what each holds) on a thread of its own, the shards in lockstep.
//
// The output projections' partial sums meet in host memory: GPUs that cannot reach each other's memory all reach
// pinned host memory of the one context. Which way is chosen from the driver, not the OS (choose_sums: peer access
// reported and the direct copy timed at least 0.8x the host's; ARC_TP_P2P overrides); in practice Windows takes host
// memory (its B60s report no peer access, docs/multi-gpu.md) and Linux can take P2P. Each shard copies its
// part there, waits for its GPU, meets the others at a barrier, then adds every shard's part to its residual stream
// in rank order (the same float sum on every GPU, so their x_ stay identical). Parts alternate between two halves of
// the buffer: a shard can be one projection ahead of another, never two (it would have passed a barrier the other
// had not reached).
//
// GPUs that do reach each other's memory (peer access, as Linux's driver reports for B60s on one PCIe switch or root
// port, issue #17) can do better: TpEngine::choose_sums times the links at start and, when a direct copy is faster
// than the host link, every GPU gets an inbox in its own memory, laid out as a half of the host buffer, which the
// others' parts and sums are copied straight into (one PCIe crossing instead of two; TpComm::p2p). The kernels then
// read their own inbox. The same values are summed in the same order: the logits are the same bit for bit.
//
// ARC_TP_SIM=1: the "GPUs" are all device 0, each shard with its own command list (tests the split on one GPU).
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <immintrin.h>
#include <mutex>
#include <thread>
#include "../io_beat.h"

// a shard left its barrier because another one failed (its own error is the one to report)
// (a barrier's own timeout is one too: the shards are out of step after either)
struct TpAbort : std::runtime_error {
  TpAbort() : std::runtime_error("another GPU's shard failed") {}
  explicit TpAbort(const std::string& m) : std::runtime_error(m) {}
};

struct TpComm {
  int n = 1;
  size_t slot_floats = 0;  // rows x n_embd of one part
  float* host = nullptr;   // pinned host memory: [2 halves][n shards][slot_floats]
  int* flags = nullptr;    // pinned host memory: per shard, its f16 part went out of range (tp_reduce_rs)
  // MTP drafting on a split model (Engine::tp_draft_conf): 4 doubles a shard, one barrier a draft — the shards' highest
  // logit, that row's token and their softmax sums (the vocabulary rows are split, the draft must not be)
  double* draft = nullptr;
  // Direct GPU-to-GPU sums (TpEngine::choose_sums): per GPU an inbox in its own memory, [2 halves][half_b bytes].
  // In a half: the reduce-scatter's f16 parts at k * slot_floats halves and its sums after the N parts (as in host
  // memory), or the one-step f32 sum's parts packed (k * rows * E floats). The f32 failsafe and the flags stay in host
  // memory. Off (empty) when the sums go through host memory.
  bool p2p = false;
  bool p2p_prompt_only = false;  // (ARC_TP_P2P=prompt: the prompt chunks' reduce-scatter direct, the one-step sums of
                                 //  generated tokens through host memory; TpEngine::choose_sums)
  bool p2p_tokens_only = false;  // (the opposite: ARC_TP_DEVSYNC=1 over a link check that chose host memory, 2026-11-24:
                                 //  generated tokens' sums direct, the prompt chunks' reduce-scatter through host memory)
  std::vector<char*> inbox;
  size_t half_b = 0;      // (a half in f16 bytes: the reduce-scatter's form, its offsets are in f16 elements)
  size_t half_b_f32 = 0;  // (a half in f32 bytes: the one-step path copies the parts whole, n + 1 of them)
  // A second, small inbox for the one-step sums of generated tokens and drafts (tp_reduce_at's non-reduce-scatter
  // path: at most 1 + max_drafts rows). The chunk-sized inbox above is what a prompt chunk's reduce-scatter needs
  // (n + 1 parts of chunk rows), and asking for that at load kept 4 Pro B60s from using the direct sums at all at
  // --chunk 1024 and above (1.0 GiB a GPU: the allocation failed, choose_sums fell back to host memory). A generated
  // token's sums need 2 x (n + 1) x rows x E x 2 bytes: 410 KB a GPU at 8 rows, nothing. With both, the prompts take
  // the chunk inbox where it fits and the tokens always go direct (ARC_TP_P2P=1, measured 2026-11-29: tp_add 92.7 ms
  // of a 16-step MTP run through host memory against 3.7 ms direct, 25x, the same logits).
  std::vector<char*> inbox_tok;
  size_t half_b_tok = 0;
  bool p2p_tok = false;  // (direct for a generated token's one-step sum: its own inbox fits)
  std::vector<int> half;   // per shard: the half its next part goes to
  std::atomic<int> arrived{0}, gen{0};
  // GPU-side sums (ARC_TP_DEVSYNC=1, 2026-11-18; direct sums of a generated token, tp_reduce_at): no host wait and no
  // host barrier per sum. Every GPU k holds sem[k][s], one 64-byte slot per sender s in its own memory: the number of the
  // last sum s delivered to it. Sender s copies its part into k's inbox, then (after a barrier on its list, so the copy
  // is done) writes the sum's number into sem[k][s] on its GPU; k's list waits on its GPU until sem[k][s] >= that number
  // for every s, then adds the parts. Intel's memory-semaphore calls (zexCommandListAppendWriteToMemory /
  // WaitOnMemory, the driver's extensions oneCCL uses); the numbers only grow, so nothing is reset: events between
  // GPUs, reset and signalled again a few sums later, hung PVC stacks (driver 25.18) within a few hundred sums in a
  // standalone test; the semaphores did not.
  // The inbox halves stay safe as with the host barrier: s writes half h again two sums later, after its list passed
  // its wait for k's next part, which k sends only after its kernels read half h (k's list is in order).
  bool devsync = false;
  std::vector<uint32_t*> sem;   // per GPU: n slots in its memory, slot s at sem[k] + kSemStride * s
  // (one slot per 64 bytes: the driver writes 8 bytes with a post-sync write, which needs an 8-byte aligned address;
  // a write to a 4-byte aligned word lands on the 8-byte word below it)
  static constexpr int kSemStride = 16;
  std::vector<uint32_t> dseq;   // per shard: the number of its last GPU-side sum (the same on every shard)
  std::vector<uint64_t> devsync_resets;  // per shard: the semaphores zeroed before the 32-bit numbers wrap (tp_reduce_at)
  // (the driver's zex_wait_on_mem_desc_t / zex_write_to_mem_desc_t, level_zero/driver_experimental/zex_common.h: no
  //  stype / pNext. Scopes: 1 sub-device, 2 device, 4 host; waits: 1 ==, 2 !=, 4 >, 8 >=, 16 <, 32 <=)
  struct ZexWait { uint32_t action, scope; };
  struct ZexWrite { uint32_t scope; };
  ze_result_t(__stdcall* zex_wait)(ze_command_list_handle_t, ZexWait*, void*, uint32_t, ze_event_handle_t) = nullptr;
  ze_result_t(__stdcall* zex_write)(ze_command_list_handle_t, ZexWrite*, void*, uint64_t) = nullptr;
  std::atomic<bool> failed{false};  // (a shard threw: the others leave their barrier instead of waiting forever)
  std::atomic<bool> fault{false};   // (a wait gave up on a GPU, barrier or zrt::sync: never in step again, leaked at shutdown)
  std::atomic<int> first_failed{-1};  // (the shard that threw first: its error is the one to report)
  bool served = false;              // (serverz drives shard 0: TpEngine::serve)
  std::atomic<bool> cancel_now{false};  // (served: shard 0's answer to the request's cancel, for every shard)
  std::vector<double> wait_ms;      // per shard: time in reduce from its GPU wait to the barrier's end
  // ARC_TP_PROF=1: where a pipelined sum's host time goes, per shard (see tp_reduce_rs_pipe)
  double prof_evwait = 0, prof_barrier = 0;
  std::vector<int64_t> reduces;       // per shard: how many
  // Failsafe against a GPU that hangs: a shard waiting longer than this at a barrier (ARC_TP_TIMEOUT seconds,
  // default 120: far beyond one layer of a prompt chunk) stops every shard and names the GPUs that did not come.
  // The limit counts from the last expert read from the SSD that finished, or the last kernel build's start or end
  // (zero/io_beat.h): a shard reading its experts or compiling is slow, not hung (DeepSeek-V4.1's cold first prompt
  // over 4 B60s, issue #4; the first runz after an update, PR #100).
  // Each GPU's own waits give up after it too (zrt::Dev::sync_timeout_ns), or once another shard failed.
  double timeout_s = 120;
  std::unique_ptr<std::atomic<int>[]> reached;  // (per shard: 1 + the barrier generation it last reached)
  // The pipelined reduce-scatter (ARC_TP_PIPE, tp_reduce_rs_pipe): per shard, how many pieces of its parts (put_n)
  // and of its sums (res_n) it has in host memory so far, over all sums. The shards make the same sums in the same
  // pieces, so a shard waits until every other one has as many as it has itself. (64-bit: long is 32 on Windows, and
  //  these grow for the life of a load, 2 to 8 a sum: at 64-row chunks a nonstop server could wrap them in ~4 days,
  //  then a shard passed a wait early (wrong sums) or never did; a review, 2026-11-17)
  std::unique_ptr<std::atomic<int64_t>[]> put_n, res_n;
  // ARC_TP_EVSUM=1 (2026-11-18, opt-in): the one-step f32 sums (generation, drafts: under 64 rows) meet on the GPUs
  // instead of the host. A shard's copy of its part is followed by a barrier that signals its event of this sum; every
  // shard's list then waits on all the shards' events of the sum before its tp_add reads the parts: no zrt::sync, no
  // host barrier. Two Arc A770s under Windows spent 73.5 ms of an 81 ms token in 128 such sums (~0.57 ms each, for
  // ~20 KB a part: a host round trip each, issue #35). The same kernels on the same parts in the same order: the
  // logits bit for bit as without it. The events: one host-visible pool for all the shards' devices (one context), a
  // ring of kEvRing per shard, used in two halves. When a shard starts a half, it waits for its GPU, resets its events
  // of that half and meets the others at a barrier: every GPU is idle there (so none still waits on an event of the
  // half's last round), and no shard queues a wait on an event of the new round before every shard reset its own.
  // (Resetting each event just before its reuse, without that barrier, let a shard whose host ran ahead queue a wait
  // on another's event still signalled from the round before: its GPU passed at once and read a part not yet copied,
  // one 2-shard run in three under ARC_TP_SIM.) One sync and barrier per kEvRing / 2 sums, a few tokens' worth,
  // instead of one per sum. The buffer halves stay safe without a barrier per sum: a shard's copy into a half comes
  // after its add of the sum before, which waited for every shard's copy of that sum, each queued after that shard's
  // read of the half.
  static constexpr int kEvRing = 1024;
  bool evsum = false;
  ze_event_pool_handle_t ev_pool = nullptr;
  std::vector<ze_event_handle_t> ev;  // [shard * kEvRing + i]
  std::unique_ptr<std::atomic<int64_t>[]> ev_n;  // per shard: the event sums it queued (the watchdog's progress too)
  // (failsafe: a shard that fails leaves the others' lists waiting on its events: all signalled from the host, so no
  //  GPU stays blocked; what they then add is thrown away with the failed pass)
  //  Audit 2026-11-18: released as soon as a shard throws, not only when wait_done gives up (GPU 0's waits have no
  //  abort, so its list stayed parked on the failed shard's event until the time limit, then the model faulted), and
  //  when the model is held after a fault (TpHold: GPU 0's list is the server's other users' too). A released ring
  //  holds stale signals, so such a pass is never taken as in step: the model is loaded again)
  std::atomic<bool> ev_released{false};
  void release_events() {
    if (ev.empty()) return;
    ev_released = true;
    for (ze_event_handle_t e : ev)
      if (e) zeEventHostSignal(e);
  }
  void wait_all(std::atomic<int64_t>* cnt, int64_t target, int r, const char* what) {
    std::chrono::steady_clock::time_point t0{};
    unsigned long long beat = 0;
    for (long long spins = 0;; ++spins) {
      bool all = true;
      for (int k = 0; k < n && all; ++k) all = cnt[k].load(std::memory_order_acquire) >= target;
      if (all) return;
      if (failed.load(std::memory_order_relaxed)) throw TpAbort();
      if (spins < 4096) {
        _mm_pause();
        continue;
      }
      std::this_thread::yield();
      if (spins % 1024) continue;
      const auto now = std::chrono::steady_clock::now();
      const unsigned long long b = io_beat();  // (an expert read or a kernel build finished: slow, not hung)
      if (t0 == std::chrono::steady_clock::time_point{} || b != beat) t0 = now, beat = b;
      if (std::chrono::duration<double>(now - t0).count() < timeout_s) continue;
      std::string late;
      for (int k = 0; k < n; ++k)
        if (cnt[k].load(std::memory_order_relaxed) < target) late += " " + std::to_string(k);
      int none = -1;
      first_failed.compare_exchange_strong(none, r);
      fault = true;
      failed = true;
      throw TpAbort("multi-GPU: GPU" + late + " did not bring " + what + " within " + std::to_string((int)timeout_s) +
                    " s (a GPU hangs?); restart (or load the model again)");
    }
  }
  void barrier(int r) {
    const int g = gen.load(std::memory_order_acquire);
    reached[r].store(g + 1, std::memory_order_relaxed);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
      arrived.store(0, std::memory_order_relaxed);
      gen.fetch_add(1, std::memory_order_release);
      return;
    }
    std::chrono::steady_clock::time_point t0{};
    unsigned long long beat = 0;
    for (long long spins = 0; gen.load(std::memory_order_acquire) == g; ++spins) {  // (64-bit: an hour of yields, MG5)
      if (failed.load(std::memory_order_relaxed)) throw TpAbort();
      if (spins < 4096) {
        _mm_pause();  // (a token's sums come microseconds apart: spin)
        continue;
      }
      std::this_thread::yield();  // (a prompt chunk's GEMMs take milliseconds: let the core go)
      if (spins % 1024) continue;
      const auto now = std::chrono::steady_clock::now();
      const unsigned long long b = io_beat();  // (an expert read or a kernel build finished: slow, not hung)
      if (t0 == std::chrono::steady_clock::time_point{} || b != beat) t0 = now, beat = b;
      if (std::chrono::duration<double>(now - t0).count() < timeout_s) continue;
      std::string late;
      for (int k = 0; k < n; ++k)
        if (reached[k].load(std::memory_order_relaxed) != g + 1) late += " " + std::to_string(k);
      int none = -1;
      first_failed.compare_exchange_strong(none, r);
      fault = true;
      failed = true;
      throw TpAbort("multi-GPU: GPU" + late + " did not reach the sum within " + std::to_string((int)timeout_s) +
                               " s (a GPU hangs?); restart (or load the model again)");
    }
  }
};

// ARC_TP_OVERLAP=1: a layer-major prompt's sums (forward_layer_major, just-in-time weights) on a thread of their own
// per shard, so the GPU computes while a sum crosses PCIe. Chunk c's FFN sum at layer L is needed only when layer L+1
// reaches chunk c; meanwhile layer L computes chunk c+1's attention (which reads chunk c's KV cache and DeltaNet
// state, both written before that sum). So:
//  - the main thread matmuls a projection into one of two partial buffers (parts), its list signals the job's
//    `ready` event and the job goes to the sum thread's queue; an attention / DeltaNet sum is waited for at once
//    (`done`: the FFN that follows reads its rows), an FFN sum only before the chunk's next layer (tpo_chunk) or the
//    pass's end; a partial buffer is written again only after the job that read it is done
//  - the sum thread runs the sums one after another in the same order on every shard (tp_reduce_at: the same
//    barriers, counters, time limits and f16 failsafe), on a Dev of its own (`dev`: an immediate compute list on the
//    compute group's second queue when there is one, its own copy list and events), waiting for `ready` first and
//    its list signalling `done` last
//  - every wait for the other list's event: on the host, then on the GPU for the signalled event (tpo_wait)
//  - the same kernels on the same values in the same order: the logits bit for bit as without it
//  - events: two per job, never reused within a pass; reset at the next pass's start, when both lists are idle
//  - failsafes: a sum's error is kept, the rest of the queue skipped (their `done` signalled from the host so the
//    main list never waits for good) and thrown on the main thread at its next submit or join; a pass that ends early
//    with sums queued marks the split model failed (the others leave their barriers) and waits for its sum thread;
//    a sum thread stuck in a hang keeps its shard's thread waiting, which TpEngine::wait_done gives up on as before
// Not with MoE (tp_moe_combine's sum stays where it is). Chunk-by-chunk passes have nothing to overlap with, so a dense
// split with resident weights runs its long prompts layer by layer when this is on (Engine::lm_resident_tp, 2026-11-14).
inline bool tpo_wanted() {
  static const bool on = getenv("ARC_TP_OVERLAP") && atoi(getenv("ARC_TP_OVERLAP")) != 0;
  return on;
}
struct Engine::TpOverlap {
  struct Job {
    int rows = 0;
    cl_mem x = nullptr, part = nullptr;
    ze_event_handle_t ready = nullptr, done = nullptr;
  };
  zrt::Dev dev;  // (the sum thread's: zrt::cur there)
  TpKs ks{};     // (the sum thread's own kernels: arguments are set per kernel object)
  cl_mem flag_r = nullptr;  // (this GPU's f16 flag as a kernel argument, made on the main thread)
  cl_mem parts[2] = {};
  ze_event_handle_t part_done[2] = {};  // (the job that last read each partial buffer)
  int next_part = 0;
  std::vector<ze_event_pool_handle_t> pools;
  std::vector<ze_event_handle_t> evs;  // (every event made; the first `used` handed out since the pass began)
  size_t used = 0;
  bool live = false;  // (inside a pass: tp_out queues its sums)
  int chunk = 0;      // (the chunk run_layer is on)
  std::vector<ze_event_handle_t> pend;  // (per chunk: the FFN sum its next layer waits for)
  std::thread th;
  std::mutex mu;
  std::condition_variable cv, idle_cv;
  std::deque<Job> q;
  bool busy = false, quit = false;
  long queued = 0, finished = 0;  // (jobs, for the log)
  std::exception_ptr err;  // (the first sum that failed; the queue after it skipped)
  ze_event_handle_t event() {
    if (used == evs.size()) {
      const uint32_t k = 512;
      ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, k};
      ze_event_pool_handle_t pool = nullptr;
      ZE_CHECK(zeEventPoolCreate(zrt::ctx, &pd, 1, &dev.dev, &pool));
      pools.push_back(pool);
      for (uint32_t i = 0; i < k; ++i) {
        ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, i, 0x4 /* signal: host scope */, 0x2 /* wait: device scope */};
        ze_event_handle_t e = nullptr;
        ZE_CHECK(zeEventCreate(pool, &ed, &e));
        evs.push_back(e);
      }
    }
    return evs[used++];
  }
  // (the queue empty and no job running; the first error, cleared. limit_s > 0: given up on after that, *gave_up set:
  //  a sum thread stuck in a host or driver wait otherwise held its shard's thread for good, and in serverz shard 0's
  //  part of a call has no watchdog, so the server hung; audit 2026-11-14)
  std::exception_ptr wait_idle(double limit_s = 0, bool* gave_up = nullptr) {
    std::unique_lock<std::mutex> lk(mu);
    auto idle = [&] { return q.empty() && !busy; };
    if (limit_s > 0) {
      if (!idle_cv.wait_for(lk, std::chrono::duration<double>(limit_s), idle)) {
        if (gave_up) *gave_up = true;
        return std::make_exception_ptr(zrt::GpuWaitError("the split model's sum thread did not finish within " +
                                                         std::to_string((int)limit_s) + " s (a GPU hangs?)"));
      }
    } else {
      idle_cv.wait(lk, idle);
    }
    std::exception_ptr e = err;
    err = nullptr;
    return e;
  }
};

inline bool Engine::tp_served() const { return tp_->served; }

// A served split model's cancel check: every shard reaches it at the same point of a pass (the same chunks and layers),
// shard 0 asks the request's cancel, and all take its answer (one shard stopping alone would leave the others at a
// barrier). Two barriers: no shard reads the answer after shard 0 wrote the next one.
inline bool Engine::tp_cancelled() {
  TpComm& c = *tp_;
  clFinish(cl_.queue);
  if (opt.tp_rank == 0) c.cancel_now = cancel && cancel();
  c.barrier(opt.tp_rank);
  const bool v = c.cancel_now;
  c.barrier(opt.tp_rank);
  return v;
}

// A split model's mixer pieces gathered into every GPU's hco_ (Engine::hc_gather, engine_flashnext.h): GPU k computed
// the columns [c0_k, c0_k + nc_k) of the E and wrote them at their own place in its hco_; here each GPU's piece goes to
// the shared host buffer, a barrier, and every GPU reads all the pieces back into its own hco_. The pieces do not
// overlap and cover the E, so the result is the whole mixer's output, bit for bit (no sum: a column is one GPU's).
inline void Engine::hc_gather(int c0, int nc, int T) {
  TpComm& c = *tp_;
  const int r = opt.tp_rank, E = hp.n_embd;
  const size_t n = (size_t)T * E;
  if (n > c.slot_floats) throw std::runtime_error("tensor parallel: more rows than the shared buffer holds");
  tp_wrap_host();
  const int h = c.half[r];
  const cl_ulong off = (cl_ulong)h * c.n * c.slot_floats;
  zrt::sync();  // (hc_up1 ran on the engine's queue: the copies below are on the immediate list, which it does not order)
  // (this GPU's piece, row by row: the columns are a run inside each row)
  for (int t = 0; t < T; ++t)
    ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), c.host + off + (size_t)r * c.slot_floats + (size_t)t * E + c0,
                                           hco_->ptr + ((size_t)t * E + c0) * 4, (size_t)nc * 4, nullptr, 0, nullptr));
  zrt::sync();
  c.barrier(r);
  // (every piece back: the shards' ranges, from tp_range, the same on every GPU)
  for (int k = 0; k < c.n; ++k) {
    const TpRange rr = tp_range(E / 256, 1, c.n, k);
    const int k0 = (int)(rr.first * 256), kn = (int)((rr.second - rr.first) * 256);
    for (int t = 0; t < T; ++t)
      ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), hco_->ptr + ((size_t)t * E + k0) * 4,
                                             c.host + off + (size_t)k * c.slot_floats + (size_t)t * E + k0,
                                             (size_t)kn * 4, nullptr, 0, nullptr));
  }
  zrt::sync();
  c.half[r] = h ^ 1;
}

inline void Engine::tp_wrap_host() {
// MTP drafting over a split model's vocabulary rows (Engine::tp_draft_conf, engine_tp_shard.h): the shards' highest
// logit and token, then their softmax sums. Two barriers, no GPU wait of its own: the logits are on the host already.
inline void Engine::tp_draft_conf(const float* l, size_t nl, int& tok, double& p, const std::vector<int>* ids) {
  TpComm& c = *tp_;
  const int r = opt.tp_rank, n = c.n;
  double mx = -1e30;
  size_t at = 0;
  for (size_t i = 0; i < nl; ++i)
    if ((double)l[i] > mx) mx = l[i], at = i;
  double* sl = c.draft + (size_t)r * 4;
  sl[0] = mx;
  // (a reduced draft head: the row's token; else the shard's vocabulary range, row 0 its first)
  sl[1] = (double)(ids ? (*ids)[at] : tpv_.first + (int64_t)at);
  c.barrier(r);
  double gm = -1e30, gtok = 0;
  for (int k = 0; k < n; ++k)  // (rank order: a tie goes to the lower rank, as the whole vocabulary's first row)
    if (c.draft[(size_t)k * 4] > gm) gm = c.draft[(size_t)k * 4], gtok = c.draft[(size_t)k * 4 + 1];
  double zs = 0;
  for (size_t i = 0; i < nl; ++i) zs += std::exp((double)l[i] - gm);
  sl[2] = zs;
  c.barrier(r);
  double z = 0;
  for (int k = 0; k < n; ++k) z += c.draft[(size_t)k * 4 + 2];
  tok = (int)gtok;
  p = 1.0 / z;  // (the highest row's probability: exp(gm - gm) / z)
}

inline void Engine::tp_wrap_host() {  TpComm& c = *tp_;
  if (!tp_host_) {
    tp_host_ = zrt::wrap(c.host, (size_t)2 * c.n * c.slot_floats * 4);
    mems_.push_back(tp_host_);
  }
  if (c.p2p && !tp_in_) {
    tp_in_ = zrt::wrap(c.inbox[opt.tp_rank], 2 * c.half_b);
    mems_.push_back(tp_in_);
  }
  if (c.p2p_tok && !tp_in_tok_) {  // (a generated token's sums: TpComm::inbox_tok, a few rows of their own)
    tp_in_tok_ = zrt::wrap(c.inbox_tok[opt.tp_rank], 2 * c.half_b_tok);
    mems_.push_back(tp_in_tok_);
  }
}
// (direct sums: before this GPU's kernels read half h of its inbox, which other GPUs' copy engines wrote over PCIe,
//  a memory-ranges barrier on its list so no line of an earlier sum's values is read from its caches; the host learnt
//  the copies were done, the GPU itself did not. Skipped when the loader lacks the call)
inline void tp_inbox_fence(const TpComm& c, int r, int h, const std::vector<char*>& box, size_t half_b) {
  if (!zeCommandListAppendMemoryRangesBarrier) return;
  const size_t sz = half_b;
  const void* p = box[r] + (size_t)h * half_b;
  ZE_CHECK(zeCommandListAppendMemoryRangesBarrier(zrt::imm(), 1, &sz, &p, nullptr, 0, nullptr));
}

// From this many rows (prompt chunks) the f16 reduce-scatter; fewer (a generated token, drafts) keep the one-step f32
// sum, whose cost is its latency, not its bytes. ARC_TP_SUM=f32: the one-step f32 sum always (the build before).
// ARC_TP_RS_MIN=N: the reduce-scatter from N rows instead of 64 (to measure on B60s; at least the GPU count)
inline bool tp_rs_rows(int rows, int n) {
  static const int min_rows = [] {
    const char* e = getenv("ARC_TP_SUM");
    if (e != nullptr && std::string(e) == "f32") return INT_MAX;
    const char* m = getenv("ARC_TP_RS_MIN");
    return m ? std::max(1, atoi(m)) : 64;
  }();
  return rows >= min_rows && rows >= n;
}

// (the sum's kernels: this engine's own, or the sum thread's (ARC_TP_OVERLAP), which sets their arguments apart)
inline Engine::TpKs Engine::tp_ks(const TpSum& a) const {
  if (a.bg) return tpo_->ks;
  return TpKs{k_tp_add_, k_tp_half_, k_tp_rs_sum_, k_tp_rs_add_, k_tp_rs_add_r_};
}
inline void Engine::tp_run(const TpSum& a, const char* name, cl_kernel k, size_t g, size_t l) {
  if (!a.bg) return run(name, k, 1, &g, &l);
  CL_CHECK(clEnqueueNDRangeKernel(cl_.queue, k, 1, nullptr, &g, &l, 0, nullptr, nullptr));  // (no profiling there)
}

inline void Engine::tp_reduce_at(int rows, const TpSum& a) {
  TpComm& c = *tp_;
  const int r = opt.tp_rank, E = hp.n_embd;
  {  // (tests of the failsafe: ARC_TP_HANG=r:k, shard r stops for good at its k-th sum, as a GPU that hangs;
     //  ARC_TP_HANG=r:k:wait, it throws there as a GPU wait that gave up (zrt::sync's timeout); once per process)
    struct Hang { int r = -1; long k = 0; bool wait = false; };
    static const Hang hang = [] {
      Hang h;
      const char* e = getenv("ARC_TP_HANG");
      char mode[8] = {};
      if (e && sscanf(e, "%d:%ld:%7s", &h.r, &h.k, mode) >= 2) h.wait = std::string(mode) == "wait";
      return h;
    }();
    static std::atomic<bool> hung{false};
    if (hang.r == r && c.reduces[r] + 1 == hang.k && !hung.exchange(true)) {
      zlog::eprintf("inferzero: ARC_TP_HANG: GPU %d %s at sum %ld\n", r, hang.wait ? "gives up a wait" : "stops", hang.k);
      if (hang.wait) {
        c.fault = true;
        throw zrt::GpuWaitError("GPU " + std::to_string(r) + ": its work did not finish (ARC_TP_HANG)");
      }
      for (;;) std::this_thread::sleep_for(std::chrono::seconds(60));
    }
  }
  const size_t n = (size_t)rows * E;
  if (n > c.slot_floats) throw std::runtime_error("tensor parallel: more rows than the shared buffer holds");
  tp_build();      // (the sum thread: both made before it starts, tpo_begin)
  tp_wrap_host();
  if (tp_rs_rows(rows, c.n)) return tp_reduce_rs(rows, a);
  const TpKs ks = tp_ks(a);
  const int h = c.half[r];
  // (direct: the part to every GPU's inbox, its own included, packed; a part too large for a half, which only
  //  ARC_TP_SUM=f32 makes, goes through host memory as before; every GPU decides alike, from the same rows)
  const bool p2p = c.p2p && !c.p2p_prompt_only && !a.bg && (size_t)c.n * n * 4 <= c.half_b;
  // (a generated token's / a draft pass's one-step sum takes the small inbox (TpComm::inbox_tok) whenever it fits: a
  //  few rows, so it fits however large the chunk is. The chunk's inbox serves the reduce-scatter, which needs n + 1
  //  chunk-sized parts; where a large chunk made that fail, the whole direct path used to be off, and these sums, 134
  //  of a step, each paid a host round trip: tp_add 92.7 ms of a 16-step MTP run against 3.7 ms direct, 2026-11-29)
  const bool fits = (size_t)c.n * n * 4 <= c.half_b_f32;
  const bool tok_sum = c.p2p_tok && (size_t)c.n * n * 4 <= c.half_b_tok;
  const bool p2p = tok_sum || (c.p2p && !c.p2p_prompt_only && !a.bg && fits);
  std::vector<char*>& box = tok_sum ? c.inbox_tok : c.inbox;
  const size_t hb = tok_sum ? c.half_b_tok : c.half_b_f32;
  // (the parts' distance in the shared buffer: the chunk's rows (slot_floats), or this sum's own rows when the sum is a
  //  generated token's. A generated token is n_embd values a part, and at a 4096-row chunk the four parts of 4 B60s lay
  //  80 MB apart: 4 TLB entries and 4 page walks a sum, where 512-row parts (10 MB) cost a fifth of the time. The rows
  //  are what `n` holds too, so a sum that fits packs them tight; a prompt chunk keeps the chunk-wide alignment.)
  size_t stride = std::min(c.slot_floats, n);
  cl_ulong off = (cl_ulong)h * c.n * stride;
  if (p2p) {
    off = (cl_ulong)(h * hb / 4);
    stride = n;
    for (int k = 0; k < c.n; ++k)
      zrt::copy_ok(zrt::imm(), box[k] + (off + (size_t)r * stride) * 4, a.part->ptr, n * 4);
  } else {
    zrt::copy_ok(zrt::imm(), c.host + off + (size_t)r * stride, a.part->ptr, n * 4);
  }
  if (p2p && c.devsync) {  // (ARC_TP_DEVSYNC: the GPUs meet on their own, TpComm::devsync)
    // (the 32-bit wait compares sem >= q: before q passes 2^31 (ARC_TP_DEVSYNC_WRAP for tests), every GPU idle and
    //  past a host barrier, each zeroes its own slots and the numbers start again. Every shard counts the same sums, so
    //  all of them get here at the same one. ~16M tokens of the 27B between resets; a wrap to 0 would have let every
    //  wait pass, the peers' parts read before they landed)
    static const uint32_t wrap = getenv("ARC_TP_DEVSYNC_WRAP") ? (uint32_t)std::max(2, atoi(getenv("ARC_TP_DEVSYNC_WRAP"))) : (1u << 31);
    if (c.dseq[r] + 1 >= wrap) {
      zrt::sync();
      c.barrier(opt.tp_rank);
      const uint32_t z = 0;
      ZE_CHECK(zeCommandListAppendMemoryFill(zrt::imm(), c.sem[r], &z, 4, (size_t)64 * c.n, nullptr, 0, nullptr));
      zrt::sync();
      c.barrier(opt.tp_rank);
      c.dseq[r] = 0;
      ++c.devsync_resets[r];
    }
    const uint32_t q = ++c.dseq[r];
    ze_command_list_handle_t l = zrt::imm();
    ZE_CHECK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));  // (the copies done before the numbers go out)
    TpComm::ZexWrite wd{0x4 /* host scope: visible to the other GPU */};
    for (int k = 0; k < c.n; ++k)
      if (k != r) ZE_CHECK(c.zex_write(l, &wd, c.sem[k] + TpComm::kSemStride * r, (uint64_t)q));
    TpComm::ZexWait wt{0x8 /* greater than or equal */, 0x4 /* host scope */};
    for (int k = 0; k < c.n; ++k)
      if (k != r) ZE_CHECK(c.zex_wait(l, &wt, c.sem[r] + TpComm::kSemStride * k, q, nullptr));
  } else {
    const auto t0 = std::chrono::steady_clock::now();
    zrt::sync();
    c.barrier(opt.tp_rank);
    c.wait_ms[r] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  ++c.reduces[r];
  int nn = (int)n, np = c.n;
  if (p2p) tp_inbox_fence(c, r, h, box, hb);
  set_args(ks.add, 0, a.x, p2p ? (tok_sum ? tp_in_tok_ : tp_in_) : tp_host_, off, nn, np, stride);
  tp_run(a, "tp_add", ks.add, (n / 4 + 255) / 256 * 256, 256);  // (tp_add takes 4 values a thread)
  c.half[r] = h ^ 1;
}

// The f16 reduce-scatter (prompt chunks). GPU r owns rows [rows * r / N, rows * (r + 1) / N). In the half of the
// buffer this sum uses (N f32 slots: room for N f16 parts and the f16 sums):
//  1. its part to f16; every row but its own to its slot (put)
//  2. after a barrier: its rows summed over all parts (tp_rs_sum), added to x, the sums to the shared sums (res)
//  3. after a second barrier: the other GPUs' sums added to x (tp_rs_add)
// Per GPU and sum about 3 (N - 1) / N part sizes of f16 cross PCIe, against 1 + N in f32 for the one-step sum: 4 B60s
// 2.25 f16 (1.1 f32) instead of 5 f32 part sizes, 4.4x fewer bytes; 2 GPUs 4x. (Why one buffer half is enough: a GPU writes this half
// again two sums later, after a barrier the others reach only once their GPU finished reading it.)
// ARC_TP_PIPE (on unless =0): the reduce-scatter in pieces, both directions of every GPU's link at once (tp_reduce_rs_pipe; after
// manoreken2's HostCopy, PR #10: a block cut into pieces copied by two command lists, 1.85x on two B60s). On by
// default since 2026-11-12, measured faster everywhere it ran (the same logits bit for bit): 27B 4K prompt over 2 Pro
// B60s 1,298.9 -> 1,368.8 tok/s, over 4 1,629.6 -> 1,734.0 (issue #4, package fffaf1a); a 27B IQ4_XS 32K prompt over
// two Arcs, the second on PCIe x4, 903.9 -> 1,033.7 (Reddit). ARC_TP_PIPE=0: the three steps one after another, as
// before. ARC_TP_PIPE_PIECES=N: pieces per GPU block (default: ~2 MB of f16 each, 2-8)
constexpr int kTpPipeMax = 8;
inline bool tp_pipe_on() {
  static const bool on = !getenv("ARC_TP_PIPE") || atoi(getenv("ARC_TP_PIPE")) != 0;
  return on;
}
inline int tp_pipe_pieces(int rows, int n, int E) {
  static const int forced = getenv("ARC_TP_PIPE_PIECES") ? atoi(getenv("ARC_TP_PIPE_PIECES")) : 0;
  const int min_rows = rows / n;  // (the smallest block: rows * b / n .. rows * (b + 1) / n)
  int p = forced > 0 ? forced : (int)((size_t)min_rows * E * 2 / ((size_t)2 << 20));
  p = std::max(forced > 0 ? 1 : 2, std::min(p, kTpPipeMax));
  return std::max(1, std::min(p, min_rows));
}

inline void Engine::tp_reduce_rs(int rows, const TpSum& a) {
  if (tp_pipe_on()) return tp_reduce_rs_pipe(rows, a);
  const TpKs ks = tp_ks(a);
  TpComm& c = *tp_;
  const int r = opt.tp_rank, E = hp.n_embd, N = c.n;
  const size_t n = (size_t)rows * E, i0 = (size_t)rows * r / N * E, i1 = (size_t)rows * (r + 1) / N * E;
  if (!tp_h_) tp_h_ = buf((size_t)max_chunk * E * 2);
  const int h = c.half[r];
  const size_t stride = c.slot_floats;  // (halves per part)
  char* region = (char*)(c.host + (size_t)h * N * c.slot_floats);
  char* put = region + (size_t)r * stride * 2;
  char* res = region + (size_t)N * stride * 2;
  char* dev = (char*)tp_h_->ptr;
  int nn = (int)n, ia = (int)i0, ib = (int)i1;
  auto barrier = [&] {
    const auto t0 = std::chrono::steady_clock::now();
    zrt::sync();
    c.barrier(opt.tp_rank);
    c.wait_ms[r] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  // (failsafe: a part beyond f16's range, flagged by tp_half on any GPU, makes every GPU sum this one in f32)
  static const float lim = getenv("ARC_TP_F16_LIMIT") ? (float)atof(getenv("ARC_TP_F16_LIMIT")) : 65504.0f;  // (tests)
  if (!tp_flag_) {
    tp_flag_ = zrt::wrap(c.flags, (size_t)N * sizeof(int));
    mems_.push_back(tp_flag_);
  }
  c.flags[r] = 0;
  const cl_ulong fo = (cl_ulong)r * sizeof(int);
  // (less 1/1024: each part's f16 may round up half an ulp, and N parts at the limit summed to inf; kernel audit)
  float lim_n = lim * (1.0f - 1.0f / 1024) / N;
  set_args(ks.half, 0, a.part, tp_h_, nn, a.bg ? tpo_->flag_r : from(tp_flag_, fo), lim_n, ia, ib);
  size_t g1 = (n / 8 + 255) / 256 * 256, l1 = 256;  // (tp_half takes 8 values a thread)
  tp_run(a, "tp_sum", ks.half, g1, l1);
  if (i0 > 0) ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), put, dev, i0 * 2, nullptr, 0, nullptr));
  if (n > i1) ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), put + i1 * 2, dev + i1 * 2, (n - i1) * 2, nullptr, 0, nullptr));
  barrier();
  bool over = false;  // (every GPU reads all flags after the barrier: they decide alike; a flag is cleared for the
  for (int k = 0; k < N; ++k) over = over || ((volatile int*)c.flags)[k] != 0;  // next sum only after the next barrier)
  if (over) {  // the one-step f32 sum in the same buffer half (no GPU reads its f16 parts any more)
    static std::atomic<long> warned{0};
    if (r == 0 && warned++ < 3) zlog::eprintf("inferzero: a partial sum beyond f16's range: summed in f32 (failsafe)\n");
    const cl_ulong off = (cl_ulong)h * N * c.slot_floats;
    zrt::copy_ok(zrt::imm(), c.host + off + (size_t)r * stride, a.part->ptr, n * 4);
    barrier();
    ++c.reduces[r];
    int np = N;
    cl_ulong st = stride;
    set_args(ks.add, 0, a.x, tp_host_, off, nn, np, st);
    tp_run(a, "tp_add", ks.add, (n / 4 + 255) / 256 * 256, 256);  // (4 values a thread)
    c.half[r] = h ^ 1;
    return;
  }
  const cl_ulong put_off = (cl_ulong)h * N * c.slot_floats * 2, str = stride, res_off = put_off + (cl_ulong)N * stride;
  set_args(ks.rs_sum, 0, a.x, a.part, tp_host_, put_off, str, N, r, ia, ib, tp_h_);
  size_t g2 = (i1 - i0 + 255) / 256 * 256;
  if (i1 > i0) tp_run(a, "tp_sum", ks.rs_sum, g2, l1);
  if (i1 > i0) ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), res + i0 * 2, dev + i0 * 2, (i1 - i0) * 2, nullptr, 0, nullptr));
  barrier();
  ++c.reduces[r];
  set_args(ks.rs_add, 0, a.x, tp_host_, res_off, nn, ia, ib);
  tp_run(a, "tp_sum", ks.rs_add, g1, l1);
  c.half[r] = h ^ 1;
}

// The same reduce-scatter in pieces (ARC_TP_PIPE=1). Every GPU block (rows [T b / N, T (b + 1) / N)) is cut into P
// pieces of rows, the same on every GPU. This GPU's copy list (zrt::tp_copy_list, a copy engine) puts the pieces of
// its part to host memory, while its compute list already sums the pieces of its own block that every GPU has put:
// the puts go GPU -> host while the sums read host -> GPU. Then its sums' pieces go out the same way while the others'
// sums come in. Shards learn about each other's pieces from TpComm::put_n / res_n (host counters), the copy list about
// this GPU's kernels from events. Each value is summed by the same kernels' arithmetic in the same order as in
// tp_reduce_rs: the same results, bit for bit.
//  - the f16 failsafe: every GPU's flag is final once every GPU has put its first piece (its tp_half ran before);
//    then all decide alike, and an overflow finishes every put before the one-step f32 sum overwrites the buffer half
//  - reuse of a buffer half (written again two sums later): a GPU's puts of the next sum wait for its kernels of this
//    one (the copy list waits for tp_half, after them on the in-order compute list), so a GPU that has seen every
//    other GPU's first piece of the next sum knows they all finished reading this half
//  - every wait has the barrier's time limit and leaves when another GPU failed
inline void Engine::tp_reduce_rs_pipe(int rows, const TpSum& a) {
  const TpKs ks = tp_ks(a);
  TpComm& c = *tp_;
  const int r = opt.tp_rank, E = hp.n_embd, N = c.n;
  const size_t n = (size_t)rows * E, i0 = (size_t)rows * r / N * E, i1 = (size_t)rows * (r + 1) / N * E;
  const int P = tp_pipe_pieces(rows, N, E);
  auto piece = [&](int b, int p, size_t& p0, size_t& p1) {  // (values [p0, p1) of block b's piece p)
    const size_t R0 = (size_t)rows * b / N, R1 = (size_t)rows * (b + 1) / N;
    p0 = (R0 + (R1 - R0) * p / P) * E;
    p1 = (R0 + (R1 - R0) * (p + 1) / P) * E;
  };
  if (!tp_h_) tp_h_ = buf((size_t)max_chunk * E * 2);
  if (!tp_flag_) {
    tp_flag_ = zrt::wrap(c.flags, (size_t)N * sizeof(int));
    mems_.push_back(tp_flag_);
  }
  const int h = c.half[r];
  const size_t stride = c.slot_floats;
  char* region = (char*)(c.host + (size_t)h * N * c.slot_floats);
  char* put = region + (size_t)r * stride * 2;
  char* res = region + (size_t)N * stride * 2;
  char* dev = (char*)tp_h_->ptr;
  // (direct, TpComm::p2p: block k's pieces straight to GPU k's inbox, this GPU's sums to every other GPU's; the
  //  kernels read their own inbox. The same offsets within a half as in host memory)
  const bool p2p = c.p2p && !c.p2p_tokens_only && !a.bg;  // (p2p_tokens_only: the prompt's sums through host memory)
  auto put_to = [&](int k) { return p2p ? c.inbox[k] + (size_t)h * c.half_b + (size_t)r * stride * 2 : put; };
  auto res_to = [&](int k) { return p2p ? c.inbox[k] + (size_t)h * c.half_b + (size_t)N * stride * 2 : res; };
  cl_mem shared = p2p ? tp_in_ : tp_host_;
  ze_command_list_handle_t cp = zrt::tp_copy_list();
  // (events: 0 tp_half done; 1 + p piece p put; 1 + kTpPipeMax + p piece p summed; 1 + 2 kTpPipeMax + p its sums put.
  //  The copy list is idle here (every event of the last sum was waited for), so they can be reset)
  zrt::list_wait(cp);
  ze_event_handle_t evH = zrt::tp_event(0);
  auto ev_put = [](int p) { return zrt::tp_event(1 + p); };
  auto ev_sum = [](int p) { return zrt::tp_event(1 + kTpPipeMax + p); };
  auto ev_res = [](int p) { return zrt::tp_event(1 + 2 * kTpPipeMax + p); };
  ZE_CHECK(zeEventHostReset(evH));
  for (int p = 0; p < P; ++p) {
    ZE_CHECK(zeEventHostReset(ev_put(p)));
    ZE_CHECK(zeEventHostReset(ev_sum(p)));
    ZE_CHECK(zeEventHostReset(ev_res(p)));
  }
  const auto t0 = std::chrono::steady_clock::now();
  auto waited = [&] { c.wait_ms[r] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
  // (ARC_TP_PROF=1: what the host waits on in a pipelined sum)
  static const bool prof_on = getenv("ARC_TP_PROF") && atoi(getenv("ARC_TP_PROF")) != 0;
  auto pb = [&] {  // (a host barrier, timed)
    const auto q = std::chrono::steady_clock::now();
    c.barrier(r);
    if (prof_on) c.prof_barrier += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q).count();
  };
  // 1. the part to f16 (and range-checked), then its other blocks' pieces put by the copy list, piece by piece
  static const float lim = getenv("ARC_TP_F16_LIMIT") ? (float)atof(getenv("ARC_TP_F16_LIMIT")) : 65504.0f;  // (tests)
  c.flags[r] = 0;
  const cl_ulong fo = (cl_ulong)r * sizeof(int);
  float lim_n = lim * (1.0f - 1.0f / 1024) / N;
  int nn = (int)n, ia = (int)i0, ib = (int)i1;
  set_args(ks.half, 0, a.part, tp_h_, nn, a.bg ? tpo_->flag_r : from(tp_flag_, fo), lim_n, ia, ib);
  size_t g1 = (n / 8 + 255) / 256 * 256, l1 = 256;  // (tp_half takes 8 values a thread)
  tp_run(a, "tp_sum", ks.half, g1, l1);
  ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), evH, 0, nullptr));
  ZE_CHECK(zeCommandListAppendBarrier(cp, nullptr, 1, &evH));
  for (int p = 0; p < P; ++p) {
    for (int k = 0; k < N; ++k) {
      if (k == r) continue;
      size_t p0, p1;
      piece(k, p, p0, p1);
      if (p1 > p0) ZE_CHECK(zeCommandListAppendMemoryCopy(cp, put_to(k) + p0 * 2, dev + p0 * 2, (p1 - p0) * 2, nullptr, 0, nullptr));
    }
    ZE_CHECK(zeCommandListAppendBarrier(cp, ev_put(p), 0, nullptr));
  }
  // 2. the first pieces of every GPU: the f16 flags are final
  zrt::event_wait(ev_put(0));
  const int64_t base_put = c.put_n[r].fetch_add(1, std::memory_order_acq_rel) + 1;
  c.wait_all(c.put_n.get(), base_put, r, "the first piece of its part");
  bool over = false;
  for (int k = 0; k < N; ++k) over = over || ((volatile int*)c.flags)[k] != 0;
  if (over) {  // (every GPU: its puts finished, then the one-step f32 sum in the same buffer half)
    static std::atomic<long> warned{0};
    if (r == 0 && warned++ < 3) zlog::eprintf("inferzero: a partial sum beyond f16's range: summed in f32 (failsafe)\n");
    zrt::event_wait(ev_put(P - 1));
    pb();
    const cl_ulong off = (cl_ulong)h * N * c.slot_floats;
    zrt::copy_ok(zrt::imm(), c.host + off + (size_t)r * stride, a.part->ptr, n * 4);
    zrt::sync();
    c.barrier(r);
    waited();
    ++c.reduces[r];
    int np = N;
    cl_ulong st = stride;
    set_args(ks.add, 0, a.x, tp_host_, off, nn, np, st);
    tp_run(a, "tp_add", ks.add, (n / 4 + 255) / 256 * 256, 256);  // (4 values a thread)
    c.half[r] = h ^ 1;
    return;
  }
  // 3. piece by piece: once every GPU has put it, this GPU's own block summed (tp_rs_sum over the piece's values) and
  //    the piece's sums put by the copy list
  const cl_ulong put_off = p2p ? (cl_ulong)(h * c.half_b / 2) : (cl_ulong)h * N * c.slot_floats * 2, str = stride,
                 res_off = put_off + (cl_ulong)N * stride;
  // (on 4+ GPUs with P2P, appending res barriers/copies onto `cp` while `cp` is still draining put pieces p=1..P-1
  //  can deadlock the copy engine against the compute queue; drain all put pieces first there)
  if (p2p && N > 2 && P > 1) {
    zrt::event_wait(ev_put(P - 1));
    const int64_t t = c.put_n[r].fetch_add(P - 1, std::memory_order_acq_rel) + (P - 1);
    c.wait_all(c.put_n.get(), t, r, "all pieces of its part");
  }
  for (int p = 0; p < P; ++p) {
    if (p > 0) {
      const auto q = std::chrono::steady_clock::now();
    if (p > 0 && !(p2p && N > 2)) {
      zrt::event_wait(ev_put(p));
      if (prof_on) c.prof_evwait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q).count();
      const auto q2 = std::chrono::steady_clock::now();
      const int64_t t = c.put_n[r].fetch_add(1, std::memory_order_acq_rel) + 1;
      c.wait_all(c.put_n.get(), t, r, "a piece of its part");
      if (prof_on) c.prof_barrier += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q2).count();
    }
    size_t p0, p1;
    piece(r, p, p0, p1);
    if (p2p) tp_inbox_fence(c, r, h, c.inbox, c.half_b);
    if (p1 > p0) {
      int pa = (int)p0, pb = (int)p1;
      set_args(ks.rs_sum, 0, a.x, a.part, shared, put_off, str, N, r, pa, pb, tp_h_);
      tp_run(a, "tp_sum", ks.rs_sum, (p1 - p0 + 255) / 256 * 256, l1);
    }
    ze_event_handle_t es = ev_sum(p);
    ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), es, 0, nullptr));
    ZE_CHECK(zeCommandListAppendBarrier(cp, nullptr, 1, &es));
    if (p1 > p0) {
      if (!p2p) ZE_CHECK(zeCommandListAppendMemoryCopy(cp, res + p0 * 2, dev + p0 * 2, (p1 - p0) * 2, nullptr, 0, nullptr));
      else
        for (int k = 0; k < N; ++k)
          if (k != r) ZE_CHECK(zeCommandListAppendMemoryCopy(cp, res_to(k) + p0 * 2, dev + p0 * 2, (p1 - p0) * 2, nullptr, 0, nullptr));
    }
    ZE_CHECK(zeCommandListAppendBarrier(cp, ev_res(p), 0, nullptr));
  }
  // 4. piece by piece: once every GPU has put its sums of it, the other blocks' sums added (tp_rs_add_r per block)
  for (int p = 0; p < P; ++p) {
    zrt::event_wait(ev_res(p));
    const int64_t t = c.res_n[r].fetch_add(1, std::memory_order_acq_rel) + 1;
    c.wait_all(c.res_n.get(), t, r, "a piece of its sums");
    if (p2p) tp_inbox_fence(c, r, h, c.inbox, c.half_b);
    for (int k = 0; k < N; ++k) {
      if (k == r) continue;
      size_t p0, p1;
      piece(k, p, p0, p1);
      if (p1 <= p0) continue;
      int ja = (int)p0, jb = (int)p1;
      set_args(ks.rs_add_r, 0, a.x, shared, res_off, ja, jb);
      tp_run(a, "tp_sum", ks.rs_add_r, (p1 - p0 + 255) / 256 * 256, l1);
    }
  }
  waited();
  ++c.reduces[r];
  c.half[r] = h ^ 1;
}

// ---- ARC_TP_OVERLAP (see TpOverlap above)
inline void Engine::tpo_begin(int nch) {
  if (!tp_on() || !tpo_wanted() || tp_moe() || opt.dry) return;
  TpComm& c = *tp_;
  const int r = opt.tp_rank, E = hp.n_embd;
  if (!tpo_) {
    // (everything the sums would make on first use, made here on the shard's own thread: the sum thread allocates
    //  nothing, and finds every buffer it names in its Dev's list of buffers)
    tp_build();
    tp_wrap_host();
    if (!tp_part_) tp_part_ = buf((size_t)max_chunk * E * 4);
    if (!tp_h_) tp_h_ = buf((size_t)max_chunk * E * 2);
    if (!tp_flag_) {
      tp_flag_ = zrt::wrap(c.flags, (size_t)c.n * sizeof(int));
      mems_.push_back(tp_flag_);
    }
    tpo_ = new TpOverlap;
    TpOverlap& o = *tpo_;
    o.parts[0] = tp_part_;
    o.parts[1] = buf((size_t)max_chunk * E * 4);
    o.flag_r = from(tp_flag_, (size_t)r * sizeof(int));
    o.ks = TpKs{cl_.kernel(tp_prog_, "tp_add"), cl_.kernel(tp_prog_, "tp_half"), cl_.kernel(tp_prog_, "tp_rs_sum"),
                cl_.kernel(tp_prog_, "tp_rs_add"), cl_.kernel(tp_prog_, "tp_rs_add_r")};
    zrt::Dev& d = zrt::D();
    o.dev.dev = d.dev;
    o.dev.index = d.index;
    o.dev.guard = &d;
    for (cl_mem m : x_views_) o.dev.mems.insert(m);
    for (cl_mem m : {o.parts[0], o.parts[1], tp_h_, tp_host_, tp_flag_, o.flag_r}) o.dev.mems.insert(m);
    // (an immediate list on the compute group: its second queue when it has one, so the sums' kernels run beside the
    //  main list's GEMMs; else the same queue, still correct)
    uint32_t ng = 0;
    ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, nullptr));
    std::vector<ze_command_queue_group_properties_t> gp(ng);
    for (auto& g : gp) g.stype = ZE_STYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, gp.data()));
    uint32_t ord = 0, idx = 0;
    for (uint32_t i = 0; i < ng; ++i)
      if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) {
        ord = i;
        idx = gp[i].numQueues > 1 ? 1 : 0;
        break;
      }
    ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, ord, idx, 2 /* in order */, 2 /* asynchronous */, 0};
    ZE_CHECK(zeCommandListCreateImmediate(zrt::ctx, d.dev, &qd, &o.dev.cl));
    zlog::eprintf("inferzero: GPU %d: ARC_TP_OVERLAP: the prompt's sums on a thread of their own, %s (queue group %u, queue %u)\n",
                  d.index, idx ? "the second compute queue" : "the same compute queue", ord, idx);
    o.th = std::thread([this] { tpo_loop(); });
  }
  TpOverlap& o = *tpo_;
  if (o.used) {  // (the last pass's events: both lists idle once the main list is, as every sum was waited for)
    zrt::sync();
    for (size_t i = 0; i < o.used; ++i) ZE_CHECK(zeEventHostReset(o.evs[i]));
    o.used = 0;
  }
  o.pend.assign(nch, nullptr);
  o.part_done[0] = o.part_done[1] = nullptr;
  o.next_part = 0;
  o.chunk = 0;
  o.live = true;
}
inline bool Engine::tpo_out(const char* name, const GpuWeight& w, int Mp, int act32) {
  TpOverlap& o = *tpo_;
  if (!o.live) return false;
  {
    std::lock_guard<std::mutex> lk(o.mu);
    if (o.err) {  // (a sum failed: stop the pass here; the guard waits for the queue, TpoPass)
      std::exception_ptr e = o.err;
      o.err = nullptr;
      std::rethrow_exception(e);
    }
  }
  // (rows the sum thread does not know (not a chunk view of x_all_): this sum on the main thread, as without the
  //  switch, once the queue is empty, so the sums stay in order)
  if (!o.dev.mems.count(x_) || o.chunk < 0 || o.chunk >= (int)o.pend.size()) {
    tpo_join();  // (also the last sums' kernels on the GPU: they use tp_h_)
    return false;
  }
  const int s = o.next_part;
  o.next_part ^= 1;
  if (o.part_done[s]) tpo_wait(o.part_done[s]);
  linear(name, w, Mp, o.parts[s], hp.n_embd, 0, 0, act32);
  TpOverlap::Job j;
  j.rows = cur_T_;
  j.x = x_;
  j.part = o.parts[s];
  j.ready = o.event();
  j.done = o.event();
  ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), j.ready, 0, nullptr));
  o.part_done[s] = j.done;
  {
    std::lock_guard<std::mutex> lk(o.mu);
    o.q.push_back(j);
    ++o.queued;
  }
  o.cv.notify_one();
  if (!strcmp(name, "gemm_down")) {
    if (o.pend[o.chunk]) tpo_wait(o.pend[o.chunk]);
    o.pend[o.chunk] = j.done;  // (waited for when this chunk's next layer starts)
  } else {
    tpo_wait(j.done);  // (the FFN reads these rows next)
  }
  return true;
}
inline void Engine::tpo_chunk(int c) {
  if (!tpo_ || !tpo_->live) return;
  TpOverlap& o = *tpo_;
  o.chunk = c;
  if (c >= 0 && c < (int)o.pend.size() && o.pend[c]) {
    tpo_wait(o.pend[c]);
    o.pend[c] = nullptr;
  }
}
// (the sum thread given up on: the model faulted, so it is never freed while that thread may still use it, TpHold)
inline void Engine::tpo_gave_up() {
  tp_->fault = true;
  int none = -1;
  tp_->first_failed.compare_exchange_strong(none, opt.tp_rank);
  tp_->failed = true;
}
inline void Engine::tpo_join() {
  if (!tpo_ || !tpo_->live) return;
  bool gave_up = false;
  std::exception_ptr e = tpo_->wait_idle(tp_->timeout_s + 30, &gave_up);
  if (gave_up) {
    tpo_gave_up();
    std::rethrow_exception(e);
  }
  tpo_gpu_done();
  if (e) std::rethrow_exception(e);
}
// (the main list waits for the last two sums on the GPU: after them the sum list is done with every buffer, so what
//  the main list runs next (a cancel's state restore, a sum of its own, the next generation step) cannot overlap them)
inline void Engine::tpo_gpu_done() {
  for (ze_event_handle_t d : tpo_->part_done)
    if (d) tpo_wait(d);
}
// A wait of one list for the other's event: first on the host (the time limit and abort of zrt::event_wait), then on
// the GPU, where it passes at once and has the waiting side see the other's writes (device scope). Never a GPU wait
// for an event not yet signalled: a GPU with one compute queue (this laptop's iGPU) runs both lists in it, and a wait
// there for the other list's later work never ends (seen: both shards stopped until the 120-s limit)
inline void Engine::tpo_wait(ze_event_handle_t e) {
  zrt::event_wait(e);
  ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), nullptr, 1, &e));
}
inline void Engine::tpo_end() {
  if (!tpo_ || !tpo_->live) return;
  TpOverlap& o = *tpo_;
  bool gave_up = false;
  std::exception_ptr e = o.wait_idle(tp_->timeout_s + 30, &gave_up);
  if (gave_up) {
    o.live = false;
    tpo_gave_up();
    std::rethrow_exception(e);
  }
  for (ze_event_handle_t& p : o.pend)
    if (p) {
      tpo_wait(p);
      p = nullptr;
    }
  tpo_gpu_done();
  o.live = false;
  if (e) std::rethrow_exception(e);
}
inline void Engine::tpo_abandon() {
  if (!tpo_ || !tpo_->live) return;
  TpOverlap& o = *tpo_;
  o.live = false;
  bool pending;
  {
    std::lock_guard<std::mutex> lk(o.mu);
    pending = !o.q.empty() || o.busy;
  }
  if (pending) {  // (this shard stops with sums queued: the others would wait for its later sums; they leave instead)
    TpComm& c = *tp_;
    int none = -1;
    c.first_failed.compare_exchange_strong(none, opt.tp_rank);
    c.failed = true;
  }
  bool gave_up = false;
  o.wait_idle(tp_->timeout_s + 30, &gave_up);  // (its error, if any, is the second one: the pass's own goes on)
  if (gave_up) {
    tpo_gave_up();
    return;
  }
  try {  // (signalled by now, by its list or from the host after a failure; a GPU that hangs: the wait's limit)
    tpo_gpu_done();
  } catch (...) {  // (a destructor's caller: the pass's own error goes on)
  }
}
inline void Engine::tpo_loop() {
  TpOverlap& o = *tpo_;
  TpComm& c = *tp_;
  zrt::cur = &o.dev;
  zrt::tp_guarded = true;
  for (;;) {
    TpOverlap::Job j;
    bool skip;
    {
      std::unique_lock<std::mutex> lk(o.mu);
      o.cv.wait(lk, [&] { return o.quit || !o.q.empty(); });
      if (o.q.empty()) return;
      j = o.q.front();
      o.q.pop_front();
      o.busy = true;
      skip = o.err || c.failed.load();
    }
    std::exception_ptr e;
    if (!skip) {
      try {
        tpo_wait(j.ready);
        tp_reduce_at(j.rows, TpSum{j.x, j.part, true});
        ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), j.done, 0, nullptr));
      } catch (...) {  // (as TpEngine::loop: the others leave their barriers)
        e = std::current_exception();
        int none = -1;
        c.first_failed.compare_exchange_strong(none, opt.tp_rank);
        c.failed = true;
        skip = true;
      }
    }
    if (skip) ZE_CHECK(zeEventHostSignal(j.done));  // (the main list's waits for it end; the model is broken now)
    std::lock_guard<std::mutex> lk(o.mu);
    if (e && !o.err) o.err = e;
    o.busy = false;
    ++o.finished;
    if (o.q.empty()) o.idle_cv.notify_all();
  }
}
inline void Engine::tpo_free() {
  if (!tpo_) return;
  TpOverlap* o = tpo_;
  if (o->th.joinable()) {
    {
      std::lock_guard<std::mutex> lk(o->mu);
      o->quit = true;
    }
    o->cv.notify_all();
    o->th.join();
  }
  // (its lists drain: every wait there follows a signal of the main list, idle by now (release_all), or of its own)
  for (ze_command_list_handle_t l : {o->dev.cl_tp, o->dev.cl})
    if (l) {
      zeCommandListHostSynchronize(l, UINT64_MAX);
      zeCommandListDestroy(l);
    }
  for (cl_kernel k : {o->ks.add, o->ks.half, o->ks.rs_sum, o->ks.rs_add, o->ks.rs_add_r})
    if (k) clReleaseKernel(k);
  for (ze_event_handle_t e : o->evs) zeEventDestroy(e);
  for (ze_event_pool_handle_t p : o->pools) zeEventPoolDestroy(p);
  for (ze_event_handle_t e : o->dev.tp_ev)
    if (e) zeEventDestroy(e);
  delete o;
  tpo_ = nullptr;
}

// N shards of one model, each on its own GPU and thread; forward() runs them together and joins their logits.
class TpEngine {
 public:
  TpEngine(const std::string& path, EngineOptions o, int n) : n_(n) {
    try {
      start(path, o);
    } catch (...) {
      shutdown();  // (no destructor runs after a throwing constructor: its threads must stop here)
      throw;
    }
  }
  ~TpEngine() { shutdown(); }
  TpEngine(const TpEngine&) = delete;
  TpEngine& operator=(const TpEngine&) = delete;
  int gpus() const { return n_; }
  Engine& shard(int r) { return *shards_[r]; }
  TpComm& comm() { return comm_; }
  int vocab() const { return (int)logits_.size(); }
  // Feeds tokens on every shard; the full vocabulary's logits of the last one (each shard's rows in rank order).
  const std::vector<float>& forward(const int* tokens, int n) {
    run_all([&](int r) { shards_[r]->forward(tokens, n); });
    return joined();
  }
  // the full vocabulary's logits after row `row` of the last pass (every shard's keep_rows set before it: runz
  // --kl-ref's prompt path); each shard's head reads its own copy of the row, no sum
  const std::vector<float>& logits_at(int row) {
    run_all([&](int r) { shards_[r]->logits_at(row); });
    return joined();
  }
  const std::vector<float>& joined() {  // (each shard's vocabulary rows in rank order)
    size_t at = 0;
    for (int r = 0; r < n_; ++r) {
      const size_t per = (size_t)shards_[r]->n_logits();
      const std::vector<float>& l = shards_[r]->logits_host();
      std::copy(l.begin(), l.begin() + per, logits_.begin() + at);
      at += per;
    }
    return logits_;
  }
  // load_state on every shard AT THE SAME TIME, each from its own bytes: load_state calls reset() first, which is a
  // TpMirror call (all shards at one point) -- driving the shards one after the other made shard 0's reset run a job on
  // peers that were not in load_state yet, which is the barrier fault that left a restored conversation without its
  // context (2026-11-25).
  bool load_parts_run_all(const std::vector<const std::vector<uint8_t>*>& part) {
    std::vector<std::exception_ptr> errs((size_t)n_);
    std::vector<int> all;
    for (int r = 0; r < n_; ++r) all.push_back(r);
    run_on(all, [&, this](int r) {
      Engine& s = *shards_[r];
      errs[(size_t)r] = nullptr;
      if (r >= (int)part.size() || !part[(size_t)r]) {
        errs[(size_t)r] = std::make_exception_ptr(std::runtime_error("load_state: no part"));
        return;
      }
      const std::vector<uint8_t>* mine = part[(size_t)r];
      size_t at = 0;
      TpEngine* const saved = s.tp_engine_;
      s.tp_engine_ = nullptr;  // (this shard's own part: reset() below must not mirror a job onto its peers, which are
                               //  in this same call -- that is what made the load fail and left a restored conversation
                               //  without its context)
      try {
        if (!s.load_state([mine, &at](void* p, size_t k) {
              if (at + k > mine->size()) return false;
              memcpy(p, mine->data() + at, k);
              at += k;
              return true;
            }))
          errs[(size_t)r] = std::make_exception_ptr(std::runtime_error("load_state"));
      } catch (...) {
        errs[(size_t)r] = std::current_exception();
      }
      s.tp_engine_ = saved;
    }, false, false);
    for (size_t r = 0; r < errs.size(); ++r) {
      if (!errs[r]) continue;
      if (getenv("ARC_STATE_CMP")) {
        try {
          std::rethrow_exception(errs[r]);
        } catch (const std::exception& x) {
          zlog::eprintf("inferzero: load_parts_run_all: GPU %zu: %s\n", r, x.what());
        } catch (...) {
          zlog::eprintf("inferzero: load_parts_run_all: GPU %zu: unknown exception\n", r);
        }
      }
      return false;
    }
    return true;
  }
  // save_state on every shard AT THE SAME TIME, each into a buffer of its own, then the parts in rank order.
  // run_on's job is a shard's own turn between two jobs -- it does not stand at a barrier while it runs -- so all of
  // them can write together; writing them one after the other left the others waiting at a sum's barrier until the
  // 120 s timeout (2026-11-25). A TpMirror call cannot be used: it runs the shards' jobs and shard 0's own one after
  // the other, which is the same problem, and every shard writing one stream crashed the first time.
  // (the parts and the sink hold the state once between them, not twice: each part goes out and is let go as soon as
  //  it is there, shard 0's before the others are waited for. At a 256K conversation the state is 9 GiB, and holding
  //  it twice was 18 GiB of RAM -- the save then failed with std::bad_alloc, 2026-11-27)
  // (the sink must see the parts in rank order, but every shard reads at the same time: shard 0 streams straight into
  //  the sink (it runs on the calling thread), the others write their part to a file of its own and it is streamed
  //  into the sink afterwards. So no shard's part is ever held whole in RAM -- one 256 MB piece at a time, as
  //  segs_out reads them. The temp files are removed as they are copied)
  template <class Out_>
  bool save_parts_run_all(const Out_& out, int keep_from, bool host_snapshot) {
    std::vector<std::string> tmp((size_t)n_);
    std::vector<std::exception_ptr> errs((size_t)n_);
    auto one = [&, this](int r) {
      Engine& s = *shards_[r];
      TpEngine* const saved = s.tp_engine_;
      s.tp_engine_ = nullptr;  // (this shard's own part, not the split's again)
      errs[(size_t)r] = nullptr;
      try {
        if (r == 0) {  // (this thread: straight into the sink, in rank order)
          // (the part's length in front, as load_parts_run_all reads it: known before the bytes, from the layout)
          const int64_t len = (int64_t)s.saved_size(keep_from);
          if (!out(&len, 8) || !s.save_state(out, keep_from, host_snapshot))
            errs[(size_t)r] = std::make_exception_ptr(std::runtime_error("save_state"));
        } else {
          tmp[(size_t)r] = state_tmp_path(r);
          FILE* f = fopen(tmp[(size_t)r].c_str(), "wb");
          if (!f) throw std::runtime_error("cannot write " + tmp[(size_t)r]);
          bool ok = false;
          try {
            ok = s.save_state(f, keep_from, host_snapshot);
          } catch (...) {
            fclose(f);
            std::error_code ec;
            std::filesystem::remove(tmp[(size_t)r], ec);
            throw;
          }
          if (fclose(f) != 0 || !ok) throw std::runtime_error("save_state to " + tmp[(size_t)r]);
        }
      } catch (...) {
        errs[(size_t)r] = std::current_exception();
      }
      s.tp_engine_ = saved;
    };
    // (shard 0 runs here (this thread IS its engine), the others on their own threads: run_on would wait for shard 0
    //  in wait_done, which this thread never leaves -- "GPU 1 still has a job running")
    // (the last job's shards may still be clearing their w_[r].has: wait for them to be ready again)
    for (int i = 0; i < 200 && n_ > 1; ++i) {
      bool busy = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        for (int r = 1; r < n_; ++r) busy = busy || w_[r].has || stuck_[r];
      }
      if (!busy) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (n_ > 1) start_others([&](int r) { one(r); });
    one(0);
    bool ok = !errs[0];
    if (n_ > 1)
      for (const auto& e : wait_others())
        if (e) ok = false;
    for (int r = 1; r < n_ && ok; ++r) {
      if (errs[(size_t)r]) {
        ok = false;
        break;
      }
      // (its length in front, as shard 0's: the file's own size, known before it is copied)
      std::error_code sz;
      const int64_t len = (int64_t)std::filesystem::file_size(tmp[(size_t)r], sz);
      ok = !sz && out(&len, 8) && copy_file_into(tmp[(size_t)r], out);
      std::error_code ec;
      std::filesystem::remove(tmp[(size_t)r], ec);
    }
    if (!ok)  // (a failed save leaves no temp files behind)
      for (int r = 1; r < n_; ++r) {
        std::error_code ec;
        std::filesystem::remove(tmp[(size_t)r], ec);
      }
    return ok;
  }
  // a shard's part in a file of its own, streamed into the sink a piece at a time
  static std::string state_tmp_path(int r) {
    std::error_code ec;
    const std::filesystem::path d = std::filesystem::temp_directory_path(ec);
    const std::string base = "inferzero-tp" + std::to_string(r) + "-" + std::to_string((uint64_t)time(nullptr)) + "-" +
                             std::to_string((uint64_t)(uintptr_t)&d);
    return (ec ? std::filesystem::path(".") : d / base).string();
  }
  template <class Out_>
  static bool copy_file_into(const std::string& path, const Out_& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<uint8_t> buf((size_t)256 << 20);
    bool ok = true;
    for (;;) {
      const size_t n = fread(buf.data(), 1, buf.size(), f);
      if (n && !(ok = out(buf.data(), n))) break;
      if (n < buf.size()) break;  // (EOF, or a read error: ferror below)
    }
    ok = ok && !ferror(f);
    fclose(f);
    return ok;
  }

  // MTP drafting on every shard (zero/engine_drafters.h): each shard drafts in its own state, the decision taken over
  // the whole vocabulary by Engine::tp_draft_conf, so all of them get the same drafts. `spec` holds the verification
  // pass's logits rows (each the whole vocabulary, as forward()'s).
  std::vector<int> mtp_draft(int tok, int max_drafts, const std::vector<int>* hist = nullptr) {
    std::vector<int> d;
    run_all([&](int r) {
      std::vector<int> x = shards_[r]->mtp_draft(tok, max_drafts, hist);
      if (r == 0) d = std::move(x);
    });
    return d;
  }
  const std::vector<float>& verify(int tok, const std::vector<int>& drafts) {
    run_all([&](int r) { shards_[r]->verify(tok, drafts); });
    return spec_joined((int)drafts.size() + 1);
  }
  const std::vector<float>& spec_joined(int rows) {
    const size_t V = (size_t)vocab();
    spec_.assign(V * (size_t)rows, 0.0f);
    size_t at = 0;
    for (int r = 0; r < n_; ++r) {
      const size_t per = (size_t)shards_[r]->n_logits();
      const std::vector<float>& l = shards_[r]->spec_logits_host();
      for (int b = 0; b < rows; ++b) std::copy(l.begin() + b * per, l.begin() + (b + 1) * per, spec_.begin() + b * V + at);
      at += per;
    }
    return spec_;
  }
  void verify_done(int accepted) { run_all([&](int r) { shards_[r]->verify_done(accepted); }); }
  void reset() {  // (the bound slot)
    run_all([&](int r) { shards_[r]->reset(); });
    std::fill(comm_.half.begin(), comm_.half.end(), 0);
  }
  // serverz --gpus: shard 0 becomes the server's engine, its state-changing calls mirrored on the other shards
  // (zero/mgpu/tp_mirror.h); call before the first request
  void serve() {
    comm_.served = true;
    shards_[0]->tp_front_ = this;
  }
  // the mirror's two halves: the other shards start a job and return at once; then they are waited for, giving
  // each one's error (null: none)
  void start_others(std::function<void(int)> job) {
    if (broken_) throw std::runtime_error("a GPU's shard failed earlier: restart (or load the model again)");
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (int r = 1; r < n_; ++r)  // (as run_on: never over a job still running, MG3)
        if (w_[r].has || stuck_[r]) throw std::runtime_error("multi-GPU: GPU " + std::to_string(r) + " still has a job running");
      for (int r = 1; r < n_; ++r) {
        w_[r].job = job;
        w_[r].has = true;
        w_[r].err = nullptr;
      }
      pending_ = n_ - 1;
    }
    cv_.notify_all();
  }
  std::vector<std::exception_ptr> wait_others() {
    std::unique_lock<std::mutex> lk(mu_);
    wait_done(lk);
    std::vector<std::exception_ptr> e;
    for (int r = 1; r < n_; ++r) e.push_back(w_[r].err);
    return e;
  }
  void set_broken() { broken_ = true; }
  bool broken() const { return broken_; }  // (serverz loads the model again)
  // a wait gave up on a GPU, or a thread was given up on: such a TpEngine is never deleted (TpHold), as a thread
  // still running on it would touch freed memory
  bool faulted() const { return comm_.fault; }
  // the GPUs' waits back to no limit and no fault flag, so the next model on these GPUs does not inherit them. From
  // shutdown: no abort either (the shards' destructors wait for their GPUs, and a wait that threw there would end the
  // process). For a faulted split model left unfreed (TpHold, release_stuck): every GPU's abort set instead, so a
  // thread given up on but still polling its wait leaves it rather than polling that GPU's list forever (only split
  // models' threads read it, zrt::tp_guarded; the next split model sets every GPU's again, start)
  // set once a faulted split model was left unfreed (TpHold): no other split model in this process
  static std::atomic<bool>& leaked_fault() {
    static std::atomic<bool> v{false};
    return v;
  }
  void disarm(bool release_stuck = false) {
    static std::atomic<bool> gone{true};
    if (release_stuck) {
      leaked_fault() = true;
      comm_.release_events();  // (a model held after a fault: no GPU list, GPU 0's shared one, left on its events)
    }
    for (int r = 0; r < n_ && r < (int)zrt::devs.size(); ++r) {
      zrt::devs[r]->abort = release_stuck || leaked_fault() ? &gone : nullptr;  // (a model left earlier: its threads still leave)
      zrt::devs[r]->sync_timeout_ns = UINT64_MAX;
      zrt::devs[r]->fault = nullptr;
    }
  }
  // Conversation slots (EngineOptions::slots): every shard binds the same slot; forward() feeds the bound one.
  int slot_count() const { return shards_[0]->slot_count(); }
  int batch_rows() const { return shards_[0]->batch_rows(); }
  bool batch_ok() const { return shards_[0]->batch_ok(); }
  void bind(int s) { run_all([&](int r) { shards_[r]->bind(s); }); }
  // One generation step of several slots (row b: the next token of slots[b]), as Engine::forward_batch: a step's sums
  // carry B rows for the latency of one. Returns B rows of the full vocabulary's logits.
  const std::vector<float>& forward_batch(const std::vector<int>& slots, const std::vector<int>& toks) {
    const int B = (int)slots.size();
    run_all([&](int r) { shards_[r]->forward_batch(slots, toks); });
    const size_t V = logits_.size();
    if (batch_logits_.size() < V * B) batch_logits_.resize(V * B);
    size_t at = 0;
    for (int r = 0; r < n_; ++r) {
      const size_t per = (size_t)shards_[r]->n_logits();
      const std::vector<float>& l = shards_[r]->batch_logits_host();
      for (int b = 0; b < B; ++b) std::copy(l.begin() + b * per, l.begin() + (b + 1) * per, batch_logits_.begin() + b * V + at);
      at += per;
    }
    return batch_logits_;
  }

 private:
  void start(const std::string& path, const EngineOptions& o) {
    const int n = n_;
    if (n < 2 || n > 64) throw std::runtime_error("--gpus: 2 to 64");
    const bool sim = getenv("ARC_TP_SIM") && atoi(getenv("ARC_TP_SIM")) != 0;
    {
      ClRt rt;  // (the runtime: context and device 0, made here before any shard thread)
      if (!rt.init()) throw std::runtime_error("cannot start Level Zero");
      std::string err;
      if (ClRt::open_devices(n, sim, err) != n) throw std::runtime_error("--gpus " + std::to_string(n) + ": " + err);
    }
    zlog::eprintf("inferzero: %d GPUs%s\n", n, sim ? " (ARC_TP_SIM: all on GPU 0)" : "");
    comm_.n = n;
    comm_.half.assign(n, 0);
    comm_.wait_ms.assign(n, 0.0);
    comm_.reduces.assign(n, 0);
    // (5 s to an hour: a huge value made the nanoseconds' cast below undefined, self audit MG5)
    if (const char* t = getenv("ARC_TP_TIMEOUT")) {
      const double v = atof(t);
      comm_.timeout_s = std::isfinite(v) ? std::clamp(v, 5.0, 3600.0) : 120.0;
    }
    // (a split model left after a GPU fault, TpHold: its threads may still run and read every GPU's abort / fault;
    //  a new split model would get its flags set by them, self audit MG2. One GPU then, the server's failsafe)
    if (leaked_fault())
      throw std::runtime_error("--gpus: a GPU fault earlier left a split model's threads running: restart the server for several GPUs");
    comm_.reached.reset(new std::atomic<int>[n]);
    for (int r = 0; r < n; ++r) comm_.reached[r] = 0;
    comm_.put_n.reset(new std::atomic<int64_t>[n]);
    comm_.res_n.reset(new std::atomic<int64_t>[n]);
    for (int r = 0; r < n; ++r) comm_.put_n[r] = comm_.res_n[r] = 0;
    for (int r = 0; r < n; ++r) {  // (GPU 0's waits keep no abort: the server's other users, Whisper, share it)
      zrt::devs[r]->sync_timeout_ns = (uint64_t)(comm_.timeout_s * 1e9);
      zrt::devs[r]->fault = &comm_.fault;
      zrt::devs[r]->abort = r > 0 ? &comm_.failed : nullptr;  // (GPU 0: an abort a faulted model left, disarm, cleared)
    }
    stuck_.assign(n, 0);
    shards_.resize(n);
    w_.resize(n);
    for (int r = 0; r < n; ++r) w_[r].th = std::thread([this, r, life = life_] { loop(r, life); });
    // shard 0 first (it compiles and caches the kernels the others then load), then the others one after another:
    // made together (kernels built, the XMX check, buffers allocated on several GPUs of one context at once), 3 and 4
    // B60s ended at random in the driver's "Abort was called at 252 line" (issue #4, 2026-10-31).
    // ARC_TP_PARALLEL_LOAD=1: the others together again (faster to load; for tests)
    const int oom_rank = getenv("ARC_TP_OOM") ? atoi(getenv("ARC_TP_OOM")) : -1;
    auto make = [&, o, life = life_](int r) mutable {
      EngineOptions so = o;
      so.tp_rank = r;
      so.tp_size = n;
      zrt::oom_throws = true;  // (failsafe: a shard short of memory throws, the server loads on one GPU instead)
      zrt::oom_test = r == oom_rank;
      std::unique_ptr<Engine> made;
      try {
        made = std::make_unique<Engine>(path, so);
      } catch (...) {
        zrt::oom_throws = zrt::oom_test = false;
        throw;
      }
      zrt::oom_throws = zrt::oom_test = false;
      std::lock_guard<std::mutex> alive(life->mu);  // (given up on while it loaded: its TpEngine may be gone)
      if (life->gone) {
        made.release();  // (left, as a stuck shard is)
        return;
      }
      made->tp_ = &comm_;
      made->tp_engine_ = this;
      shards_[r] = std::move(made);
    };
    run_on({0}, make, false, false);  // (loads: no barrier to show progress, not watched)
    const bool together = getenv("ARC_TP_PARALLEL_LOAD") && atoi(getenv("ARC_TP_PARALLEL_LOAD")) != 0;
    std::vector<int> rest;
    for (int r = 1; r < n; ++r) rest.push_back(r);
    if (together && !rest.empty()) run_on(rest, make, false, false);
    else
      for (int r : rest) run_on({r}, make, false, false);
    Engine& e0 = *shards_[0];
    // (failsafe: the shards run the same passes only with the same weight layout and chunk; GPUs with different free
    //  memory could choose otherwise, and their barriers would then not meet)
    for (int r = 1; r < n; ++r)
      if (shards_[r]->w8_resident != e0.w8_resident || shards_[r]->max_chunk != e0.max_chunk || shards_[r]->ctx != e0.ctx)
        throw std::runtime_error("--gpus: GPU " + std::to_string(r) + " chose another weight layout than GPU 0 (W8 " +
                                 (shards_[r]->w8_resident ? "resident" : "just-in-time") + ", chunk " +
                                 std::to_string(shards_[r]->max_chunk) + ", ctx " + std::to_string(shards_[r]->ctx) +
                                 "): give --budget, --chunk and --ctx");
    comm_.slot_floats = (size_t)e0.max_chunk * e0.hp.n_embd;
    zrt::oom_throws = true;
    try {
      comm_.host = (float*)zrt::host_alloc((size_t)2 * n * comm_.slot_floats * 4);
      comm_.flags = (int*)zrt::host_alloc((size_t)n * sizeof(int));
      comm_.draft = (double*)zrt::host_alloc((size_t)n * 4 * sizeof(double));
    } catch (...) {
      zrt::oom_throws = false;
      throw;
    }
    zrt::oom_throws = false;
    for (int r = 0; r < n; ++r) comm_.flags[r] = 0;
    for (int r = 0; r < n * 4; ++r) comm_.draft[r] = 0.0;
    comm_.ev_n.reset(new std::atomic<int64_t>[n]);
    for (int r = 0; r < n; ++r) comm_.ev_n[r] = 0;
    // (ARC_TP_EVSUM, events between the GPUs for a generated token's sums, removed 2026-11-24 (#89): it hung or
    //  failed on several drivers, and ARC_TP_DEVSYNC=1 (#90, memory semaphores) does the same and passed on 2 B70s)
    if (getenv("ARC_TP_EVSUM") && atoi(getenv("ARC_TP_EVSUM")) != 0)
      zlog::eprintf("inferzero: ARC_TP_EVSUM was removed (#89): ARC_TP_DEVSYNC=1 meets a generated token's sums on the GPUs "
                    "instead; the sums go as without it\n");
    // (each GPU's host staging buffer (zrt::staging) at a prompt chunk's input now, one GPU at a time. Grown later,
    //  during the first long prompt, the shards' threads allocated pinned host memory at the same moment, and with
    //  four Data Center GPU Max 1550 stacks (driver 25.18) zeMemAllocHost failed now and then with out of device
    //  memory, in Engine::embed -> zrt::staging, with ~960 GiB of RAM free. ARC_TP_STAGE_PRE=0: as before)
    static const bool stage_pre = !(getenv("ARC_TP_STAGE_PRE") && atoi(getenv("ARC_TP_STAGE_PRE")) == 0);
    if (stage_pre && !sim)
      for (int q = 0; q < n; ++q)
        run_on({q}, [&](int r) {
          const Engine& e = *shards_[r];
          // (short of host memory: a throw, which the server turns into a load on one GPU, not the process's end)
          zrt::oom_throws = true;
          try {
            zrt::staging((size_t)e.max_chunk * std::max(e.hp.hce(), e.hp.n_embd) * 4);
          } catch (...) {
            zrt::oom_throws = false;
            throw;
          }
          zrt::oom_throws = false;
        });
    choose_sums(sim);
    size_t vocab = 0;
    for (int r = 0; r < n; ++r) vocab += (size_t)shards_[r]->n_logits();
    logits_.assign(vocab, 0.0f);
  }
  // (ARC_TP_EVSUM's events: removed 2026-11-24, #89; nothing makes them now, the release and free calls are no-ops)
  void free_events() {
    for (ze_event_handle_t e : comm_.ev)
      if (e) zeEventDestroy(e);
    comm_.ev.clear();
    if (comm_.ev_pool) zeEventPoolDestroy(comm_.ev_pool);
    comm_.ev_pool = nullptr;
    comm_.evsum = false;
  }
  // the shards freed (each on its own GPU's thread), the threads ended, the shared memory freed; from the
  // destructor or a constructor that threw part way
  void shutdown() {
    comm_.release_events();  // (no list left waiting on a failed shard's event: their frees can finish)
    // (first the GPUs' waits back to no limit and no abort: a shard's destructor waits for its GPU, and a wait that
    //  threw there would end the process. After a wait gave up on a GPU (fault) its work may still be queued: then
    //  nothing is freed, the server says to restart)
    disarm();
    const bool fault = comm_.fault;
    // (stuck_ read under mu_, as wait_done writes it and a stuck thread reads it there: self audit MG4)
    auto is_stuck = [this](int r) {
      std::lock_guard<std::mutex> g(mu_);
      return r < (int)stuck_.size() && stuck_[r];
    };
    if (!w_.empty() && !fault) {  // (after a failure too: the GPUs that answer get their memory back, for a load again)
      // (the shards taken out here, so a free that is given up on touches nothing of this TpEngine when it ends; one
      //  limit for all the frees, not the 10 s after a failure that wait_done gives passes, nor none: a free after a
      //  failure took longer than 10 s and its thread was left on a TpEngine then freed, or a GPU that stopped while
      //  freeing hung the unload for good. Audit 2026-11-14)
      std::vector<int> made;
      std::vector<Engine*> raw(shards_.size(), nullptr);
      for (int r = 0; r < (int)shards_.size(); ++r)
        if (shards_[r] && !is_stuck(r)) {
          made.push_back(r);
          raw[r] = shards_[r].release();
        }
      free_limit_s_ = comm_.timeout_s + 30;
      try {
        if (!made.empty()) {
#ifdef _WIN32
          run_on(made, [raw](int r) { delete raw[r]; }, true, false);
#else
          // (Linux: one shard at a time, each still on its own thread: Intel's Linux runtime faulted while two
          //  shards freed their kernels and modules at once, B70 with ARC_TP_SIM, pull request #24 by chumbleyjl.
          //  One deadline for all of them; after a free given up on, the shards left are left too, as its thread
          //  may still be freeing and a second free at the same time is what faulted)
          const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(free_limit_s_);
          for (int r : made) {
            const double left = std::chrono::duration<double>(until - std::chrono::steady_clock::now()).count();
            if (left <= 0) break;
            free_limit_s_ = left;
            try {
              run_on({r}, [raw](int q) { delete raw[q]; }, true, false);
            } catch (...) {
              break;
            }
          }
#endif
        }
      } catch (const std::exception& ex_) { LOG_WRN("inferzero: freeing the split model's shards failed: %s\n", ex_.what()); } catch (...) { LOG_WRN("inferzero: freeing the split model's shards failed\n"); }
      free_limit_s_ = 0;
    }
    {
      std::lock_guard<std::mutex> g(mu_);
      quit_ = true;
    }
    cv_.notify_all();
    bool any_stuck = false;
    for (int r = 0; r < (int)w_.size(); ++r) {
      if (!w_[r].th.joinable()) continue;
      if (is_stuck(r)) {
        w_[r].th.detach();  // (a thread stuck in the driver: never joined; its shard and the shared memory leak)
        any_stuck = true;
      } else {
        w_[r].th.join();
      }
    }
    if (any_stuck || fault) {  // (the shards and the shared memory a stuck thread or a busy GPU may still touch: left)
      for (auto& sh : shards_) sh.release();
      if (any_stuck) {
        {
          std::lock_guard<std::mutex> g(life_->mu);
          life_->gone = true;  // (the threads left running touch nothing of this TpEngine when their jobs end)
        }
        disarm(true);  // (no other split model while they run; their GPU waits leave at the next piece)
      }
      return;
    }
    shards_.clear();  // (after a failure: whatever is left, freed here)
    free_events();
    if (comm_.host) zrt::mem_free(zrt::ctx, comm_.host);
    if (comm_.flags) zrt::mem_free(zrt::ctx, comm_.flags);
    if (comm_.draft) zrt::mem_free(zrt::ctx, comm_.draft);
    for (char* p : comm_.inbox)
      if (p) zrt::mem_free(zrt::ctx, p);
    comm_.inbox.clear();
    for (uint32_t* p : comm_.sem)  // (ARC_TP_DEVSYNC's semaphores)
      if (p) zrt::mem_free(zrt::ctx, p);
    comm_.sem.clear();
    comm_.devsync = false;
    comm_.p2p = false;
    comm_.p2p_prompt_only = false;
    comm_.p2p_tokens_only = false;
    comm_.flags = nullptr;
    comm_.host = nullptr;
  }
  // one copy's speed in GB/s on this GPU's copy list (the one the prompt sums use): the best of 4 after 2 warm-ups
  // (a copy the driver refuses: -1, the link not used. One that does not finish within 20 s: an error that says how
  //  to load without the direct path; a peer link the driver reports but the IOMMU blocks may do either)
  struct CopyStuck : std::runtime_error {
    using std::runtime_error::runtime_error;
  };
  static double link_gbps(void* dst, const void* src, size_t b, const char* what) {
    ze_command_list_handle_t l = zrt::tp_copy_list();
    double best = 1e30;
    for (int i = 0; i < 6; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      if (zeCommandListAppendMemoryCopy(l, dst, src, b, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) return -1;
      const ze_result_t w = zeCommandListHostSynchronize(l, 20000000000ull);
      if (w != ZE_RESULT_SUCCESS)
        throw CopyStuck(std::string("--gpus: a timed copy ") + what + " did not finish (0x" +
                                 [&] { char h[16]; snprintf(h, sizeof h, "%x", (unsigned)w); return std::string(h); }() +
                                 "): restart with ARC_TP_P2P=0 to keep the sums in host memory");
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (i >= 2) best = std::min(best, s);
    }
    return b / std::max(best, 1e-9) / 1e9;
  }
  // How the sums cross between GPUs on this machine, from its links timed once here (16 MB copies, one GPU at a time):
  // through pinned host memory, which every GPU reaches, or straight into the other GPUs' memory (TpComm::p2p) when
  // the driver reports peer access between every pair and the slowest direct copy is at least 0.8x the slowest
  // direction of the host links. Both, and the choice, go to the log. (Why direct wins at equal links: through host
  // memory a GPU's kernels read the other GPUs' parts across PCIe while they compute; direct, they read their own
  // memory. Two Pro B60s at 14.1 GB/s direct and 14.2 through host, issue #17: the 27B's 4K prompt 1,384-1,442 ->
  // 1,578-1,630 tok/s, generation 36.1 -> 37.8, the logits identical; the first rule, 1.1x, kept them on host memory)
  // ARC_TP_P2P=0: host memory always; =1: direct whenever peer access is there (under ARC_TP_SIM too, where every
  // inbox is on GPU 0: a test of the data flow). Not with ARC_TP_OVERLAP (its sum thread's copies stay as they are).
  // Failsafe: no memory for the inboxes (2 x (N + 1) x chunk x n_embd x 2 bytes per GPU), host memory.
  void choose_sums(bool sim) {
    const int n = n_;
    const char* e = getenv("ARC_TP_P2P");
    // (-1: by the links. "prompt" (2026-11-19): direct for the prompt's reduce-scatter only, generated tokens' sums
    //  through host memory. hibagus's 4 stacks of Max 1550s (Xe Link between cards, issue #48): peer access made the
    //  512-token prompt 2,137-2,161 -> 2,548-2,573 tok/s but a generated token's step 19.7-20.0 -> 20.4-20.9 ms, and
    //  the links' timing (31 GB/s direct against 46 through host memory) chose host memory for both)
    const bool prompt_only = e && std::string(e) == "prompt";
    const int want = prompt_only ? 1 : e && *e ? atoi(e) : -1;
    std::vector<int> all;
    for (int r = 0; r < n; ++r) all.push_back(r);
    bool peer = sim || zeDeviceCanAccessPeer != nullptr;
    for (int i = 0; i < n && peer && !sim; ++i)
      for (int j = 0; j < n && peer; ++j) {
        uint8_t v = 0;
        if (i != j && (zeDeviceCanAccessPeer(zrt::devs[i]->dev, zrt::devs[j]->dev, &v) != ZE_RESULT_SUCCESS || !v)) peer = false;
      }
    // the links, timed (not under ARC_TP_SIM: one GPU's copies to itself say nothing)
    const size_t tb = std::min((size_t)16 << 20, (size_t)2 * n * comm_.slot_floats * 4);
    std::vector<char*> tmp(n, nullptr);
    std::vector<double> d2h(n, 0), h2d(n, 0);
    std::vector<std::vector<double>> pp(n, std::vector<double>(n, 0));
    bool timed = false, refused = false;  // (refused: peer access reported, a direct copy refused)
    // (ARC_TP_LINKS_SIM=1: timed under ARC_TP_SIM too, GPU 0 to itself: a test of the timing on one GPU)
    const bool time_sim = getenv("ARC_TP_LINKS_SIM") && atoi(getenv("ARC_TP_LINKS_SIM")) != 0;
    if ((!sim || time_sim) && want != 0) {
      struct Free {  // (also when a timed copy throws; not when one did not finish: it may still write them)
        std::vector<char*>& v;
        bool keep = false;
        ~Free() {
          if (keep) return;
          for (char* p : v)
            if (p) zrt::mem_free(zrt::ctx, p);
        }
      } free_tmp{tmp};
      // (one GPU at a time, as the shards are made: allocations on several GPUs at once ended in the driver's abort
      //  on 3 and 4 B60s, issue #4)
      for (int q = 0; q < n; ++q)
        run_on({q}, [&](int r) {
          zrt::oom_throws = true;
          try { tmp[r] = (char*)zrt::device_alloc(tb); } catch (const std::exception&) {}  // (out of memory: checked below)
          zrt::oom_throws = false;
        }, false, false);
      timed = std::all_of(tmp.begin(), tmp.end(), [](char* p) { return p != nullptr; });
      if (timed) {
        try {
          for (int q = 0; q < n; ++q)
            run_on({q}, [&](int r) {
              d2h[r] = link_gbps(comm_.host, tmp[r], tb, "to host memory");
              h2d[r] = link_gbps(tmp[r], comm_.host, tb, "from host memory");
              for (int k = 0; k < n && peer; ++k)
                if (k != r) pp[r][k] = link_gbps(tmp[k], tmp[r], tb, "between GPUs");
            }, false, false);
        } catch (const CopyStuck&) {
          // (its copy is still queued on that GPU's list: the buffers and the shards it may touch are left, as after
          //  a GPU fault, and no other split model runs in this process; the server loads on one GPU. Audit 2026-11-14)
          free_tmp.keep = true;
          comm_.fault = true;
          leaked_fault() = true;
          throw;
        }
      }
      for (int r = 0; r < n && timed; ++r) {
        timed = d2h[r] > 0 && h2d[r] > 0;
        for (int k = 0; k < n && peer; ++k)
          if (k != r && pp[r][k] <= 0) peer = false, refused = true;
      }
    }
    double host = 1e30, direct = 1e30;
    for (int r = 0; r < n && timed; ++r) {
      std::string line = "inferzero: links: GPU " + std::to_string(r);
      char b[96];
      snprintf(b, sizeof b, " -> host %.1f GB/s, host -> GPU %d %.1f GB/s", d2h[r], r, h2d[r]);
      line += b;
      host = std::min({host, d2h[r], h2d[r]});
      for (int k = 0; k < n && (peer || refused); ++k) {
        if (k == r) continue;
        snprintf(b, sizeof b, pp[r][k] > 0 ? ", -> GPU %d %.1f GB/s" : ", -> GPU %d refused", k, pp[r][k]);
        line += b;
        direct = std::min(direct, pp[r][k]);
      }
      zlog::eprintf("%s\n", line.c_str());
    }
    bool use = want == 1 ? peer : want == 0 ? false : (peer && timed && direct >= 0.8 * host);
    // (by the links, 2026-11-19: direct between 0.5 and 0.8 of host memory takes the prompt's sums direct and leaves
    //  generated tokens' in host memory, ARC_TP_P2P=prompt's split. hibagus's 4 Max 1550 stacks, 31 GB/s direct
    //  against 46 (0.67), 27B, 5 rounds: 512-token prompt 2,204-2,239 (host) -> 2,676-2,697 tok/s, generation 47.0-47.2
    //  -> 46.8-47.3 (=1 had 44.8-45.1); the logits the same either way. Below 0.5 of host memory: host memory, as before)
    bool prompt_auto = false;
    if (want < 0 && !use && peer && timed && direct >= 0.5 * host) use = prompt_auto = true;
    // (ARC_TP_DEVSYNC=1 needs the direct path for generated tokens: with the link check alone, a host path measured
    //  faster sent them through host memory and DEVSYNC did nothing; hibagus's 27B on 2 B70s was on in 2 of 3 runs
    //  (#90). A generated token's sums are small and latency-bound, so set, they go direct where the GPUs can reach
    //  each other, whatever the bandwidth check says; ARC_TP_P2P=0 / =prompt still decide)
    const char* dsw = getenv("ARC_TP_DEVSYNC");
    // (a check that chose host memory for all keeps the prompt chunks there: generated tokens direct only,
    //  p2p_tokens_only; one that chose the prompt-only split goes all direct, the prompt being direct already)
    bool devsync_forced = false, tokens_only = false;
    if (dsw && atoi(dsw) != 0 && want < 0 && peer && !sim && (!use || prompt_auto)) {
      tokens_only = !use;
      use = devsync_forced = true, prompt_auto = false;
    }
    std::string why;
    char b[160];
    if (want == 0) why = "ARC_TP_P2P=0";
    else if (refused) why = "peer access reported, but a direct copy was refused";
    else if (!peer) why = zeDeviceCanAccessPeer ? "the driver reports no peer access between them" : "this Level Zero has no peer query";
    else if (want == 1) why = sim ? "ARC_TP_P2P=1, ARC_TP_SIM" : "ARC_TP_P2P=1";
    else if (sim && !time_sim) why = "ARC_TP_SIM: one GPU; ARC_TP_P2P=1 tests the direct path";
    else if (!timed) why = "the links could not be timed";
    else snprintf(b, sizeof b, "%.1f GB/s directly against %.1f through host memory", direct, host), why = b;
    if (devsync_forced) why = "ARC_TP_DEVSYNC=1 takes the direct path for generated tokens; the link check: " + why;
    if (use && tpo_wanted()) use = false, why = "ARC_TP_OVERLAP keeps them in host memory";
    if (use) {
      // (Two forms share the inbox, and each needs its own room:
      //  - The reduce-scatter writes f16 (stride * 2 bytes a value, its offsets in f16 elements, half_b / 2). A half
      //    holds its N parts at r * stride AND its own block's sums at N * stride — 2N parts, not N + 1 as it was
      //    sized until 2026-11-30. At N >= 2 the sums area of the last parts therefore fell into the second half, and
      //    the next sum wrote over it: a prompt chunk over 4 B60s either failed the copy with 0x70000003 at
      //    engine_tp.h's put_to (--chunk 1024, the default --budget filling the cards) or hung on the pieces. With the
      //    cap below declining the chunk inbox it silently went through host memory instead, which is why smaller
      //    chunks and --budget 0 ran and this did not.
      //  - The one-step path copies the parts whole as f32, n + 1 of them, at its own half size half_b_f32. Sized for
      //    f16 alone, a --chunk 512 prompt's one-step sum also overran the half: 0x70000003 on the copy, which took
      //    the whole direct path down, the tokens' sums included (2026-11-29).
      //  Hence a half size per form and the larger room; ARC_TP_INBOX_MAX_MB declines the chunk inbox where that is
      //  too much, and the tokens' sums keep their own small one.)
      comm_.half_b = (size_t)(2 * n) * comm_.slot_floats * 2;
      comm_.half_b_f32 = (size_t)(n + 1) * comm_.slot_floats * 4;
      comm_.inbox.assign(n, nullptr);
      // (a chunk big enough that the reduce-scatter's inbox would take a large share of the card: the prompt's sums
      //  stay in host memory and the tokens' sums take the small inbox below. A 1024-row chunk's inbox is 210 MB a GPU
      //  over 4 cards, and asking for it beside everything else failed on 4 B60s with 0x70000003.
      //  ARC_TP_INBOX_MAX_MB caps it; 0: never the chunk inbox)
      // (the room is the larger of the two forms: the reduce-scatter's f16 half (2N parts) or the one-step f32 half
      //  (n + 1 whole parts). Both offsets start at 0 of the half, so whichever is larger holds both)
      const size_t inbox_b = 2 * std::max(comm_.half_b, comm_.half_b_f32);
      static const double cap_mb = getenv("ARC_TP_INBOX_MAX_MB") ? atof(getenv("ARC_TP_INBOX_MAX_MB")) : 256.0;
      if (cap_mb <= 0 || inbox_b / 1e6 > cap_mb) {
        comm_.inbox.clear();
        snprintf(b, sizeof b, "the chunk's inboxes would be %.0f MB each (ARC_TP_INBOX_MAX_MB): the prompt's sums stay in host memory",
                 inbox_b / 1e6);
        use = false, why = b;
      }
    }
    if (use) {
      // (the room is the larger of the two forms: the reduce-scatter's f16 half (2N parts) or the one-step f32 half
      //  (n + 1 whole parts). Both offsets start at 0 of the half, so whichever is larger holds both)
      const size_t inbox_b = 2 * std::max(comm_.half_b, comm_.half_b_f32);
      for (int q = 0; q < n; ++q)  // (one GPU at a time, as above)
        run_on({q}, [&](int r) {
          zrt::oom_throws = true;
          // (the first pass's sum buffers first: the memory plan counts them, not the inbox, which takes what is left
          //  or the sums stay in host memory. Before, the inbox was made first and took their room, audit 2026-11-14)
          try {
            shards_[r]->tp_reserve_sums();
            comm_.inbox[r] = (char*)zrt::device_alloc(inbox_b);
            // (written through once now: the driver commits a device allocation lazily, so an inbox that does not fit
            //  would otherwise show up later as 0x70000003 on the first sum's copy, where no fallback runs and the
            //  server dies at its warm-up — --chunk 1024 on 4 B60s, 2026-11-30. Touched here, the failure is an
            //  allocation failure like the try above catches, and the sums go through host memory instead)
            const char z = 0;
            ZE_CHECK(zeCommandListAppendMemoryFill(zrt::imm(), comm_.inbox[r], &z, 1, inbox_b, nullptr, 0, nullptr));
            zrt::sync();
          } catch (const std::exception&) {}  // (out of memory: checked below)
          zrt::oom_throws = false;
        }, false, false);
      if (!std::all_of(comm_.inbox.begin(), comm_.inbox.end(), [](char* p) { return p != nullptr; })) {
        for (char* p : comm_.inbox)
          if (p) zrt::mem_free(zrt::ctx, p);
        comm_.inbox.clear();
        snprintf(b, sizeof b, "no GPU memory for the inboxes (%.0f MB each)", inbox_b / 1e6);
        use = false, why = b;
      }
    }
    // A generated token's one-step sum gets a small inbox of its own, always: rows 1 + max_drafts at most, so 2 x
    // (n + 1) x rows x n_embd x 2 bytes a GPU (410 KB over 4 GPUs at 8 rows). The chunk inbox above is what fails at a
    // large chunk, and with it the whole direct path; the tokens' sums are the ones that run 134 a step (tp_reduce_at)
    // and cost their latency, not their bytes (92.7 ms of a 16-step MTP run through host memory against 3.7 direct).
    if (peer && !sim && want != 0) {
      // (1 + kMaxDrafts, not 1 + max_drafts: a verify pass carries every draft the head was trained for, and a sum
      //  that does not fit here falls back to the chunk inbox, which a large chunk may have declined)
      const int rows_t = 1 + Engine::kMaxDrafts;
      // (f32, not f16: this path copies the parts whole, n = rows x n_embd floats each, n + 1 of them a half. The
      //  reduce-scatter's f16 halves are the chunk inbox's form; at 4 rows the f32 pack is 400 KB, so the room costs
      //  nothing and the smaller f16 layout would only be an error waiting for a bigger draft count)
      comm_.half_b_tok = (size_t)(n + 1) * (size_t)rows_t * (size_t)shards_[0]->hp.n_embd * 4;
      comm_.inbox_tok.assign(n, nullptr);
      for (int q = 0; q < n; ++q)
        run_on({q}, [&](int r) {
          zrt::oom_throws = true;
          try {
            comm_.inbox_tok[r] = (char*)zrt::device_alloc(2 * comm_.half_b_tok);
          } catch (const std::exception&) {}
          zrt::oom_throws = false;
        }, false, false);
      comm_.p2p_tok = std::all_of(comm_.inbox_tok.begin(), comm_.inbox_tok.end(), [](char* p) { return p != nullptr; });
      if (!comm_.p2p_tok) {
        for (char* p : comm_.inbox_tok)
          if (p) zrt::mem_free(zrt::ctx, p);
        comm_.inbox_tok.clear();
      }
    }
    comm_.p2p = use;
    comm_.p2p_prompt_only = use && (prompt_only || prompt_auto);
    comm_.p2p_tokens_only = use && tokens_only;
    if (use && prompt_only) why = "ARC_TP_P2P=prompt: generated tokens' sums through host memory";
    if (use && prompt_auto) {
      snprintf(b, sizeof b, "%.1f GB/s directly against %.1f through host memory: generated tokens' sums through host "
               "memory", direct, host);
      why = b;
    }
    zlog::eprintf("inferzero: the GPUs' sums go %s (%s)\n",
                  use ? (comm_.p2p_prompt_only ? "straight from GPU to GPU for prompt chunks"
                         : comm_.p2p_tokens_only ? "straight from GPU to GPU for generated tokens, prompt chunks through host memory"
                                                 : "straight from GPU to GPU")
                      : "through host memory", why.c_str());
    // ARC_TP_DEVSYNC=1: a generated token's sums meet on the GPUs (TpComm::devsync). Direct sums on distinct GPUs only
    // (one GPU's lists waiting on each other can deadlock, tpo_wait). Off unless asked.
    if (const char* ds = getenv("ARC_TP_DEVSYNC"); ds && atoi(ds) != 0 && use && !comm_.p2p_prompt_only && !sim && n > 1) {
      const char* no = nullptr;
      typedef ze_result_t(__stdcall * PFN_ext)(ze_driver_handle_t, const char*, void**);
      void* zl = plat::dl_loaded("ze_loader.dll", "libze_loader.so.1");
      auto ext = zl ? (PFN_ext)plat::dl_sym(zl, "zeDriverGetExtensionFunctionAddress") : nullptr;
      void *pw = nullptr, *pr = nullptr;
      if (!ext || ext(zrt::driver, "zexCommandListAppendWaitOnMemory", &pw) != 0 || !pw ||
          ext(zrt::driver, "zexCommandListAppendWriteToMemory", &pr) != 0 || !pr)
        no = "this driver has no zexCommandListAppendWaitOnMemory / WriteToMemory";
      if (!no) {
        comm_.zex_wait = (decltype(comm_.zex_wait))pw;
        comm_.zex_write = (decltype(comm_.zex_write))pr;
        comm_.sem.assign(n, nullptr);
        comm_.dseq.assign(n, 0);
        comm_.devsync_resets.assign(n, 0);
        for (int q = 0; q < n; ++q)  // (one GPU at a time, as above)
          run_on({q}, [&](int r) {
            zrt::oom_throws = true;
            try {
              // (host memory: a semaphore's write from GPU k must land in GPU r's memory, and a GPU cannot map another's
              //  device allocation without a P2P handle. All the shards share one context, so a host allocation is
              //  visible to every GPU's copy and to these memory operations alike)
              comm_.sem[r] = (uint32_t*)zrt::host_alloc((size_t)64 * n);
              const uint32_t z = 0;
              ZE_CHECK(zeCommandListAppendMemoryFill(zrt::imm(), comm_.sem[r], &z, 4, (size_t)64 * n, nullptr, 0, nullptr));
              zrt::sync();
            } catch (...) {}
            zrt::oom_throws = false;
          }, false, false);
        if (!std::all_of(comm_.sem.begin(), comm_.sem.end(), [](uint32_t* p) { return p != nullptr; })) {
          for (uint32_t* p : comm_.sem)
            if (p) zrt::mem_free(zrt::ctx, p);
          comm_.sem.clear();
          no = "no GPU memory for the semaphores";
        }
      }
      comm_.devsync = !no;
      // (the zex descriptors have no stype / version: the layout of today's zex_common.h, checked on Linux compute
      //  runtimes 25.18 and 26.40 only; the driver's version is in the log's "kernels compiled" line, to tell a later
      //  driver's change from a bug)
      // (the form named: 32-bit waits, the semaphores zeroed before the numbers reach 2^31, tp_reduce_at; the 64-bit
      //  wait is not used)
      zlog::eprintf("inferzero: ARC_TP_DEVSYNC: %s (checked on Linux compute runtimes 25.18 / 26.40 only: the driver "
                    "above)\n", no ? no : "a generated token's sums meet on the GPUs (memory semaphores: 32-bit waits, "
                                          "zeroed before they reach 2^31)");
    } else if (const char* ds2 = getenv("ARC_TP_DEVSYNC"); ds2 && atoi(ds2) != 0) {
      // (set, but not taken: said, not left silent; a run that does not use it measures nothing of it, #90)
      zlog::eprintf("inferzero: ARC_TP_DEVSYNC: not used (%s)\n",
                    sim ? "ARC_TP_SIM: one GPU" : n < 2 ? "one GPU" : !use ? "the sums go through host memory"
                                                                         : "ARC_TP_P2P=prompt: generated tokens through host memory");
    }
    // (a slow link: the prompt's sums wait on it; docs/multi-gpu.md says what helps)
    const double eff = use ? direct : host;
    if (timed && eff < 4.0)
      zlog::eprintf("inferzero: the slowest link measures %.1f GB/s: long prompts will wait on their sums (a PCIe x4 or "
                    "chipset slot?)\n", eff);
  }
  struct Worker {
    std::thread th;
    std::function<void(int)> job;
    bool has = false;
    std::exception_ptr err;
  };
  int n_;
  TpComm comm_;
  std::vector<std::unique_ptr<Engine>> shards_;
  std::vector<Worker> w_;
  std::mutex mu_;
  std::condition_variable cv_, done_cv_;
  bool quit_ = false;
  std::atomic<bool> broken_{false};  // (a shard failed during a call: the others' barrier count and parts are out of step)
  int pending_ = 0;
  std::vector<float> logits_, batch_logits_, spec_;
  std::vector<char> stuck_;  // (per shard: its thread was given up on, wait_done)
  // A thread given up on may finish its job long after (a free that took 10 s after a failure, a GPU that answers late):
  // what it touches of this TpEngine afterwards, it touches under life_->mu and only while gone is false. shutdown sets
  // gone when it leaves such a thread, so the TpEngine can be freed (by its destructor, or a constructor that threw)
  // without the thread writing into freed memory. Before the audit of 2026-11-14 it took mu_ and read stuck_ there.
  struct Life {
    std::mutex mu;
    bool gone = false;
  };
  std::shared_ptr<Life> life_ = std::make_shared<Life>();
  double free_limit_s_ = 0;  // (shutdown's frees: one limit for all of them, wait_done)

  // The workers' jobs waited for. Failsafe: once a shard failed, the others leave their barriers and GPU waits within
  // 100 ms; a thread still running 10 s later is stuck in the driver (its GPU hangs): it is given up on (left running,
  // detached at shutdown), the call ends with an error for it and the split model is broken until loaded again.
  // watch (the lockstep calls: passes, slots, the server's mirrored calls): when no barrier completes for timeout_s +
  // 30 s, the same, without any shard having failed: a shard stuck inside a driver call throws nothing and sets
  // nothing, and the request waited forever (self audit MG1). Not for loads and frees, which meet at no barrier.
  void wait_done(std::unique_lock<std::mutex>& lk, bool watch = true) {
    std::chrono::steady_clock::time_point since{}, moved = std::chrono::steady_clock::now();
    const auto started = moved;
    // (progress: barriers completed, and the pipelined sums' pieces, ARC_TP_PIPE, which meet at no barrier: a long
    //  prompt of such sums is not a hang)
    // (and a kernel build or an expert read finishing anywhere in the process, zero/io_beat.h: the first pass after an
    //  update compiles on every shard between two sums, PR #100)
    auto progress = [this] {
      int64_t v = comm_.gen.load(std::memory_order_acquire) + (int64_t)io_beat();
      for (int r = 0; r < n_ && comm_.put_n; ++r) v += comm_.put_n[r].load(std::memory_order_relaxed) + comm_.res_n[r].load(std::memory_order_relaxed);
      // (ARC_TP_EVSUM: its sums meet at no barrier; a GPU that stops leaves its host at the pass end, these with it)
      for (int r = 0; r < n_ && comm_.ev_n; ++r) v += comm_.ev_n[r].load(std::memory_order_relaxed);
      return v;
    };
    int64_t last_gen = progress();
    bool warned = false;
    while (!done_cv_.wait_for(lk, std::chrono::seconds(1), [&] { return pending_ == 0; })) {
      const auto now = std::chrono::steady_clock::now();
      if (free_limit_s_ > 0) {  // (shutdown's frees: given up on only after free_limit_s_, failure or not)
        if (now - started < std::chrono::duration<double>(free_limit_s_)) continue;
        comm_.failed = true;
        for (int r = 0; r < n_; ++r)
          if (w_[r].has) {
            stuck_[r] = 1;
            w_[r].has = false;
            w_[r].err = std::make_exception_ptr(std::runtime_error("multi-GPU: GPU " + std::to_string(r) + " did not finish freeing within " +
                                                                    std::to_string((int)free_limit_s_) + " s"));
            zlog::eprintf("inferzero: GPU %d did not finish freeing within %d s: given up on (restart to free its memory)\n", r,
                          (int)free_limit_s_);
          }
        pending_ = 0;
        comm_.fault = true;
        broken_ = true;
        return;
      }
      const int64_t g = progress();
      if (g != last_gen) last_gen = g, moved = now, warned = false;
      // (a line first, 30 s before giving up: a slow path between two sums can be told from a hang in the log, R9)
      if (watch && !warned && now - moved > std::chrono::duration<double>(comm_.timeout_s)) {
        warned = true;
        zlog::eprintf("inferzero: multi-GPU: no sum completed for %d s; given up on in 30 s more\n", (int)comm_.timeout_s);
      }
      const bool still = watch && now - moved > std::chrono::duration<double>(comm_.timeout_s + 30);
      if (!comm_.failed && !still) continue;
      if (!still) {
        if (since == std::chrono::steady_clock::time_point{}) since = now;
        if (now - since < std::chrono::seconds(10)) continue;
      }
      comm_.failed = true;  // (the others leave their barriers and waits)
      comm_.release_events();  // (and their GPUs their waits on the events of a shard that stopped, ARC_TP_EVSUM)
      for (int r = 0; r < n_; ++r)
        if (w_[r].has) {
          stuck_[r] = 1;
          w_[r].has = false;
          w_[r].err = std::make_exception_ptr(std::runtime_error(
              "multi-GPU: GPU " + std::to_string(r) + (still ? " made no progress for " + std::to_string((int)comm_.timeout_s + 30) + " s" : " does not answer") +
              " (it hangs?); restart (or load the model again)"));
          zlog::eprintf("inferzero: GPU %d does not answer: given up on\n", r);
        }
      pending_ = 0;
      comm_.fault = true;
      broken_ = true;
      return;
    }
  }

  void loop(int r, std::shared_ptr<Life> life) {
    zrt::cur = zrt::devs[r];
    zrt::tp_guarded = true;
    for (;;) {
      std::function<void(int)> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return quit_ || w_[r].has; });
        if (quit_ && !w_[r].has) return;
        job = w_[r].job;
      }
      std::exception_ptr err;
      bool threw = false;
      try {
        job(r);
      } catch (const Engine::Cancelled&) {
        err = std::current_exception();  // (served: every shard cancels at the same point, tp_cancelled)
      } catch (...) {
        err = std::current_exception();
        threw = true;
      }
      std::lock_guard<std::mutex> alive(life->mu);  // (given up on and its TpEngine freed since: touch nothing of it)
      if (life->gone) return;
      if (threw) {
        int none = -1;
        comm_.first_failed.compare_exchange_strong(none, r);
        comm_.failed = true;
        comm_.release_events();  // (the others' GPUs waiting on this shard's events go on, ARC_TP_EVSUM)
      }
      std::lock_guard<std::mutex> lk(mu_);
      if (stuck_[r]) return;  // (given up on by wait_done: the call ended without it)
      w_[r].has = false;
      w_[r].err = err;
      if (--pending_ == 0) done_cv_.notify_all();
    }
  }
  void run_on(const std::vector<int>& ranks, std::function<void(int)> job, bool even_broken = false, bool watch = true) {
    if (broken_ && !even_broken) throw std::runtime_error("a GPU's shard failed earlier: restart (or load the model again)");
    {
      std::lock_guard<std::mutex> lk(mu_);
      // (a job still running on a shard would have its count and result overwritten: never published over it, and
      //  never to a shard given up on, MG3)
      for (int r : ranks)
        if (w_[r].has || stuck_[r]) throw std::runtime_error("multi-GPU: GPU " + std::to_string(r) + " still has a job running");
      for (int r : ranks) {
        w_[r].job = job;
        w_[r].has = true;
        w_[r].err = nullptr;
      }
      pending_ = (int)ranks.size();
    }
    cv_.notify_all();
    std::unique_lock<std::mutex> lk(mu_);
    wait_done(lk, watch);
    std::exception_ptr err;
    for (int r : ranks)
      if (w_[r].err && (!err || r == comm_.first_failed)) err = w_[r].err;
    if (err) {
      try {
        std::rethrow_exception(err);
      } catch (const Engine::Cancelled&) {
        throw;  // (every shard at the same point: still in step)
      } catch (...) {
        broken_ = true;  // (shards that threw left their barrier or their sums mid-way)
        throw;
      }
    }
  }
  void run_all(std::function<void(int)> job) {
    std::vector<int> all;
    for (int r = 0; r < n_; ++r) all.push_back(r);
    run_on(all, std::move(job));
  }
};

// (a layer split's half of the mirror: zero/mgpu/engine_pp.h)
inline void pp_mirror_start(Engine& last, const std::function<void(Engine&)>& f);
inline void pp_mirror_finish(Engine& last, bool threw);
// ---- TpMirror (zero/mgpu/tp_mirror.h): a served shard 0's call on the other shards, then their logits joined
inline void TpMirror::start(Engine* e, std::function<void(Engine&)> f, Gather g, int rows) {
  e_ = e;
  if (e->tp_depth_++ > 0) {
    nested_ = true;
    return;
  }
  g_ = g;
  rows_ = rows;
  uncaught_ = std::uncaught_exceptions();
  if (e->pp_front_) {  // (a layer split: the earlier stages first, zero/mgpu/engine_pp.h)
    pp_ = true;
    try {
      pp_mirror_start(*e, f);
    } catch (...) {
      --e->tp_depth_;
      e_ = nullptr;
      throw;
    }
    return;
  }
  TpEngine& t = *e->tp_front_;
  if (t.broken()) {
    --e->tp_depth_;
    e_ = nullptr;
    throw std::runtime_error("a GPU's shard failed earlier: restart (or load the model again)");
  }
  t.comm().cancel_now = false;
  was_guarded_ = zrt::tp_guarded;
  zrt::tp_guarded = true;  // (shard 0's waits on this thread take GPU 0's limit: zrt::sync)
  for (int r = 1; r < t.gpus(); ++r) {  // (the fields the server sets on its engine before a call)
    Engine& s = t.shard(r);
    s.rope_shift = e->rope_shift;
    s.profile = e->profile;
    // (a cancel only where shard 0 has one, so every shard takes the same path; shard 0 answers: tp_cancelled)
    s.cancel = e->cancel ? std::function<bool()>([] { return false; }) : nullptr;
  }
  try {
    t.start_others([f, &t](int r) { f(t.shard(r)); });
  } catch (...) {
    --e->tp_depth_;
    e_ = nullptr;
    zrt::tp_guarded = was_guarded_;
    throw;
  }
}
// After shard 0's own part (returned or threw): the others waited for. All of them having thrown the same way at
// the same point (a cancel, a context overflow) leaves them in step; anything else (one shard failing on its own,
// shards that left a barrier for it) breaks the split model until it is loaded again. With ARC_TP_EVSUM=1 a throw
// other than a cancel releases the events (TpComm::release_events), so a context overflow too loads the model again.
inline void TpMirror::finish() {
  Engine& e = *e_;
  --e.tp_depth_;
  if (nested_) return;
  if (pp_) {
    pp_mirror_finish(e, std::uncaught_exceptions() > uncaught_);
    return;
  }
  zrt::tp_guarded = was_guarded_;
  TpEngine& t = *e.tp_front_;
  TpComm& c = t.comm();
  const bool threw = std::uncaught_exceptions() > uncaught_;
  if (threw && !c.cancel_now) {
    c.failed = true;  // (the others leave any barrier they wait at)
    c.release_events();  // (and their GPUs any wait on GPU 0's events, ARC_TP_EVSUM)
  }
  const std::vector<std::exception_ptr> errs = t.wait_others();
  bool all_threw = true, abort = false;
  std::exception_ptr first;
  for (const std::exception_ptr& x : errs) {
    if (!x) {
      all_threw = false;
      continue;
    }
    if (!first) first = x;
    try {
      std::rethrow_exception(x);
    } catch (const TpAbort&) {
      abort = true;
    } catch (const zrt::GpuWaitError&) {
      abort = true;
    } catch (...) {
    }
  }
  bool same_sums = true;
  for (int r = 1; r < t.gpus(); ++r) same_sums = same_sums && c.reduces[r] == c.reduces[0];
  if (threw || first) {
    const bool in_step = threw && all_threw && !abort && !c.fault && same_sums && c.arrived.load() == 0 && !c.ev_released;
    if (in_step) {  // (every shard stopped on its own at the same point: a cancel, a context overflow)
      c.failed = false;
      c.first_failed = -1;
      return;
    }
    t.set_broken();
    // (ARC_TP_DEVSYNC: a GPU waits on its own for the others' parts, with no timeout of its own; a GPU wait that ran out
    //  is then most likely another GPU's sum that never came, not the GPU the timeout names)
    if (c.devsync && abort)
      zlog::eprintf("multi-GPU: ARC_TP_DEVSYNC was on: a GPU that timed out was most likely waiting for another GPU's part%s\n",
                    c.first_failed >= 0 ? (" (GPU " + std::to_string(c.first_failed.load() + 1) + " failed first)").c_str() : "");
    for (size_t k = 0; k < errs.size(); ++k) {  // (the other GPUs' own errors in the log: shard 0's may only say
      if (!errs[k]) continue;                  //  that another failed)
      try {
        std::rethrow_exception(errs[k]);
      } catch (const std::exception& x) {
        zlog::eprintf("multi-GPU: GPU %zu: %s\n", k + 1, x.what());
      } catch (...) {
      }
    }
    if (threw) return;  // (shard 0's own error goes on)
    std::rethrow_exception(first);
  }
  const size_t V = (size_t)e.hp.n_vocab;
  if (g_ == kLogits) {
    std::vector<float>& l = e.logits_host_;
    size_t at = (size_t)e.n_logits();
    l.resize(V);
    for (int r = 1; r < t.gpus(); ++r) {
      const size_t per = (size_t)t.shard(r).n_logits();
      const std::vector<float>& s = t.shard(r).logits_host();
      std::copy(s.begin(), s.begin() + per, l.begin() + at);
      at += per;
    }
  } else if (g_ == kBatch) {
    std::vector<float>& l = e.batch_logits_host_;
    const size_t n0 = (size_t)e.n_logits(), B = (size_t)rows_;
    if (l.size() < V * B) l.resize(V * B);
    for (size_t b = B; b-- > 0;) memmove(&l[b * V], &l[b * n0], n0 * 4);  // (rows of n0 -> rows of V, last first)
    size_t at = n0;
    for (int r = 1; r < t.gpus(); ++r) {
      const size_t per = (size_t)t.shard(r).n_logits();
      const std::vector<float>& s = t.shard(r).batch_logits_host();
      for (size_t b = 0; b < B; ++b) std::copy(s.begin() + b * per, s.begin() + (b + 1) * per, l.begin() + b * V + at);
      at += per;
    }
  } else if (g_ == kSpec) {  // (verify: `rows_` rows of the shards' spec_logits_host_, each its vocabulary rows)
    std::vector<float>& l = e.spec_logits_host_;
    const size_t n0 = (size_t)e.n_logits(), B = (size_t)rows_;
    if (l.size() < V * B) l.resize(V * B);
    for (size_t b = B; b-- > 0;) memmove(&l[b * V], &l[b * n0], n0 * 4);
    size_t at = n0;
    for (int r = 1; r < t.gpus(); ++r) {
      const size_t per = (size_t)t.shard(r).n_logits();
      const std::vector<float>& s = t.shard(r).spec_logits_host();
      for (size_t b = 0; b < B; ++b) std::copy(s.begin() + b * per, s.begin() + (b + 1) * per, l.begin() + b * V + at);
      at += per;
    }
  }
}

// A split model's state is every shard's (its KV cache rows, its DeltaNet states): written one shard after the other in
// rank order, so a load gives each of them its own part back. Not a TpMirror call: the shards would all write the same
// stream at once (that crashed a 2-GPU server on 2026-11-25).
inline size_t Engine::saved_size_split(int keep_from) {
  // (the shards' parts as save_parts_run_all writes them: each with its length in front. Read-only, so it runs on this
  //  thread for every shard -- no job, no barrier, and the shards stay where they are)
  size_t n = 0;
  for (int r = 0; r < tp_engine_->gpus(); ++r) {
    Engine& s = tp_engine_->shard(r);
    TpEngine* const saved = s.tp_engine_;
    s.tp_engine_ = nullptr;  // (this shard's own part, not the split's again)
    n += 8 + s.saved_size(keep_from);
    s.tp_engine_ = saved;
  }
  return n;
}
template <class Out_>
inline bool Engine::save_state_mirrored(const Out_& out, int keep_from, bool host_snapshot) {
  // (every shard at the same time, each into a buffer of its own: the shards are between two jobs then, not at a
  //  barrier. TpEngine::save_parts_run_all)
  return tp_engine_->save_parts_run_all(out, keep_from, host_snapshot);
}
inline bool Engine::load_state_mirrored(FILE* f) {
  // (the parts as save_parts_run_all wrote them: a length in front of each, then every shard reads its own bytes, all
  // of them at the same time -- load_state calls reset(), which is a TpMirror call, so driving them one after the other
  // ran a job on peers that were not in load_state yet, and a restored conversation came back without its context)
  std::vector<std::vector<uint8_t>> part;
  for (int r = 0; r < tp_engine_->gpus(); ++r) {
    int64_t len = 0;
    if (fread(&len, 8, 1, f) != 1 || len < 0 || len > ((int64_t)1 << 34)) return false;
    part.emplace_back((size_t)len);
    if (len && fread(part.back().data(), 1, (size_t)len, f) != (size_t)len) return false;
  }
  if (getenv("ARC_STATE_CMP"))
    zlog::eprintf("inferzero: load parts: %zu shard(s), sizes", part.size()),
        [&] { for (const auto& v : part) zlog::eprintf(" %zu", v.size()); zlog::eprintf(" bytes\n"); }();
  std::vector<const std::vector<uint8_t>*> ptrs;
  for (const auto& v : part) ptrs.push_back(&v);
  const bool ok = tp_engine_->load_parts_run_all(ptrs);
  if (!ok && getenv("ARC_STATE_CMP")) zlog::eprintf("inferzero: load_parts_run_all failed\n");
  return ok;
}
