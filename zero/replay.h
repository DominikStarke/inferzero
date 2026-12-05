// ARC_REPLAY=1 (opt-in, 2026-11-24, the command-list replay plan's (b); run on the laptop 2026-12-02, with
// ARC_REPLAY_FORCE=1 since its driver reports no kernel-argument bit: every model's one-token steps replayed bit for
// bit against ARC_REPLAY=0; slower there, the iGPU's launches are cheap): a generation step's kernels go to the GPU as
// mutable command lists (Level Zero ZE_experimental_mutable_command_list) recorded once and appended again with only
// what changed updated, instead of every kernel appended again. Included at the end of zero/clrt.h; the engine marks
// a step with zrt::RpScope.
//
// How a step maps onto lists: its kernels in order, cut into segments wherever the immediate list gets anything else
// or the host waits (zrt::flush: a copy, a fill; zrt::sync, wait_guarded: the same cuts as ARC_BATCH's). During a step
// a launch is only noted (the kernel, its group count and size, its arguments' values), nothing is appended. At the
// segment's end the noted launches find their list by their shape: the kernels in order (each with its argument count
// and sizes) and how many segments of that shape came before in this step. The list found gets the differences in one
// zeCommandListUpdateMutableCommandsExp (arguments, group counts, group sizes) and is appended again; a shape not seen
// before is recorded into a new list and appended. The same kernels with the same arguments in the same order: the
// same results, bit for bit (checked by runz --dump-logits against ARC_REPLAY=0).
// (segment shapes, 2026-12-05: until then one recording a step, and a step whose shape changed (another kernel, more
//  or fewer launches or segments) fell back and recorded again; after 8 in a row replay was off for the run. Inkling
//  on a B580 and Qwen4's first 4K run on a Pro B60 turned off that way (#121, #123: "another kernel or count"), and
//  QSA's steps needed keys of their own. Now a shape that recurs keeps its list, whatever the step around it, and a
//  new one costs only its own segments' recording)
//
// The list's last run must be over before it is updated: a list whose run is still going gets a second list of the
// same shape, recorded once, and the two take turns; the host waits only when both are running. Whether a run is over
// comes from one host-scope event a step, signalled on the immediate list after the step's last segment (2026-12-05,
// Phase 2 item 4: until then each list signalled an event of its own, a host-visible flush per segment, about 45 a
// step on Qwen4; ARC_REPLAY_EV=seg brings that back). The host's own waits (sync, wait_guarded) wait for the immediate
// list, never for these events, so no wait the host needs depends on them. A kernel whose arguments are not all known (local memory sizes, ARC_ARG_CACHE=0) ends the segment and goes
// to the immediate list as without ARC_REPLAY. A list recorded before any GPU memory was freed (zrt::mem_gen: Level
// Zero keeps a buffer argument's allocation, so a buffer freed and another made at the same address must be set
// again, the 2026-11-04 crash) is recorded again; an update the driver refuses drops the list and the segment's
// launches go one by one. A step that records something counts toward a limit: 8 in a row, and replay is off for the
// run, with a line (a model whose steps never repeat). At most 2,048 lists a GPU; past it a new shape goes one launch
// at a time. A kernel released (clReleaseKernel: a model unloaded, a kernel rebuilt) drops every list of its GPU
// first. Supported only where the driver has the extension and its devices can update arguments, group counts and
// sizes (ze_mutable_command_list_exp_properties_t); else one line and nothing per step. The counts at exit: steps
// replayed whole, steps with a segment recorded, lists recorded (second lists among them), segments without a list by
// reason, arguments updated. ARC_REPLAY_WHY=1: a line for each list recorded after the first step, and why.
// (the Researcher's review of ede9772: the failed update's event, sync()'s cut, the support check, the fallback limit,
//  unload, the OOM retry, threads, the exception path, the reasons)
#pragma once
#include <cstddef>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace zrt {
// (the EXP form's structures and stype values, as oneapi-src/level-zero's ze_api.h; the EXT form needs Level Zero
//  1.20, the EXP form reaches more drivers)
struct RpFns {
  struct ListDesc { ze_structure_type_t stype; const void* pNext; uint32_t flags; };    // 0x00020016
  struct IdDesc { ze_structure_type_t stype; const void* pNext; uint32_t flags; };      // 0x00020017
  struct CmdsDesc { ze_structure_type_t stype; const void* pNext; uint32_t flags; };    // 0x00020018
  struct ArgDesc {                                                                       // 0x00020019
    ze_structure_type_t stype;
    const void* pNext;
    uint64_t commandId;
    uint32_t argIndex;
    size_t argSize;
    const void* pArgValue;
  };
  struct CountDesc {  // 0x0002001A
    ze_structure_type_t stype;
    const void* pNext;
    uint64_t commandId;
    const ze_group_count_t* pGroupCount;
  };
  struct SizeDesc {  // 0x0002001B
    ze_structure_type_t stype;
    const void* pNext;
    uint64_t commandId;
    uint32_t x, y, z;
  };
  struct DevProps {  // 0x00020015, in zeDeviceGetProperties' pNext chain
    ze_structure_type_t stype;
    void* pNext;
    uint32_t mutableCommandListFlags, mutableCommandFlags;
  };
  struct ExtProps { char name[256]; uint32_t version; };  // (ze_driver_extension_properties_t)
  ze_result_t(__stdcall* next_id)(ze_command_list_handle_t, const IdDesc*, uint64_t*) = nullptr;
  ze_result_t(__stdcall* update)(ze_command_list_handle_t, const CmdsDesc*) = nullptr;
  bool ok = false;
};
// (where ARC_REPLAY is not set: on by default on the B-series (discrete 16-lane XMX, Xe2-HPG), off on Alchemist and
//  the iGPUs, whose probes measured it slower; the engine sets it from its GPU kind, engine_xe2.h xe2_replay_default.
//  The user, 2026-12-03, on a Pro B60's runs: 127 steps replayed, 0 fallen back, on every model; not for the
//  qwen4exp family since 2026-12-05, slower there on three B-series cards)
//  (per GPU, a bit by its index: a process with engines on two kinds replays only on the B-series card's)
inline std::atomic<uint64_t> rp_default_gpus{0};
inline int rp_env_set() {  // (1 ARC_REPLAY=1, 0 ARC_REPLAY=0, -1 not set)
  static const int e = getenv("ARC_REPLAY") ? (atoi(getenv("ARC_REPLAY")) != 0 ? 1 : 0) : -1;
  return e;
}
inline bool rp_env(int gpu) {
  const int e = rp_env_set();
  return e >= 0 ? e == 1 : gpu >= 0 && gpu < 64 && ((rp_default_gpus.load(std::memory_order_relaxed) >> gpu) & 1);
}
inline void rp_default_on(int gpu) {
  if (gpu >= 0 && gpu < 64) rp_default_gpus.fetch_or(uint64_t(1) << gpu);
}
// (the lines' subject: the switch where it was set, the default where it was not)
inline const char* rp_who() {
  return rp_env_set() == 1 ? "ARC_REPLAY=1" : "replay (on by default here; ARC_REPLAY=0 turns it off)";
}
inline const char* rp_unused() {
  return rp_env_set() == 1 ? "ARC_REPLAY=1 set but not used" : "replay (the default here) not used";
}
// the driver's calls and extension, looked up once (one line: on, or off and why)
inline RpFns& rp_fns() {
  static RpFns f = [] {
    RpFns r;
    void* zl = plat::dl_loaded("ze_loader.dll", "libze_loader.so.1");
    const char* why = nullptr;
    if (!zl || !driver) why = "no Level Zero loader";
    bool ext_ok = false;
    if (!why) {
      typedef ze_result_t(__stdcall * PFN_exts)(ze_driver_handle_t, uint32_t*, RpFns::ExtProps*);
      auto exts = (PFN_exts)plat::dl_sym(zl, "zeDriverGetExtensionProperties");
      uint32_t n = 0;
      if (exts && exts(driver, &n, nullptr) == ZE_RESULT_SUCCESS && n) {
        std::vector<RpFns::ExtProps> ep(n);
        if (exts(driver, &n, ep.data()) == ZE_RESULT_SUCCESS)
          for (uint32_t i = 0; i < n; ++i)
            ext_ok = ext_ok || strncmp(ep[i].name, "ZE_experimental_mutable_command_list", 256) == 0;
      }
      if (!ext_ok) why = "the driver does not list ZE_experimental_mutable_command_list";
    }
    if (!why) {
      typedef ze_result_t(__stdcall * PFN_ext)(ze_driver_handle_t, const char*, void**);
      auto ext = (PFN_ext)plat::dl_sym(zl, "zeDriverGetExtensionFunctionAddress");
      auto find = [&](const char* name) -> void* {
        void* p = plat::dl_sym(zl, name);
        if (!p && ext) ext(driver, name, &p);
        return p;
      };
      r.next_id = (decltype(r.next_id))find("zeCommandListGetNextCommandIdExp");
      r.update = (decltype(r.update))find("zeCommandListUpdateMutableCommandsExp");
      if (!r.next_id || !r.update) why = "no zeCommandListGetNextCommandIdExp / zeCommandListUpdateMutableCommandsExp";
      else if (!batch_fns(false).ok) why = "the driver cannot append lists to an immediate list";
    }
    r.ok = !why;
    // (the driver's side only: each GPU's device is checked at its first step, rp_dev_ok, with a line of its own when
    //  it cannot; the exit line counts what was replayed)
    if (r.ok)
      zlog::eprintf("inferzero: %s: the driver has mutable command lists; generation steps recorded once and replayed\n",
                    rp_who());
    else zlog::eprintf("inferzero: %s: %s\n", rp_unused(), why);
    return r;
  }();
  return f;
}
// whether this GPU's device can update a mutable list's arguments, group counts and sizes (bits 0-2)
// (flags: the device's mutableCommandFlags and mutableCommandListFlags as read, for the line that says why not)
inline bool rp_dev_ok(const Dev& d, uint32_t* flags = nullptr, uint32_t* list_flags = nullptr) {
  RpFns::DevProps mp{(ze_structure_type_t)0x00020015, nullptr, 0, 0};
  ze_device_properties_t p{};
  p.stype = ZE_STYPE_DEVICE_PROPERTIES;
  p.pNext = &mp;
  const bool got = zeDeviceGetProperties(d.dev, &p) == ZE_RESULT_SUCCESS;
  if (flags) *flags = got ? mp.mutableCommandFlags : 0xFFFFFFFFu;
  if (list_flags) *list_flags = got ? mp.mutableCommandListFlags : 0xFFFFFFFFu;
  // (ARC_REPLAY_FORCE=1, a test, 2026-12-02: the 125H's driver reports 0x3e, everything but the kernel arguments' bit;
  //  tried anyway, an update the driver refuses falls back as any refused update does, RpUpdate)
  static const bool force = getenv("ARC_REPLAY_FORCE") && atoi(getenv("ARC_REPLAY_FORCE")) != 0;
  if (force && got) return true;
  return got && (mp.mutableCommandFlags & 7u) == 7u;
}
// a segment's going without a list, by reason (the exit line's counts)
enum RpWhy { RpMemGen, RpUpdate, RpCap, RpOther, RpWhyN };
struct RpCmd {
  ZKernel* k = nullptr;
  uint64_t id = 0;
  ze_group_count_t gc{};
  uint32_t ls[3]{};
  std::vector<ZKernel::Arg> args;  // (as appended, then as last updated: the update descriptors point into it)
};
struct RpSeg {
  ze_command_list_handle_t l = nullptr;
  ze_event_handle_t done = nullptr;
  bool used = false;  // (appended at least once and its event not reset since: its run must be over before an update)
  uint32_t gen = 0;   // (zrt::mem_gen when recorded)
  uint64_t last = 0;  // (the step it last ran in: of two lists both still running, the older one is waited for)
  std::vector<RpCmd> cmds;
};
// a launch noted during a step: its arguments' values in Replay::note_args from a0, na of them
struct RpNote {
  ZKernel* k;
  ze_group_count_t gc;
  uint32_t ls[3];
  uint32_t a0, na;
};
struct Replay {
  // (the lists by shape: the noted launches' kernels and argument counts hashed, with how many segments of that shape
  //  came before in the step; one list, or two when the first was still running when its shape came again)
  std::unordered_map<uint64_t, std::vector<RpSeg>> lists;
  std::unordered_map<uint64_t, uint32_t> seen;  // (this step: segments of each shape so far)
  std::vector<RpNote> notes;                    // (the segment under way)
  std::vector<ZKernel::Arg> note_args;
  uint64_t shape = 0;
  // (the step being run (-1 none, -2 claimed) and the thread that began it: another thread's launches, flushes and
  //  waits on this GPU (the server's speech models) go as without ARC_REPLAY, never into the step's lists; atomics, as
  //  they read them)
  std::atomic<int> key{-1};
  std::atomic<std::thread::id> owner{};
  // (a kernel was released while this GPU's lists could not be dropped (another thread's step, or a thread of another
  //  GPU): the owner drops them all at its next rp_begin, launch or rp_end)
  std::atomic<bool> stale{false};
  bool off = false, dev_ok = false, dev_known = false;
  bool in_seg = false;    // (a segment's end under way: an out-of-memory hook that waits comes back through flush)
  bool step_rec = false;  // (this step recorded a list)
  int recs_in_row = 0;    // (steps in a row that recorded a list)
  uint64_t step_no = 0;
  size_t seg_no = 0, n_lists = 0;
  std::vector<RpFns::ArgDesc> argd;
  std::vector<RpFns::CountDesc> cntd;
  std::vector<RpFns::SizeDesc> sized;
  std::vector<ze_event_pool_handle_t> pools;
  std::vector<ze_event_handle_t> ev_free;
  uint32_t ord = 0;
  // (the step's events, ARC_REPLAY_EV unset or =step, Phase 2 item 4 D: the lists go without an event of their own and
  //  one host-scope event a step is signalled after its last segment, sev[step % kRpStepEv]; a list is over when the
  //  step it last ran in is. sev_step: the step each slot was last signalled for, done_step: the last step known over)
  ze_event_pool_handle_t sev_pool = nullptr;
  std::vector<ze_event_handle_t> sev;
  std::vector<uint64_t> sev_step;
  uint64_t done_step = 0;
  bool step_appended = false;  // (a list went to the GPU in this step: its event is signalled at the step's end)
  // (this thread is the step's: no other thread touches the rest of this struct while it is)
  bool mine() const { return key.load(std::memory_order_acquire) >= 0 && owner.load(std::memory_order_acquire) == std::this_thread::get_id(); }
};
inline constexpr size_t kRpMaxLists = 2048;  // (a GPU's lists at most: 4 pools of 512 events)
inline constexpr uint32_t kRpStepEv = 16;    // (steps whose event can be outstanding; a slot reused waits for its step)
// (ARC_REPLAY_EV, 2026-12-05, Phase 2 item 4 D: "step" (the default) one host-scope event a step, after its last
//  segment; "seg" every segment's list with an event of its own, as before, each a host-visible signal (on a Pro B50,
//  #124, about 45 a step on Qwen4, with the weights read at 101.8 against 109.1 GB/s without replay). For measuring the
//  two against each other; the same commands in the same order either way, so the same results)
inline bool rp_ev_step() {
  static const bool step = [] {
    const char* e = getenv("ARC_REPLAY_EV");
    return !(e && strcmp(e, "seg") == 0);
  }();
  return step;
}
// (ARC_REPLAY_PROBE=1, 2026-12-05, Phase 2 item 4 A, for a Pro B50's owner (#124): the host's time in replay's own
//  calls, a step: the update calls, the lists' appends, noting the launches, and the waits for a list's or a step's
//  run; printed at exit. Compare with ARC_REPLAY=0 ARC_LAUNCH_STATS=1's appending a token. Nothing else changes)
inline bool rp_probe_on() { return probe_env(); }
enum RpProbe { RpPUpd, RpPApp, RpPNote, RpPWait, RpPN };
inline std::atomic<uint64_t> rp_probe_ns[RpPN]{}, rp_probe_n[RpPN]{};
struct RpTime {  // (the time of a scope into rp_probe_ns[w], when ARC_REPLAY_PROBE is on)
  RpProbe w;
  bool on;
  std::chrono::steady_clock::time_point t0;
  explicit RpTime(RpProbe x) : w(x), on(rp_probe_on()) {
    if (on) t0 = std::chrono::steady_clock::now();
  }
  ~RpTime() {
    if (!on) return;
    rp_probe_ns[w] += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    ++rp_probe_n[w];
  }
};
inline std::atomic<uint64_t> rp_n_rep{0}, rp_n_rec{0}, rp_n_lists{0}, rp_n_second{0}, rp_n_out{0}, rp_n_upd{0},
    rp_n_upd_calls{0}, rp_n_upd_other{0}, rp_n_why[RpWhyN]{};
// (ARC_REPLAY_WHY=2, a diagnostic, 2026-12-05: which kernels' arguments the updates change, counted by kernel and
//  argument index and printed at exit, the most updated first; for Phase 2 item 4, a replayed step with no update)
inline bool rp_args_on() {
  static const bool on = getenv("ARC_REPLAY_WHY") && atoi(getenv("ARC_REPLAY_WHY")) >= 2;
  return on;
}
// (made on the heap and never destroyed: the exit line's handler, registered before their first use, runs after a
//  function-local static made later would already be gone)
inline std::mutex& rp_args_mu() { static std::mutex* m = new std::mutex; return *m; }
inline std::unordered_map<std::string, uint64_t>& rp_args_count() {
  static auto* m = new std::unordered_map<std::string, uint64_t>;
  return *m;
}
inline void rp_args_print() {
  std::lock_guard<std::mutex> lk(rp_args_mu());
  std::vector<std::pair<std::string, uint64_t>> v(rp_args_count().begin(), rp_args_count().end());
  std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
  const uint64_t steps = rp_n_rep.load() + rp_n_rec.load();
  for (const auto& [k, n] : v)
    zlog::eprintf("inferzero: ARC_REPLAY_WHY: updated %llu times (%.1f a step): %s\n", (unsigned long long)n,
                  steps ? (double)n / (double)steps : 0.0, k.c_str());
}
inline void rp_stats_at_exit() {
  static std::once_flag f;
  std::call_once(f, [] {
    std::atexit([] {
      if (rp_args_on()) rp_args_print();
      if (rp_probe_on()) {
        const uint64_t st = rp_n_rep.load() + rp_n_rec.load();
        auto us = [st](RpProbe w) { return st ? (double)rp_probe_ns[w].load() / 1000.0 / (double)st : 0.0; };
        auto n = [st](RpProbe w) { return st ? (double)rp_probe_n[w].load() / (double)st : 0.0; };
        zlog::eprintf("inferzero: ARC_REPLAY_PROBE: a step (%llu steps, events: %s): %.1f us in %.1f update calls, "
                      "%.1f us appending %.1f lists, %.1f us noting %.1f launches, %.1f us waiting in %.1f waits for a "
                      "list's or a step's run; host total %.1f us a step\n",
                      (unsigned long long)st, rp_ev_step() ? "one a step" : "one a segment", us(RpPUpd), n(RpPUpd),
                      us(RpPApp), n(RpPApp), us(RpPNote), n(RpPNote), us(RpPWait), n(RpPWait),
                      us(RpPUpd) + us(RpPApp) + us(RpPNote) + us(RpPWait));
      }
      // (the updates a step, Phase 2 item 4: arguments, and the update calls into the driver (one a segment with any
      //  change), over every step begun)
      const uint64_t steps = rp_n_rep.load() + rp_n_rec.load();
      const double per = steps ? 1.0 / (double)steps : 0.0;
      zlog::eprintf("inferzero: ARC_REPLAY: %llu steps replayed whole, %llu with a list recorded (%llu lists, %llu of "
                    "them second lists of a shape still running); segments one launch at a time: memory freed %llu, "
                    "an update refused %llu, past %zu lists %llu, other %llu; %llu launches outside the lists (an "
                    "untracked argument); %llu arguments updated (%.1f a step, in %.1f update calls a step; %.1f group "
                    "counts or sizes a step)\n",
                    (unsigned long long)rp_n_rep.load(), (unsigned long long)rp_n_rec.load(),
                    (unsigned long long)rp_n_lists.load(), (unsigned long long)rp_n_second.load(),
                    (unsigned long long)rp_n_why[RpMemGen].load(), (unsigned long long)rp_n_why[RpUpdate].load(),
                    kRpMaxLists, (unsigned long long)rp_n_why[RpCap].load(), (unsigned long long)rp_n_why[RpOther].load(),
                    (unsigned long long)rp_n_out.load(), (unsigned long long)rp_n_upd.load(), rp_n_upd.load() * per,
                    rp_n_upd_calls.load() * per, rp_n_upd_other.load() * per);
    });
  });
}
// whether a kernel's every argument value is known (the cache keeps it): one Level Zero call a kernel for its count
inline bool rp_trackable(ZKernel* k) {
  if (k->rp_untracked) return false;
  if (k->rp_nargs < 0) {
    ze_kernel_properties_t kp{};
    kp.stype = (ze_structure_type_t)0x1e;  // (ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES, as set_last_arg)
    k->rp_nargs = zeKernelGetProperties(k->k, &kp) == ZE_RESULT_SUCCESS ? (int)kp.numKernelArgs : 0;
  }
  if (k->rp_nargs <= 0 || (int)k->args.size() < k->rp_nargs) return false;
  for (int i = 0; i < k->rp_nargs; ++i)
    if (!k->args[(size_t)i].set) return false;
  return true;
}
// d's immediate list gets a recorded list or a kernel, with flush()'s retry after the out-of-memory hook
inline void rp_append_list(Dev& d, ze_command_list_handle_t l, ze_event_handle_t done) {
  const BatchAppend app = batch_append_for(d);
  ze_result_t e = app(d.cl, 1, &l, done, 0, nullptr);
  for (int i = 0; e == (ze_result_t)0x70000003 && i < 8 && &d == &D() && oom_hook && oom_hook(); ++i)
    e = app(d.cl, 1, &l, done, 0, nullptr);
  ZE_CHECK(e);
}
inline void rp_append_kernel(Dev& d, ZKernel* k, const ze_group_count_t* gc) {
  ze_result_t e = zeCommandListAppendLaunchKernel(d.cl, k->k, gc, nullptr, 0, nullptr);
  for (int i = 0; e == (ze_result_t)0x70000003 && i < 8 && &d == &D() && oom_hook && oom_hook(); ++i)
    e = zeCommandListAppendLaunchKernel(d.cl, k->k, gc, nullptr, 0, nullptr);
  ZE_CHECK(e);
}
// (ARC_REPLAY_WHY=1, a diagnostic, 2026-12-04: a line for each list recorded after a step's first, and why: a shape not
//  seen before, a second list of a shape still running, memory freed since its recording. For finding what changes
//  between steps on a model's path; nothing else changes)
inline void rp_why_say(uint64_t step, size_t seg, const std::string& what) {
  static const bool on = getenv("ARC_REPLAY_WHY") && atoi(getenv("ARC_REPLAY_WHY")) != 0;
  if (on) zlog::eprintf("inferzero: ARC_REPLAY_WHY: step %llu, segment %zu: %s\n", (unsigned long long)step, seg, what.c_str());
}
// (the step's events, ARC_REPLAY_EV=step: step s over, known from its slot's event; a slot signalled since for a later
//  step was waited for before its reuse, so done_step covers s then)
inline bool rp_step_over(Replay& r, uint64_t s) {
  if (s <= r.done_step) return true;
  const uint32_t i = (uint32_t)(s % kRpStepEv);
  if (r.sev.empty() || r.sev_step[i] != s) return true;  // (never signalled for s: no list of s went to the GPU)
  if (zeEventHostSynchronize(r.sev[i], 0) != ZE_RESULT_SUCCESS) return false;  // (timeout 0: a query)
  r.done_step = std::max(r.done_step, s);
  return true;
}
// whether g's last run is over (a query, no wait)
inline bool rp_seg_over(Replay& r, RpSeg& g) {
  if (!g.used) return true;
  if (!rp_ev_step()) return !g.done || zeEventHostSynchronize(g.done, 0) == ZE_RESULT_SUCCESS;
  if (g.last == r.step_no && r.key.load(std::memory_order_relaxed) >= 0) return false;  // (this step's: its event is not out yet)
  return rp_step_over(r, g.last);
}
// g's last run waited for: its own event, its step's, or (a list of the step under way, whose event is not out yet)
// everything appended to the immediate list so far
inline void rp_seg_wait(Dev& d, Replay& r, RpSeg& g) {
  if (!g.used) return;
  const RpTime pt(RpPWait);
  if (!rp_ev_step()) {
    if (g.done) wait_plain(d, [&g](uint64_t t) { return zeEventHostSynchronize(g.done, t); }, "a replayed list");
    return;
  }
  if (rp_seg_over(r, g)) return;
  const uint32_t i = (uint32_t)(g.last % kRpStepEv);
  // (its step's event when out: every step but one under way, whose event rp_end signals before it lets go of the key;
  //  the drops in rp_begin and rp_end, and another thread's rp_drop_all, come after it)
  const bool under_way = g.last == r.step_no && r.key.load(std::memory_order_relaxed) >= 0;
  if (!under_way && !r.sev.empty() && r.sev_step[i] == g.last) {
    wait_plain(d, [&r, i](uint64_t t) { return zeEventHostSynchronize(r.sev[i], t); }, "a replayed step");
    r.done_step = std::max(r.done_step, g.last);
    return;
  }
  wait_plain(d, [&d](uint64_t t) { return zeCommandListHostSynchronize(d.cl, t); }, "a replayed list");
}
// a list to the GPU, with its own event (ARC_REPLAY_EV=seg) or none (the step's event follows its last segment)
inline void rp_append_seg(Dev& d, Replay& r, RpSeg& g) {
  const RpTime pt(RpPApp);
  if (!rp_ev_step() && g.used) ZE_CHECK(zeEventHostReset(g.done));
  g.used = true;
  g.last = r.step_no;
  r.step_appended = true;
  rp_append_list(d, g.l, rp_ev_step() ? nullptr : g.done);
  idle_to_work();  // (ARC_REPLAY_PROBE: the first list after a wait)
}
// the step's end (ARC_REPLAY_EV=step): its event signalled after its last segment, on the immediate list (in order);
// a slot still out for an older step is waited for first. False when the event could not be had (the lists' runs are
// then waited for by a sync of the immediate list, rp_seg_over says not over until then)
inline void rp_step_signal(Dev& d, Replay& r) {
  if (!rp_ev_step() || !r.step_appended) return;
  if (r.sev.empty()) {
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, kRpStepEv};
    if (zeEventPoolCreate(ctx_of(d), &pd, 1, &d.dev, &r.sev_pool) != ZE_RESULT_SUCCESS) r.sev_pool = nullptr;
    std::vector<ze_event_handle_t> ev;
    for (uint32_t i = 0; r.sev_pool && i < kRpStepEv; ++i) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, i, 0x4 /* signal: host scope */, 0};
      ze_event_handle_t e = nullptr;
      if (zeEventCreate(r.sev_pool, &ed, &e) != ZE_RESULT_SUCCESS) break;
      ev.push_back(e);
    }
    if (ev.size() != kRpStepEv) {  // (none: every list's run then waited for by a sync, rare and slow, said once)
      for (ze_event_handle_t e : ev) zeEventDestroy(e);
      if (r.sev_pool) zeEventPoolDestroy(r.sev_pool);
      r.sev_pool = nullptr;
      wait_plain(d, [&d](uint64_t t) { return zeCommandListHostSynchronize(d.cl, t); }, "a replayed step");
      r.done_step = r.step_no;
      return;
    }
    r.sev = std::move(ev);
    r.sev_step.assign(kRpStepEv, 0);
  }
  const uint32_t i = (uint32_t)(r.step_no % kRpStepEv);
  if (r.sev_step[i] && r.sev_step[i] > r.done_step) {  // (the slot's older step: over before its event is reset)
    const RpTime pt(RpPWait);
    wait_plain(d, [&r, i](uint64_t t) { return zeEventHostSynchronize(r.sev[i], t); }, "a replayed step");
    r.done_step = std::max(r.done_step, r.sev_step[i]);
  }
  ZE_CHECK(zeEventHostReset(r.sev[i]));
  // (on the in-order list: the signal after the step; out of device memory retried as rp_append_list does)
  ze_result_t e = zeCommandListAppendBarrier(d.cl, r.sev[i], 0, nullptr);
  for (int k = 0; e == (ze_result_t)0x70000003 && k < 8 && &d == &D() && oom_hook && oom_hook(); ++k)
    e = zeCommandListAppendBarrier(d.cl, r.sev[i], 0, nullptr);
  ZE_CHECK(e);
  r.sev_step[i] = r.step_no;
}
// a list destroyed, its event back to the pool (its last run waited for first)
inline void rp_drop_seg(Dev& d, Replay& r, RpSeg& g) {
  rp_seg_wait(d, r, g);
  if (g.l) zeCommandListDestroy(g.l);
  g.l = nullptr;
  if (g.done) {
    zeEventHostReset(g.done);
    r.ev_free.push_back(g.done);
  }
  g.done = nullptr;
  g.used = false;
  if (r.n_lists) --r.n_lists;
}
inline void rp_drop_lists(Dev& d, Replay& r) {
  for (auto& [key, v] : r.lists)
    for (RpSeg& g : v) rp_drop_seg(d, r, g);
  r.lists.clear();
  r.n_lists = 0;
}
// the noted launches' kernels given each launch's arguments and group size in turn (fn after each: append it
// somewhere), then every kernel touched set back to what the cache says it has (ARC_ARG_CACHE skips a value it
// thinks the kernel already has). False when fn fails (the kernels set back all the same)
template <class Fn>
inline bool rp_each_note(Replay& r, Fn fn) {
  std::vector<ZKernel*> touched;
  touched.reserve(r.notes.size());
  bool ok = true;
  for (size_t j = 0; j < r.notes.size() && ok; ++j) {
    const RpNote& n = r.notes[j];
    for (uint32_t i = 0; i < n.na; ++i) {
      const ZKernel::Arg& a = r.note_args[n.a0 + i];
      ZE_CHECK(zeKernelSetArgumentValue(n.k->k, i, a.sz, a.v));
    }
    ZE_CHECK(zeKernelSetGroupSize(n.k->k, n.ls[0], n.ls[1], n.ls[2]));
    touched.push_back(n.k);
    ok = fn(j, n);
  }
  std::sort(touched.begin(), touched.end());
  touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
  for (ZKernel* k : touched) {
    for (size_t i = 0; i < k->args.size(); ++i)
      if (k->args[i].set) ZE_CHECK(zeKernelSetArgumentValue(k->k, (uint32_t)i, k->args[i].sz, k->args[i].v));
    ZE_CHECK(zeKernelSetGroupSize(k->k, k->gx, k->gy, k->gz));
  }
  return ok;
}
// the noted launches to the immediate list one by one, as without ARC_REPLAY
inline void rp_emit(Dev& d, Replay& r) {
  rp_each_note(r, [&](size_t, const RpNote& n) { rp_append_kernel(d, n.k, &n.gc); return true; });
}
inline void rp_clear_notes(Replay& r) {
  r.notes.clear();
  r.note_args.clear();
  r.shape = 0;
}
// a new list for a shape: a mutable in-order list and an event; false when there is none to have
inline bool rp_new_seg(Dev& d, Replay& r, RpSeg& g) {
  if (r.ev_free.empty() && r.pools.size() * 512 < kRpMaxLists) {
    const uint32_t kEv = 512;
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, kEv};
    ze_event_pool_handle_t pool = nullptr;
    if (zeEventPoolCreate(ctx_of(d), &pd, 1, &d.dev, &pool) != ZE_RESULT_SUCCESS) return false;
    r.pools.push_back(pool);
    for (uint32_t i = 0; i < kEv; ++i) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, i, 0x4 /* signal: host scope */, 0};
      ze_event_handle_t e = nullptr;
      if (zeEventCreate(pool, &ed, &e) == ZE_RESULT_SUCCESS) r.ev_free.push_back(e);
    }
    if (r.pools.size() == 1) {
      uint32_t ng = 0;
      zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, nullptr);
      std::vector<ze_command_queue_group_properties_t> gp(ng);
      for (auto& q : gp) q.stype = ZE_STYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
      zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, gp.data());
      for (uint32_t i = 0; i < ng; ++i)
        if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { r.ord = i; break; }  // (the immediate list's group)
    }
  }
  if (r.ev_free.empty()) return false;
  const RpFns::ListDesc md{(ze_structure_type_t)0x00020016, nullptr, 0};
  BatchFns::ListDesc ld{0xfu /* ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC */, &md, r.ord, 8 /* in order */};
  if (batch_fns(false).create(ctx_of(d), d.dev, &ld, &g.l) != ZE_RESULT_SUCCESS) return false;
  g.done = r.ev_free.back();
  r.ev_free.pop_back();
  ++r.n_lists;
  return true;
}
// the noted launches recorded into g (new) and appended; false when the recording failed (g then holds nothing)
inline bool rp_record(Dev& d, Replay& r, RpSeg& g, uint32_t gen) {
  if (!rp_new_seg(d, r, g)) return false;
  g.cmds.clear();
  g.cmds.reserve(r.notes.size());
  const RpFns::IdDesc idd{(ze_structure_type_t)0x00020017, nullptr, 1u | 2u | 4u /* arguments, group count, size */};
  const bool ok = rp_each_note(r, [&](size_t, const RpNote& n) {
    RpCmd c;
    c.k = n.k;
    c.gc = n.gc;
    for (int i = 0; i < 3; ++i) c.ls[i] = n.ls[i];
    c.args.assign(r.note_args.begin() + n.a0, r.note_args.begin() + n.a0 + n.na);
    if (rp_fns().next_id(g.l, &idd, &c.id) != ZE_RESULT_SUCCESS ||
        zeCommandListAppendLaunchKernel(g.l, n.k->k, &n.gc, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS)
      return false;
    g.cmds.push_back(std::move(c));
    return true;
  });
  if (!ok || batch_fns(false).close(g.l) != ZE_RESULT_SUCCESS) {
    g.used = false;
    rp_drop_seg(d, r, g);
    g.cmds.clear();
    return false;
  }
  g.gen = gen;
  g.used = false;  // (new: no earlier run, its event not to be reset)
  rp_append_seg(d, r, g);
  return true;
}
// (ARC_REPLAY_WHY=2: the update just made, counted by kernel and argument)
inline void rp_args_note(const Replay& r, const RpSeg& g) {
  auto name = [&g](uint64_t id) -> const char* {
    for (const RpCmd& c : g.cmds)
      if (c.id == id) return c.k->name.c_str();
    return "?";
  };
  std::lock_guard<std::mutex> lk(rp_args_mu());
  auto& m = rp_args_count();
  for (const auto& a : r.argd) ++m[std::string(name(a.commandId)) + " arg " + std::to_string(a.argIndex)];
  for (const auto& a : r.cntd) ++m[std::string(name(a.commandId)) + " group count"];
  for (const auto& a : r.sized) ++m[std::string(name(a.commandId)) + " group size"];
}
// g (the noted launches' shape, its last run over) updated with what differs and appended; false when the driver
// refused the update
inline bool rp_update(Dev& d, Replay& r, RpSeg& g) {
  r.argd.clear();
  r.cntd.clear();
  r.sized.clear();
  for (size_t j = 0; j < r.notes.size(); ++j) {
    const RpNote& n = r.notes[j];
    RpCmd& c = g.cmds[j];
    for (uint32_t i = 0; i < n.na; ++i) {
      const ZKernel::Arg& now = r.note_args[n.a0 + i];
      if (memcmp(c.args[i].v, now.v, now.sz) != 0) {
        c.args[i] = now;
        r.argd.push_back(RpFns::ArgDesc{(ze_structure_type_t)0x00020019, nullptr, c.id, i, now.sz, c.args[i].v});
      }
    }
    if (c.gc.groupCountX != n.gc.groupCountX || c.gc.groupCountY != n.gc.groupCountY || c.gc.groupCountZ != n.gc.groupCountZ) {
      c.gc = n.gc;
      r.cntd.push_back(RpFns::CountDesc{(ze_structure_type_t)0x0002001A, nullptr, c.id, &c.gc});
    }
    if (c.ls[0] != n.ls[0] || c.ls[1] != n.ls[1] || c.ls[2] != n.ls[2]) {
      for (int i = 0; i < 3; ++i) c.ls[i] = n.ls[i];
      r.sized.push_back(RpFns::SizeDesc{(ze_structure_type_t)0x0002001B, nullptr, c.id, n.ls[0], n.ls[1], n.ls[2]});
    }
  }
  const size_t n = r.argd.size() + r.cntd.size() + r.sized.size();
  if (n) {  // (one chain of every kind of change, built now: the vectors no longer move)
    std::vector<const void*> chain;
    chain.reserve(n);
    for (auto& a : r.argd) chain.push_back(&a);
    for (auto& a : r.cntd) chain.push_back(&a);
    for (auto& a : r.sized) chain.push_back(&a);
    for (size_t i = 0; i + 1 < n; ++i) *(const void**)((char*)chain[i] + offsetof(RpFns::ArgDesc, pNext)) = chain[i + 1];
    const RpFns::CmdsDesc cd{(ze_structure_type_t)0x00020018, chain[0], 0};
    // (a refused update leaves the event signalled, so the drop's wait returns: the Researcher's review of ede9772, 1)
    {
      const RpTime pt(RpPUpd);
      if (rp_fns().update(g.l, &cd) != ZE_RESULT_SUCCESS || batch_fns(false).close(g.l) != ZE_RESULT_SUCCESS) return false;
    }
    rp_n_upd += r.argd.size();
    rp_n_upd_calls += 1;
    rp_n_upd_other += r.cntd.size() + r.sized.size();
    if (rp_args_on()) rp_args_note(r, g);
  }
  rp_append_seg(d, r, g);
  return true;
}
// whether g was recorded from launches of the noted shape (the same kernels in order, each argument of the same size)
inline bool rp_same(const RpSeg& g, const Replay& r) {
  if (g.cmds.size() != r.notes.size()) return false;
  for (size_t j = 0; j < g.cmds.size(); ++j) {
    const RpCmd& c = g.cmds[j];
    const RpNote& n = r.notes[j];
    if (c.k != n.k || c.args.size() != n.na) return false;
    for (uint32_t i = 0; i < n.na; ++i)
      if (c.args[i].sz != r.note_args[n.a0 + i].sz) return false;
  }
  return true;
}
// a segment's end (zrt::flush, sync, wait_guarded: anything else is about to go to the immediate list, the host is
// about to wait, or the step ends; and before a launch that goes outside the lists): the noted launches go to the GPU
// as a list of their shape, updated or recorded
inline void rp_seg_end(Dev& d, Replay& r) {
  if (r.notes.empty() || r.in_seg) return;
  struct InSeg { bool& b; InSeg(bool& x) : b(x) { b = true; } ~InSeg() { b = false; } } in_seg{r.in_seg};
  uint32_t& nth = r.seen[r.shape];
  const uint64_t key = (r.shape ^ ((uint64_t)nth + 1) * 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
  ++nth;
  const size_t seg = r.seg_no++;
  std::vector<RpSeg>& v = r.lists[key];
  const uint32_t gen = mem_gen.load(std::memory_order_relaxed);
  std::string why;
  for (size_t i = 0; i < v.size();) {  // (lists recorded before a free, or of another shape under the same hash: gone)
    const bool freed = v[i].gen != gen;
    if (freed || !rp_same(v[i], r)) {
      if (freed) why = "memory freed since its recording";
      rp_drop_seg(d, r, v[i]);
      v.erase(v.begin() + (ptrdiff_t)i);
    } else ++i;
  }
  RpSeg* g = nullptr;
  for (RpSeg& x : v)
    if (rp_seg_over(r, x)) { g = &x; break; }  // (a query: its own event, or its step's)
  if (!g && v.size() >= 2) {  // (both still running: the older one waited for, ARC_LAUNCH_STATS' cause of its own)
    g = v[0].last <= v[1].last ? &v[0] : &v[1];
    const Why w("replay: the segment's last run");
    const WaitNote wn;
    rp_seg_wait(d, r, *g);
  }
  if (g) {
    if (!rp_update(d, r, *g)) {  // (the list dropped, the launches one by one; a list recorded the next time)
      ++rp_n_why[RpUpdate];
      g->used = false;  // (its event left signalled by the refused update: nothing to wait for)
      rp_drop_seg(d, r, *g);
      v.erase(v.begin() + (g - v.data()));
      rp_emit(d, r);
    }
    rp_clear_notes(r);
    return;
  }
  // (a list recorded: a shape not seen before, or a second list of one still running)
  if (r.n_lists >= kRpMaxLists) {
    ++rp_n_why[RpCap];
    rp_emit(d, r);
    rp_clear_notes(r);
    return;
  }
  if (why.empty()) why = v.empty() ? "a shape not seen before" : "a second list (the first still running)";
  if (r.step_no > 1 || !v.empty())
    rp_why_say(r.step_no, seg, why + ": " + std::to_string(r.notes.size()) + " launches, " + r.notes.front().k->name +
                                   " .. " + r.notes.back().k->name);
  if (v.capacity() < 2) v.reserve(2);
  const bool second = !v.empty();
  v.emplace_back();
  if (!rp_record(d, r, v.back(), gen)) {
    v.pop_back();
    ++rp_n_why[RpOther];
    rp_emit(d, r);
  } else {
    ++rp_n_lists;
    if (second) ++rp_n_second;
    r.step_rec = true;
  }
  rp_clear_notes(r);
}
inline void rp_flush(Dev& d) {
  Replay* rp = d.rp.load(std::memory_order_acquire);
  if (!rp || !rp->mine()) return;
  rp_seg_end(d, *rp);
}
// every list of d dropped (a kernel about to be released: clReleaseKernel); not during a step of another thread
inline void rp_drop_all(Dev& d) {
  Replay* r = d.rp.load();
  if (!r) return;
  if (r->mine()) {  // (a step of this thread under way: what it noted goes to the GPU first, one by one)
    if (!r->in_seg) {
      rp_emit(d, *r);
      rp_clear_notes(*r);
    }
    rp_drop_lists(d, *r);
    return;
  }
  // (d not this thread's GPU, or a step claimed or under way on another thread: marked, the owner drops them; else
  //  claimed here (-1 -> -2) for the drop, so no step begins meanwhile)
  int free_key = -1;
  if (&d != &D() || !r->key.compare_exchange_strong(free_key, -2, std::memory_order_acq_rel)) {
    r->stale.store(true, std::memory_order_release);
    return;
  }
  rp_drop_lists(d, *r);
  r->key.store(-1, std::memory_order_release);
}
// a launch during a step: noted (true), or not (false: launched as without ARC_REPLAY, after the segment so far)
inline bool rp_launch(Dev& d, ZKernel* k, const ze_group_count_t& gc, const uint32_t* ls) {
  Replay* rp = d.rp.load(std::memory_order_acquire);
  if (!rp || !rp->mine()) return false;
  Replay& r = *rp;
  if (r.in_seg) return false;  // (a launch from an out-of-memory hook during a segment's end: as without it)
  if (r.stale.exchange(false, std::memory_order_acq_rel)) {  // (a kernel released meanwhile: every list goes)
    rp_seg_end(d, r);
    rp_drop_lists(d, r);
  }
  if (!rp_trackable(k)) {
    rp_seg_end(d, r);
    ++rp_n_out;
    return false;
  }
  const RpTime pt(RpPNote);
  RpNote n{k, gc, {ls[0], ls[1], ls[2]}, (uint32_t)r.note_args.size(), (uint32_t)k->rp_nargs};
  r.note_args.insert(r.note_args.end(), k->args.begin(), k->args.begin() + k->rp_nargs);
  r.notes.push_back(n);
  r.shape = (r.shape ^ (uint64_t)(uintptr_t)k) * 0x100000001B3ull;
  r.shape = (r.shape ^ (uint64_t)n.na) * 0x100000001B3ull;
  return true;
}
// the step starts on this thread's GPU; false (no step) without ARC_REPLAY, its support, or while another thread holds
// a step on this GPU
inline bool rp_begin() {
  Dev& d = D();
  if (!rp_env(d.index) || !rp_fns().ok) return false;
  if (!batch_append_for(d)) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
      zlog::eprintf("inferzero: %s on GPU %d: its driver cannot append lists to an immediate list\n", rp_unused(),
                    d.index);
    return false;
  }
  Replay* rp = d.rp.load(std::memory_order_acquire);
  if (!rp) {  // (two threads at once: one Replay wins, the other's goes)
    Replay* mine_new = new Replay;
    if (d.rp.compare_exchange_strong(rp, mine_new, std::memory_order_acq_rel)) rp = mine_new;
    else delete mine_new;
  }
  Replay& r = *rp;
  // (the step claimed first: key -1 -> -2 (claimed, not yet begun), so of two threads only one goes on and nothing
  //  else of the struct is touched by the other; -2 is no step for mine(), and is one for rp_drop_all. The
  //  Researcher's review of 9184768, 2)
  int free_key = -1;
  if (!r.key.compare_exchange_strong(free_key, -2, std::memory_order_acq_rel)) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
      zlog::eprintf("inferzero: ARC_REPLAY: a step while another is under way on GPU %d (two engines on one GPU): run "
                    "without a replay\n", d.index);
    return false;
  }
  struct Unclaim {  // (every way out below without a step gives the claim back)
    std::atomic<int>& k;
    bool keep = false;
    ~Unclaim() { if (!keep) k.store(-1, std::memory_order_release); }
  } unclaim{r.key};
  if (r.off) return false;
  if (!r.dev_known) {
    r.dev_known = true;
    uint32_t fl = 0, lfl = 0;
    r.dev_ok = rp_dev_ok(d, &fl, &lfl);
    if (!r.dev_ok)
      zlog::eprintf("inferzero: %s on GPU %d: its device cannot update a mutable list's arguments, group counts and "
                    "sizes (mutable command flags 0x%x, list flags 0x%x; 0xffffffff: not read)\n", rp_unused(), d.index,
                    fl, lfl);
  }
  if (!r.dev_ok) return false;
  rp_stats_at_exit();
  flush(d);  // (ARC_BATCH's list first: the step's own lists come after it)
  // (a kernel released by another thread while it could not drop this GPU's lists: every one goes now, the
  //  Researcher's review of 9184768, 3)
  if (r.stale.exchange(false, std::memory_order_acq_rel)) rp_drop_lists(d, r);
  ++r.step_no;
  rp_steps.store(r.step_no, std::memory_order_relaxed);  // (mem_free's ARC_REPLAY_WHY line, zero/clrt.h)
  r.seen.clear();
  rp_clear_notes(r);
  r.seg_no = 0;
  r.step_rec = false;
  r.step_appended = false;
  r.owner.store(std::this_thread::get_id(), std::memory_order_release);
  unclaim.keep = true;
  r.key.store(1, std::memory_order_release);
  return true;
}
// the step ends: its last segment to the GPU; a step that recorded a list counts toward the limit (8 in a row: off)
inline void rp_end() {
  Dev& d = D();
  Replay* rp = d.rp.load(std::memory_order_acquire);
  if (!rp || !rp->mine()) return;
  Replay& r = *rp;
  flush(d);
  // (-2 before anything that could throw, the step's event included: no step, so no launch is noted (mine() wants
  //  >= 0), but still claimed, so no other thread begins one while this signals and drops lists; -1 on every way out)
  r.key.store(-2, std::memory_order_release);
  struct Release { std::atomic<int>& k; ~Release() { k.store(-1, std::memory_order_release); } } release{r.key};
  rp_step_signal(d, r);  // (ARC_REPLAY_EV=step: the step's event after its last segment, before any drop below)
  if (r.step_rec) {
    ++rp_n_rec;
    ++r.recs_in_row;
  } else {
    ++rp_n_rep;
    r.recs_in_row = 0;
  }
  if (r.stale.exchange(false, std::memory_order_acq_rel)) rp_drop_lists(d, r);  // (a kernel released meanwhile)
  if (r.recs_in_row >= 8) {
    r.off = true;
    rp_drop_lists(d, r);
    zlog::eprintf("inferzero: ARC_REPLAY: off for this run on GPU %d: 8 steps in a row recorded a list (shapes that do "
                  "not repeat; ARC_REPLAY_WHY=1 names them)\n", d.index);
  }
}
// a step's scope (zero/engine.h forward): begun when on, ended on every way out (an exception too: what it noted goes
// to the GPU one by one)
struct RpScope {
  bool on;
  explicit RpScope(bool want) : on(want && rp_begin()) {}
  ~RpScope() {
    if (!on) return;
    try {
      Replay* rp = D().rp.load();
      if (std::uncaught_exceptions() && rp && rp->mine() && !rp->in_seg) {
        rp_emit(D(), *rp);
        rp_clear_notes(*rp);
      }
      rp_end();
    } catch (...) {
    }
  }
};
}  // namespace zrt
