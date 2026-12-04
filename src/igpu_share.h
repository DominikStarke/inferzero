// An integrated GPU's share of system RAM, as the memory plans count it (--ctx auto, the --ctx check, the expert
// cache, resident weights): the arithmetic only, so tests/test_igpu_share.cpp checks it on any machine. The engine
// (Engine::igpu_share, zero/engine_slots.h) and the server's catalog (device_global_mem, tools/server_catalog.h) both
// call share() with the same figures, so the catalog plans what the engine will count.
#pragma once
#include <algorithm>
#include <cstdint>

namespace igpu {

constexpr uint64_t kGiB = 1ull << 30;

// The RAM kept for the system out of the total: max(4 GiB, 1/8 of it), the floor the host-weight plans keep too
// (engine_sessions.h). 2026-12-04, #127 (f68c42fe).
inline uint64_t total_cap(uint64_t ram_total) {
  const uint64_t keep = std::max<uint64_t>(4 * kGiB, ram_total / 8);
  return ram_total > keep ? ram_total - keep : 0;  // (0: no cap, RAM unknown or tiny)
}

// The floor kept out of the RAM available at load: max(2 GiB, 1/16 of the total).
inline uint64_t avail_floor(uint64_t ram_total) { return std::max<uint64_t>(2 * kGiB, ram_total / 16); }

// The share the RAM available at load allows: available less the floor, rounded down to 0.5 GiB (MemAvailable moves
// by megabytes from one start to the next; rounded, the --ctx auto cache, whose key holds the share, is reused while
// it stays in the same half GiB). At least 0.5 GiB: a system with less than the floor free gets plans that say so,
// not "no cap". 0 when the available RAM is unknown (0): no cap.
inline uint64_t avail_cap(uint64_t ram_total, uint64_t ram_avail) {
  if (ram_avail == 0) return 0;
  const uint64_t fl = avail_floor(ram_total), half = kGiB / 2;
  const uint64_t v = ram_avail > fl ? (ram_avail - fl) / half * half : 0;
  return std::max(v, half);
}

// What an integrated GPU's share v counts as: at most the total-based cap, and with use_avail (Linux, where the
// driver offers nearly all the RAM and other programs' use is not counted) at most the available-based cap too.
// Windows' share is about half the RAM and pageable, so it stays out of what else is open (use_avail false).
inline uint64_t share(uint64_t v, uint64_t ram_total, uint64_t ram_avail, bool use_avail) {
  const uint64_t t = total_cap(ram_total);
  if (t > 0) v = std::min(v, t);
  const uint64_t a = use_avail ? avail_cap(ram_total, ram_avail) : 0;
  if (a > 0) v = std::min(v, a);
  return v;
}

}  // namespace igpu
