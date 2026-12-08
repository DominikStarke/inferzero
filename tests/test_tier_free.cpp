// The RAM tier's free space in complement mode (zero/tier_free.h, issue #133), host only: ranges merged within a
// piece and never across one, the best fit, choices that follow the calls and not the pieces' addresses, and a
// two-size workload where the free lists per size (before) left records idle while a demotion of the other size
// found no room.
// Build: .\build.ps1 tests\test_tier_free.cpp   Run: .\bin\test_tier_free.exe   (prints ALL OK)
#include "../zero/tier_free.h"
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

static int fails = 0, cases = 0;
#define CHECK(c) do { ++cases; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static const uint64_t KB4 = 4096;

int main() {
  std::vector<char> buf(64 << 20);
  char* b = buf.data();
  // 1. merging: three records freed out of order become one range
  {
    TierFree f;
    f.add_piece(b, 32 << 20);
    f.put(b + 2 * KB4, KB4);
    f.put(b, KB4);
    CHECK(f.ranges() == 2);
    f.put(b + KB4, KB4);
    CHECK(f.ranges() == 1 && f.bytes() == 3 * KB4 && f.largest() == 3 * KB4);
    CHECK(f.take(3 * KB4) == b && f.bytes() == 0 && f.ranges() == 0);
  }
  // 2. never across pieces: two pieces next to each other in memory, the end of one and the start of the other free
  {
    TierFree f;
    f.add_piece(b, 16 << 20);
    f.add_piece(b + (16 << 20), 16 << 20);
    f.put(b + (16 << 20) - KB4, KB4);
    f.put(b + (16 << 20), KB4);
    CHECK(f.ranges() == 2 && f.largest() == KB4);
    CHECK(f.take(2 * KB4) == nullptr);
  }
  // 3. the best fit: the smallest range that holds the record, the rest of it left free
  {
    TierFree f;
    f.add_piece(b, 32 << 20);
    f.put(b, 5 * KB4);
    f.put(b + 10 * KB4, 3 * KB4);
    f.put(b + 20 * KB4, 8 * KB4);
    CHECK(f.fits(3 * KB4) == 1 + 1 + 2 && f.fits(6 * KB4) == 1 && f.fits(9 * KB4) == 0);
    CHECK(f.take(3 * KB4) == b + 10 * KB4);
    CHECK(f.take(4 * KB4) == b);
    CHECK(f.ranges() == 2 && f.bytes() == 9 * KB4);
    CHECK(f.take(KB4) == b + 4 * KB4);
    CHECK(f.take(9 * KB4) == nullptr && f.take(8 * KB4) == b + 20 * KB4);
  }
  // 4. among equal ranges, the first by (piece, offset), the pieces in the order they were added: the same choices
  //    whatever the pieces' addresses (two runs whose pinned pieces came back in the other order)
  {
    auto run = [&](char* p0, char* p1) {
      TierFree f;
      f.add_piece(p0, 8 << 20);
      f.add_piece(p1, 8 << 20);
      f.put(p1 + KB4, 2 * KB4);
      f.put(p0 + 4 * KB4, 2 * KB4);
      f.put(p1 + 8 * KB4, 2 * KB4);
      std::vector<std::pair<int, uint64_t>> got;  // (piece, offset)
      for (int i = 0; i < 3; ++i) {
        char* p = f.take(2 * KB4);
        got.push_back(p >= p0 && p < p0 + (8 << 20) ? std::make_pair(0, (uint64_t)(p - p0)) : std::make_pair(1, (uint64_t)(p - p1)));
      }
      return got;
    };
    CHECK(run(b, b + (16 << 20)) == run(b + (16 << 20), b));
    CHECK(run(b, b + (16 << 20))[0] == std::make_pair(0, 4 * KB4));
  }
  // 5. two record sizes, the cache's mix of them shifting (a K-quant file: layers whose down projection is a larger
  //    type). The complement: N experts; each event the cache takes one back from the tier and drops another, demoted
  //    into the tier (the size of the layers the prompt is on: A's share moves from 90 % to 10 % and back). The tier
  //    holds N records of the average size and 9 % more (StealthDrifter's 7.5 GiB over 6.85). Before: a free record
  //    went back to a list of its size only. After: TierFree. A demotion without room loses that expert (the engine
  //    evicts one for it; here the complement is one short until a later demotion finds room)
  {
    const uint64_t A = 360 * KB4, B = 400 * KB4;
    const int N = 1800;
    const uint64_t cap = (uint64_t)(N * (A + B) / 2 * 1.09) / KB4 * KB4;
    std::mt19937 rng(133);
    std::vector<char> tier(cap);
    char* t = tier.data();
    struct Tier {
      bool merged = false;
      char* base = nullptr;
      uint64_t cap = 0, used = 0;
      std::map<uint64_t, std::vector<char*>> lists;
      TierFree f;
      int lost = 0;
      std::vector<std::pair<char*, uint64_t>> held;
      void demote(uint64_t n) {
        char* p = nullptr;
        if (merged) p = f.take(n);
        else if (!lists[n].empty()) p = lists[n].back(), lists[n].pop_back();
        if (!p && used + n <= cap) p = base + used, used += n;
        if (p) held.push_back({p, n}); else ++lost;
      }
      void take_back(uint32_t pick) {
        const size_t i = pick % held.size();
        if (merged) f.put(held[i].first, held[i].second); else lists[held[i].second].push_back(held[i].first);
        held[i] = held.back(), held.pop_back();
      }
    };
    Tier before, after;
    before.base = after.base = t, before.cap = after.cap = cap, after.merged = true;
    after.f.add_piece(t, cap);
    const int steps = 400000;
    for (int step = 0; step < steps; ++step) {
      const double pa = 0.5 + 0.4 * std::cos(step / 40000.0 * 3.14159265);
      const uint32_t pick = rng();
      const uint64_t n = (rng() % 1000) / 1000.0 < pa ? A : B;
      for (Tier* T : {&before, &after}) {
        if ((int)T->held.size() >= N) T->take_back(pick);
        T->demote(n);
      }
    }
    printf("two sizes, %d demotions into a tier of %d records + 9 %%: lost, free lists per size %d, merged free space %d\n",
           steps, N, before.lost, after.lost);
    CHECK(before.lost > steps / 100);
    CHECK(after.lost * 10 < before.lost);
  }
  printf("%d cases, %d failed\n", cases, fails);
  if (fails == 0) printf("ALL OK\n");
  return fails ? 1 : 0;
}
