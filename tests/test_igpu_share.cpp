// An integrated GPU's share of the RAM as the plans count it (src/igpu_share.h, issue #127), host only: the
// total-based cap, the available-based one (Linux), and the cases that came from users' machines.
// Build: .\build.ps1 tests\test_igpu_share.cpp   Run: .\bin\test_igpu_share.exe   (prints ALL OK)
// Linux: g++ -std=c++17 -O1 tests/test_igpu_share.cpp -o /tmp/test_igpu_share && /tmp/test_igpu_share
#include "../src/igpu_share.h"
#include <cmath>
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static uint64_t gib(double g) { return (uint64_t)(g * 1073741824.0); }
static double as_gib(uint64_t v) { return v / 1073741824.0; }
static bool near(uint64_t v, double g) { return std::fabs(as_gib(v) - g) < 0.005; }

int main() {
  // tof06's Arc 140T on Linux (#127): 30.8 GiB of RAM (the 26.80-GiB cap f68c42fe printed), a 28.51-GiB share,
  // 22 GiB available at load (8.6 GiB used by services at boot). Inkling planned 26.28 GiB on the GPU and lost it;
  // --ctx 262144 (~20.2 GiB) worked.
  const uint64_t ram = gib(30.8), dev = gib(28.51), avail = gib(22.0);
  CHECK(near(igpu::total_cap(ram), 26.80));
  CHECK(near(igpu::avail_floor(ram), 2.0));
  CHECK(near(igpu::avail_cap(ram, avail), 20.0));
  CHECK(near(igpu::share(dev, ram, avail, true), 20.0));  // (Linux: the available RAM binds)
  CHECK(igpu::share(dev, ram, avail, true) < gib(20.2));   // (under his working 262K)
  CHECK(near(igpu::share(dev, ram, avail, false), 26.80));  // (without it: f68c42fe's cap)
  // the same machine with nothing else running (~29 GiB available): the total cap binds again
  CHECK(near(igpu::share(dev, ram, gib(29.0), true), 26.80));
  // the 125H on Windows: 31.71 GiB of RAM, an 18.34-GiB share; whatever is available, the share stays
  const uint64_t r125 = gib(31.71), d125 = gib(18.34);
  for (double a : {4.0, 12.0, 20.0, 30.0}) CHECK(igpu::share(d125, r125, gib(a), false) == d125);
  // ... and what it would give if the available RAM were counted there (why Windows is left out): 12 GiB free -> 10
  CHECK(near(igpu::share(d125, r125, gib(12.0), true), 10.0));
  // a 64-GiB machine: the floors are 1/8 and 1/16 of the RAM
  CHECK(near(igpu::total_cap(gib(64)), 56.0));
  CHECK(near(igpu::avail_floor(gib(64)), 4.0));
  CHECK(near(igpu::avail_cap(gib(64), gib(50.3)), 46.0));  // (46.3 rounded down to the half GiB)
  // the available RAM unknown (0): no available-based cap
  CHECK(igpu::avail_cap(ram, 0) == 0);
  CHECK(near(igpu::share(dev, ram, 0, true), 26.80));
  // less available than the floor: half a GiB, not "no cap"
  CHECK(near(igpu::avail_cap(ram, gib(1.5)), 0.5));
  CHECK(near(igpu::share(dev, ram, gib(1.5), true), 0.5));
  // a share below both caps is kept as it is
  CHECK(igpu::share(gib(8), ram, avail, true) == gib(8));
  // RAM unknown (0): nothing capped by the total
  CHECK(igpu::total_cap(0) == 0);
  CHECK(igpu::share(dev, 0, 0, true) == dev);
  // rounding: a few MB more or less available gives the same share (the --ctx auto cache key holds it)
  CHECK(igpu::avail_cap(ram, gib(22.0)) == igpu::avail_cap(ram, gib(22.0) + (40ull << 20)));
  printf("tof06's 140T: share %.2f GiB (total cap %.2f, available %.2f less %.2f)\n",
         as_gib(igpu::share(dev, ram, avail, true)), as_gib(igpu::total_cap(ram)), as_gib(avail),
         as_gib(igpu::avail_floor(ram)));
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
