// The shared GEMM layer's GPU kinds (zero/gemm/kind.h): one device ID a kind, DG1 and the 140T included, and the
// traits only for an ID the table does not know. No GPU needed.
//   .\build.ps1 tests\test_gemm_kind.cpp; .\bin\test_gemm_kind.exe   (ALL OK)
#include "../zero/gemm/kind.h"
#include <cstdio>
#include <cstring>

static int fails = 0;
static void check(const char* what, uint32_t id, bool igpu, bool hpc, bool sg8, gemm::Kind want) {
  const gemm::Kind got = gemm::kind_of(id, igpu, hpc, sg8);
  const bool ok = got == want;
  printf("%s %-44s 0x%04X -> %s%s%s\n", ok ? "ok  " : "FAIL", what, id, gemm::kind_name(got), ok ? "" : ", want ",
         ok ? "" : gemm::kind_name(want));
  fails += !ok;
}

int main() {
  using K = gemm::Kind;
  check("Iris Xe (Tiger Lake)", 0x9A49, true, false, true, K::XeLP);
  check("UHD 770 (Raptor Lake)", 0xA780, true, false, true, K::XeLP);
  check("DG1 (discrete Xe-LP, 8 lanes)", 0x4905, false, false, true, K::XeLP);
  check("Meteor Lake 125H", 0x7D55, true, false, true, K::XeLPG);
  check("Arrow Lake-S", 0x7D67, true, false, true, K::XeLPG);
  check("Arrow Lake-H 140T", 0x7D51, true, false, true, K::XeLPGPlus);
  check("Arrow Lake-H 140T, XMX off (traits alike)", 0x7DD1, true, false, true, K::XeLPGPlus);
  check("Lunar Lake 140V", 0x64A0, true, false, false, K::Xe2LPG);
  check("Lunar Lake, 8 lanes said (ID wins)", 0x6420, true, false, true, K::Xe2LPG);
  check("Panther Lake B390", 0xB080, true, false, false, K::Xe3LPG);
  check("A770", 0x56A0, false, false, true, K::XeHPG);
  check("A380", 0x56A5, false, false, true, K::XeHPG);
  check("B580", 0xE20B, false, false, false, K::Xe2HPG);
  check("Pro B70", 0xE223, false, false, false, K::Xe2HPG);
  check("Data Center GPU Max (ID)", 0x0BD5, false, false, false, K::XeHPC);
  check("Data Center GPU Max (by name)", 0x1234, false, true, false, K::XeHPC);
  check("unknown discrete, 8 lanes", 0x1234, false, false, true, K::XeHPG);
  check("unknown discrete, 16 lanes", 0x1234, false, false, false, K::Xe2HPG);
  check("unknown iGPU", 0x1234, true, false, true, K::XeLP);
  check("no ID read (0), iGPU", 0, true, false, true, K::XeLP);
  // every kind has a label of its own
  for (int a = 0; a < (int)K::Count; ++a)
    for (int b = a + 1; b < (int)K::Count; ++b)
      if (!strcmp(gemm::kind_name((K)a), gemm::kind_name((K)b))) { printf("FAIL two kinds, one label\n"); ++fails; }
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
