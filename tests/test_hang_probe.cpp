// The hang marker's probe decision (src/gpu_fail.h probe_allowed / probe_clears, #114), host only: which markers a
// probe may clear (a hang or a lost device on a discrete card under Linux, the card named), and that a failed probe
// never clears. The probe itself needs a discrete card under Linux (zero/clrt.h hang_probe): proven by a user's run.
// Build: .\build.ps1 tests\test_hang_probe.cpp   Run: .\bin\test_hang_probe.exe   (prints ALL OK)
#include "../src/log.h"
#include "../src/gpu_fail.h"
#include <cstdio>
#include <map>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
  using gpufail::probe_allowed;
  using gpufail::probe_clears;
  using M = std::map<std::string, std::string>;
  // metalchef1's case (#114): a lost device in decode_w8_sb on a B60 under Linux, the new marker's lines
  const M b60{{"kind", "lost"}, {"kernel", "decode_w8_sb"}, {"integrated", "0"}, {"pci", "0000:03:00.0"}};
  CHECK(probe_allowed(b60, true));
  CHECK(probe_clears(probe_allowed(b60, true), true));    // (the probe ran right: cleared)
  CHECK(!probe_clears(probe_allowed(b60, true), false));  // (it did not: refused, code 3)
  // a hang too
  M hang = b60;
  hang["kind"] = "hang";
  CHECK(probe_allowed(hang, true));
  // Windows: as before, refused (the user: Windows stays as it is)
  CHECK(!probe_allowed(b60, false));
  CHECK(!probe_clears(probe_allowed(b60, false), true));
  // an iGPU (the laptop's 125H, the 140T): a restart, whatever the probe would say (a hung iGPU can freeze the screen)
  M igpu = b60;
  igpu["integrated"] = "1";
  CHECK(!probe_allowed(igpu, true));
  CHECK(!probe_clears(probe_allowed(igpu, true), true));
  // the kind not known ("?": GPU 0's not read before the fault): refused
  M unknown = b60;
  unknown["integrated"] = "?";
  CHECK(!probe_allowed(unknown, true));
  // an older marker, without integrated= or pci=: refused as before
  CHECK(!probe_allowed(M{{"kind", "lost"}, {"kernel", "decode_w8_sb"}}, true));
  M nopci = b60;
  nopci.erase("pci");
  CHECK(!probe_allowed(nopci, true));
  M emptypci = b60;
  emptypci["pci"] = "";
  CHECK(!probe_allowed(emptypci, true));
  // another kind of failure ("error", code 5) writes no marker; were one there, it is not probed
  M other = b60;
  other["kind"] = "error";
  CHECK(!probe_allowed(other, true));
  if (fails) { printf("%d failed\n", fails); return 1; }
  printf("ALL OK\n");
  return 0;
}
