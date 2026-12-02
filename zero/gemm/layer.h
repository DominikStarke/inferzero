// A part of class Engine (zero/engine.h), included inside the class body: the shared GEMM layer's calls, Phase 1
// (docs/design-shared-gemm.md 3.1 and step 1; docs/plan-2026-11-30.md item 4). The model files call linear (and, as
// their routes move, linear_gu and experts) instead of naming a kernel's function. With ARC_GEMM_SHARED=1 a call is
// described as a GemmOp and run by gemm_run; off (the default) it calls today's function directly, as before.
// Both run today's code unchanged: the same functions, kernels, options and launches, so the results are bit for bit
// the same either way (checked per branch: golden hashes, gemm_check, the launch budget, split models on ARC_TP_SIM).
// ARC_GEMM_SHARED goes at Phase 4, when every route is the layer's own (design 6.0a point 2).
static bool gemm_shared() {
  static const bool on = getenv("ARC_GEMM_SHARED") && atoi(getenv("ARC_GEMM_SHARED")) != 0;
  return on;
}
// this engine's GPU kind (design 6.0a point 4's list), from the traits the engine already reads
gemm::Kind gemm_kind() const {
  if (zrt::xehpc()) return gemm::Kind::XeHPC;
  if (!zrt::integrated()) return cl_.sg8 ? gemm::Kind::XeHPG : gemm::Kind::Xe2HPG;
  if (zrt::panther_lake()) return gemm::Kind::Xe3LPG;
  if (!cl_.sg8) return gemm::Kind::Xe2LPG;  // (Lunar Lake: 16 / 32 lanes only)
  if (cl_.xmx) return gemm::Kind::XeLPGPlus;  // (Arrow Lake-H: 8-lane XMX)
  return zrt::xe_lpg() ? gemm::Kind::XeLPG : gemm::Kind::XeLP;
}
const gemm::Catalog& gemm_catalog() const { return gemm::catalog(gemm_kind()); }
// the route of the product running now, set by the branches of today's code as the layer takes them over (gemm_op.h)
gemm::Route gemm_route_ = gemm::Route::None;

// A dense layer's matrix: C[:, c_off..] (+)= x * w^T over Mp rows (today's matmul, its arguments unchanged)
void linear(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int c_off, int acc, bool act32,
            const std::source_location from = std::source_location::current()) {
  if (!gemm_shared()) return matmul(name, w, Mp, C, ldc, c_off, acc, act32, from);
  gemm::GemmOp op;
  op.op = gemm::OpKind::Dense;
  op.name = name, op.w = &w, op.Mp = Mp, op.C = C, op.ldc = ldc, op.c_off = c_off, op.acc = acc, op.act32 = act32;
  op.from = &from;
  gemm_run(op);
}

// Runs one product with today's code for its kind
void gemm_run(const gemm::GemmOp& op) {
  if (plan_on() && !gemm_said_) {  // (ARC_GEMM_PLAN=1: once an engine, the layer's GPU kind and its catalog)
    gemm_said_ = true;
    const gemm::Catalog& c = gemm_catalog();
    std::string r;
    for (int i = 0; i < c.n; ++i) r += (i ? ", " : "") + std::string(gemm::route_name(c.entries[i].route));
    LOG_INF("gemm-layer: on (ARC_GEMM_SHARED=1), GPU kind %s, catalog: %s\n", gemm::kind_name(c.kind), r.c_str());
  }
  switch (op.op) {
    case gemm::OpKind::Dense:
      matmul(op.name, *op.w, op.Mp, op.C, op.ldc, op.c_off, op.acc, op.act32, *op.from);
      return;
    default:
      throw std::logic_error(std::string("gemm_run: ") + op.name + ": this product's kind is not on the layer yet");
  }
}
bool gemm_said_ = false;
