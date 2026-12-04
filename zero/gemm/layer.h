// A part of class Engine (zero/engine.h), included inside the class body: the shared GEMM layer's calls, Phase 1
// (docs/design-shared-gemm.md 3.1 and step 1; docs/plan-2026-11-30.md item 4). The model files call linear (and, as
// their routes move, linear_gu, experts, linear_f32 and gemm_body) instead of naming a kernel's function. With
// ARC_GEMM_SHARED=1 a call is described as a GemmOp and run by gemm_run; off (the default) it calls today's function
// directly, as before.
// Both run today's code unchanged: the same functions, kernels, options and launches, so the results are bit for bit
// the same either way (checked per branch: golden hashes, gemm_check, the launch budget, split models on ARC_TP_SIM).
// ARC_GEMM_SHARED goes at Phase 4, when every route is the layer's own (design 6.0a point 2).
static bool gemm_shared() {
  static const bool on = getenv("ARC_GEMM_SHARED") && atoi(getenv("ARC_GEMM_SHARED")) != 0;
  return on;
}
// this engine's GPU kind (design 6.0a point 4's list): the hardware, by PCI device ID (zero/gemm/kind.h), not by the
// XMX switch or the driver's extensions (cl_.xmx is a filter on the XMX routes, not the kind)
gemm::Kind gemm_kind() const {
  return gemm::kind_of(zrt::pci_device_id(), zrt::integrated(), zrt::xehpc(), cl_.sg8);
}
const gemm::Catalog& gemm_catalog() const { return gemm::catalog(gemm_kind()); }
// the route of the product running now, set by the branches of today's code as the layer takes them over (gemm_op.h)
gemm::Route gemm_route_ = gemm::Route::None;
// A route for a scope of today's code (a branch of matmul1, a product gemm_run runs): gemm_route_ and the thread's
// spill record (zrt::gemm_form_route, zero/clrt.h: the kernels created inside are recorded under it), the outer
// route back at its end. Nothing with the switch off: the record and the route are the layer's alone
struct GemmRouteScope {
  Engine* e = nullptr;
  gemm::Route was = gemm::Route::None;
  const char *wk = nullptr, *wr = nullptr;
  GemmRouteScope(Engine& en, gemm::Route r) {
    if (!gemm_shared()) return;
    e = &en, was = en.gemm_route_, wk = zrt::gemm_form_kind, wr = zrt::gemm_form_route;
    en.gemm_route_ = r;
    zrt::gemm_form_kind = gemm::kind_name(en.gemm_kind());
    zrt::gemm_form_route = gemm::route_name(r);
  }
  ~GemmRouteScope() {
    if (!e) return;
    e->gemm_route_ = was;
    zrt::gemm_form_kind = wk;
    zrt::gemm_form_route = wr;
  }
  GemmRouteScope(const GemmRouteScope&) = delete;
  GemmRouteScope& operator=(const GemmRouteScope&) = delete;
};

// A dense layer's matrix: C[:, c_off..] (+)= x * w^T over Mp rows (today's matmul, its arguments unchanged)
void linear(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int c_off, int acc, bool act32,
            const std::source_location from = std::source_location::current()) {
  if (C == logits_) ++logits_gen_;  // (a head's rows: a compacted row's full one is read only while unchanged)
  if (!gemm_shared()) return matmul(name, w, Mp, C, ldc, c_off, acc, act32, from);
  gemm::GemmOp op;
  op.op = gemm::OpKind::Dense;
  op.name = name, op.w = &w, op.Mp = Mp, op.C = C, op.ldc = ldc, op.c_off = c_off, op.acc = acc, op.act32 = act32;
  op.from = &from;
  gemm_run(op);
}

// The FFN's gate and up in one launch where a form takes them (today's xw_gu_matmul for a prompt chunk, fused: gate's
// output and silu(gate) * up in C[:, 0..ldc); gemv_gu for one token: gate's rows at C, up's at C + gate's N). false:
// not taken, and the caller runs its two linear calls as before
bool linear_gu(const GpuWeight& g, const GpuWeight& u, int Mp, cl_mem C, int ldc, bool act32, bool fused,
               const std::source_location from = std::source_location::current()) {
  if (!gemm_shared()) return fused ? xw_gu_matmul(g, u, Mp, C, ldc, act32) : gemv_gu(g, u, Mp, C, from);
  gemm::GemmOp op;
  op.op = gemm::OpKind::GateUp;
  op.name = "gemm_gate_up", op.w = &g, op.w2 = &u, op.Mp = Mp, op.C = C, op.ldc = ldc, op.act32 = act32, op.fused = fused;
  op.from = &from;
  return gemm_run(op);
}

// The products whose code Phase 1 does not split into a GemmOp's fields yet: one MoE part over its tiles (experts) and
// the f32 / bf16 products (linear_f32). The caller passes today's code as fn and the branch it takes as route; fn runs
// as it is, off or on. On, it runs inside gemm_run, which notes the route first (its catalog check, ARC_GEMM_PLAN)
template <class Fn>
void gemm_body(gemm::OpKind k, const char* name, gemm::Route route, Fn&& fn,
               const std::source_location from = std::source_location::current()) {
  if (!gemm_shared()) {
    fn();
    return;
  }
  using F = std::remove_reference_t<Fn>;
  gemm::GemmOp op;
  op.op = k, op.name = name, op.route = route, op.from = &from;
  op.body = [](void* c) { (*static_cast<F*>(c))(); };
  op.ctx = const_cast<void*>(static_cast<const void*>(std::addressof(fn)));
  gemm_run(op);
}
template <class Fn>
void experts(const char* name, gemm::Route route, Fn&& fn,
             const std::source_location from = std::source_location::current()) {
  gemm_body(gemm::OpKind::Experts, name, route, std::forward<Fn>(fn), from);
}
template <class Fn>
void linear_f32(const char* name, Fn&& fn, const std::source_location from = std::source_location::current()) {
  gemm_body(gemm::OpKind::F32, name, gemm::Route::F32, std::forward<Fn>(fn), from);
}

// Runs one product with today's code for its kind; false: a GateUp form not taken (linear_gu)
bool gemm_run(const gemm::GemmOp& op) {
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
      return true;
    case gemm::OpKind::GateUp: {
      const gemm::Route r = op.fused ? gemm::Route::XwGu : gemm::Route::GemvGu;
      bool taken;
      {
        const GemmRouteScope rs(*this, r);
        taken = op.fused ? xw_gu_matmul(*op.w, *op.w2, op.Mp, op.C, op.ldc, op.act32)
                         : gemv_gu(*op.w, *op.w2, op.Mp, op.C, *op.from);
      }
      // (only a form that ran is a plan: one not taken leaves the caller's two linear calls, planned themselves)
      if (taken) gemm_check_plan(op.op, {r, gemm::shape_of(cur_T_), op.fused ? "prompt chunk, fused" : "one token"}, op.name, op.w);
      return taken;
    }
    case gemm::OpKind::Experts:
    case gemm::OpKind::F32:
    case gemm::OpKind::F16: {
      // (the route is the branch of today's code the caller took: layer_moe's rules, the f32 / f16 products' own)
      gemm_check_plan(op.op, {op.route, gemm::shape_of(cur_T_), "the caller's branch"}, op.name, nullptr);
      const GemmRouteScope rs(*this, op.route);
      op.body(op.ctx);
      return true;
    }
    default:
      throw std::logic_error(std::string("gemm_run: ") + op.name + ": this product's kind is not on the layer yet");
  }
}
bool gemm_said_ = false;

// ---- Phase 2's first part (docs/design-shared-gemm.md 3.5; docs/design-qwen4.md section 2 item 1): the planner, the
// catalog's selectors, and the check that every product runs through the layer.
// The planner's pick for a dense matrix: the route today's matmul1 takes, by the same tests in the same order (one
// token: the GEMV; 2-8 rows: the many-row GEMV; a chunk: H8 where h8_takes, else the W8 tile, which takes the f16
// GEMM inside where x16_ is on). matmul1 runs the pick with the layer off and on, so both are bit for bit as before.
// No cache: the tests are a few compares, as today's branches were; the kernels stay cached on the weight (g1k)
gemm::Plan plan_dense(const GpuWeight& w, int Mp) const {
  const gemm::Shape s = gemm::shape_of(cur_T_);
  if (cur_T_ == 1) return {gemm::Route::Gemv, s, "one token"};
  if (cur_T_ > 1 && cur_T_ <= 8) return {gemm::Route::GemvMt, s, "2-8 rows"};
  if (h8_takes(w, Mp)) return {gemm::Route::H8, s, "h8_takes"};
  return {gemm::Route::Tile, s, x16_ ? "the W8 tile (x16_ on: the f16 GEMM where it takes the shape)" : "the W8 tile"};
}
// The layer's check mode, ARC_GEMM_SHARED=1 with ARC_GEMM_PLAN=1: the pick must have an entry of its route in this GPU
// kind's catalog whose selector covers the product's kind and shape class, or the catalog is missing a branch of
// today's code (said once per route and class; the product runs as it is); each distinct plan printed once, with its
// entry. Nothing with the plan log off, so a speed A/B of the layer measures the layer, not its checks
void gemm_check_plan(gemm::OpKind op, const gemm::Plan& p, const char* name, const GpuWeight* w) {
  if (!plan_on() || !gemm_shared()) return;
  const gemm::Entry* e = gemm_catalog().find(p.route, op, p.shape);
  const int bit = (int)p.route * 4 + (p.shape == gemm::T1 ? 0 : p.shape == gemm::T2_8 ? 1 : p.shape == gemm::T9_255 ? 2 : 3);
  if (!e && !(gemm_missing_bits_[bit / 64] >> (bit % 64) & 1)) {
    gemm_missing_bits_[bit / 64] |= 1ull << (bit % 64);
    LOG_WRN("gemm-layer: route %s for %s rows (%s) is not in GPU kind %s's catalog\n", gemm::route_name(p.route),
            gemm::shape_name(p.shape), name, gemm::kind_name(gemm_kind()));
  }
  const std::string key = std::string(name) + "|" + (w ? ggml_type_name(w->type) : "-") + "|" + gemm::route_name(p.route) +
                          "|" + gemm::shape_name(p.shape);
  if (!gemm_plans_.insert(key).second) return;
  LOG_INF("gemm-layer plan: %s | %s | T %s -> %s (%s) | entry: %s\n", name, w ? ggml_type_name(w->type) : "-",
          gemm::shape_name(p.shape), gemm::route_name(p.route), p.why, e ? e->kernels : "none");
}
uint64_t gemm_missing_bits_[2] = {0, 0};  // ((route, shape class) pairs said missing: Route::Count x 4 bits)
std::set<std::string> gemm_plans_;        // (the plans ARC_GEMM_PLAN printed, this engine's)
// The products that ran outside the layer (the check mode: ARC_GEMM_SHARED=1 with ARC_GEMM_PLAN=1): a product kernel (a GEMV, GEMM, expert or f32 / f16
// product, or a W8 decode for one) launched in a forward pass with no route set, so no linear / experts / linear_f32
// call around it. Said once per kernel and role; the goal is none, for every model (Qwen4 first)
static bool gemm_product_kernel(const std::string& k) {
  for (const char* p : {"gemv", "gemm", "moe_gateup", "moe_down", "moe_rg", "hc_gemm_f32", "ink_mm_f32", "vit_gemm_f16",
                        "decode_w8"})
    if (k.rfind(p, 0) == 0) return true;
  return false;
}
void gemm_note_outside(const char* role, cl_kernel k) {
  if (!plan_fwd_ || !k || gemm_route_ != gemm::Route::None || !gemm_product_kernel(k->name)) return;
  if (!gemm_outside_.insert(std::string(role) + "|" + k->name).second) return;
  LOG_WRN("gemm-layer: %s (kernel %s) ran outside the layer: no linear / experts / linear_f32 call around it\n", role,
          k->name.c_str());
}
std::set<std::string> gemm_outside_;
