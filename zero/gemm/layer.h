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
// This GPU's defaults from its kind's entry (zero/gemm/kind_defaults.h): the GEMV rules, the rows by thread count, the
// register file, the W8 tile's values. Once per engine (each GPU of a split its own), on the GEMVs' path, so not
// recomputed. The MoE-dependent default (the one-token GEMV's reads ahead) is xe2_gemv_pf_kind's, also once
mutable std::once_flag gd_once_;
mutable gemm::GpuDefaults gd_;
const gemm::GpuDefaults& gemm_defaults() const {
  std::call_once(gd_once_, [this] { gd_ = gemm::defaults_for(gemm_kind(), cl_.xmx, (int)zrt::hw_threads(), false); });
  return gd_;
}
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
// No cache of the pick: the tests are a few compares, as today's branches were; the one-token GEMV's values and kernels
// stay cached on the weight (g1rows, g1k) as before.
// Phase 2's second part: the route's parameters too (gemm::GemvParams / GemvMtParams / TileParams), by today's rules
// moved here from the route functions unchanged (acc: the product's epilogue, 2 the fused SwiGLU). H8 keeps its own
// (h8_matmul), the f16 GEMM its own (x16_matmul)
gemm::Plan plan_dense(const GpuWeight& w, int Mp, int acc, bool act32) const {
  gemm::Plan p;
  p.shape = gemm::shape_of(cur_T_);
  // (a matrix in host memory the CPU computes, ARC_HOST_CPU=1: picked first, as mm_gemv tried it first, and before
  //  plan_gemv, which keeps its values on the weight: a product the CPU takes chooses and stores nothing)
  if (cur_T_ == 1 && act32 && host_cpu_takes(w, acc)) {
    p.route = gemm::Route::HostCpuGemv, p.why = "a matrix in host memory, ARC_HOST_CPU";
  } else if (cur_T_ == 1) {
    p.route = gemm::Route::Gemv, p.why = "one token";
    plan_gemv(w, p.gemv);
  } else if (cur_T_ > 1 && cur_T_ <= 8) {
    p.route = gemm::Route::GemvMt, p.why = "2-8 rows";
    plan_gemv_mt(w, acc, p.mt);
  } else if (h8_takes(w, Mp)) {
    p.route = gemm::Route::H8, p.why = "h8_takes";
  } else {
    p.route = gemm::Route::Tile;
    p.why = x16_ ? "the W8 tile (x16_ on: the f16 GEMM where it takes the shape)" : "the W8 tile";
    plan_tile(w, Mp, acc, p.tile);
  }
  return p;
}
// One token's GEMV: the rows per sub-group by type and height (gemv1_rows), split-K where ARC_GEMV_SPLITK takes the
// matrix, the reads ahead and the register file. Chosen at the weight's first use and kept on it (per form: plain and
// the two-pass -DQ2F), as mm_gemv did
void plan_gemv(const GpuWeight& w, gemm::GemvParams& g) const {
  g.fused = q2_fuse_;
  const int fz = g.fused ? 1 : 0;
  if (!w.g1k[fz]) {
    bool vk = false;
    w.g1rows = gemv1_rows(w, vk);
    w.g1vk = vk;
    // (ARC_GEMV_SPLITK: S sub-groups share a row group of G rows; not the fused two-pass GEMV, tiled IQ3_S, the output
    //  head, the probes (ARC_GV_PROBE, mm_gemv) or ARC_GEMV_DEEP's ring, whose prefetch assumes the unsplit order)
    static const int gv_probe = getenv("ARC_GV_PROBE") ? atoi(getenv("ARC_GV_PROBE")) : 0;
    const bool probe = gv_probe && !vk && &w != &lm_head_;
    int grows = w.g1rows, split = 1;
    if (!fz && !w.iq3t && !probe && &w != &lm_head_ && xe2_gemv_pf_kind() != 3 && !gemv_splitk(w, grows, split))
      grows = w.g1rows, split = 1;
    if (!fz) w.g1srows = grows, w.g1split = split;
  }
  g.vk = w.g1vk;
  g.rows = w.g1rows;
  g.srows = fz ? w.g1rows : w.g1srows;
  g.split = fz ? 1 : w.g1split;
  // (both read once: no string copied or switch read a call; before, they were read only when the kernel was built)
  static const bool grf256 = !xe2_gemv_grf().empty();
  g.grf256 = grf256;
  g.pf = g.vk ? 0 : xe2_gemv_pf_kind();  // (gemv_v reads its own way: no reads-ahead option; cached per engine)
}
// 2-8 rows: gemv_mt_v for the codebook types, IQ3_S and Qwen3-ASR's two-pass Q8_0; the rows per sub-group by type, row
// length and token count, then by the GPU's thread count on discrete cards (xe2_gemv_mt_rows).
// 27B, 8 rows (bench/gemv_bench): IQ3_XXS gate 23.4 -> 42.9 GB/s with 4 rows per sub-group, IQ3_S down (now gemv_mt_v)
// 22.6 -> 38.9 with 2; Q6_K one row (it spills with more)
void plan_gemv_mt(const GpuWeight& w, int acc, gemm::GemvMtParams& m) const {
  // (Qwen3-ASR's Q8_0 in two-pass mode, 2-4 rows (batched parts): gemv_mt_v, both passes over one read of the weights
  //  (gemv_mt has no -DQ2F: two launches, every matrix read twice). Tiled IQ3_S, ARC_IQ3S_TILE: gemv_mt with the IQ3T
  //  decode; gemv_mt_v reads one superblock a lane)
  m.vk = gemv_v_ok(w) || (w.type == GGML_IQ3_S && !w.iq3t) || (hp.qwen3 && w.type == GGML_Q8_0 && q2_fuse_ && acc <= 1);
  int gr = m.vk ? gemv_v_rows(w) : w.N <= 4096 ? 1 : w.N <= 8192 ? 2 : 4;
  // Below 6 tokens (MTP verification of prose: 2-3 rows) 4 rows per sub-group for the codebook types and for long rows
  // (K >= 8192, the FFN down projection), Q4_K / IQ4_XS short rows 2: 27B, bench/gemv_bench, 3 tokens: gate IQ3_XXS
  // 57.8 -> 64.7 GB/s, down Q4_K 57.5 -> 70.6; Indonesian prose with MTP 6.95 -> 7.2 tok/s. With 6-8 tokens the earlier
  // rule stays: there 4 for the down projection and 2 for gate / up were faster only in bench/gemv_bench (code with 7
  // drafts or DFlash2 2 % slower in the model). Bit-identical either way.
  {
    const bool cb = m.vk && w.type != GGML_IQ4_XS;
    if (w.type == GGML_Q6_K) gr = 1;
    else if (cur_T_ < 6 && (m.vk || w.type == GGML_Q4_K)) gr = w.K >= 8192 || cb ? 4 : 2;
    else gr = w.type == GGML_IQ3_S ? 2 : m.vk ? (w.N >= 8192 ? 4 : 2) : std::min(gr, 2);
  }
  // (two-pass mode, 2-4 tokens: gemv_mt_v with the residuals as TB further slots, -DQ2F, both passes in one launch)
  m.fused = q2_fuse_ && m.vk && acc <= 1;
  m.rows = xe2_gemv_mt_rows(w, cur_T_, gr, m.fused);
  m.tb = m.fused ? 2 * cur_T_ : cur_T_;
  m.grf256 = xe2_gemv_mt_grf256();
}
// A chunk's W8 tile: the 140T preset's forms where it takes the GEMM (p140_take), else the GPU's default; the tile's
// tokens, column groups, split-K pieces, token tiles a work-group and the row sweep
void plan_tile(const GpuWeight& w, int Mp, int acc, gemm::TileParams& t) const {
  // (the 140T preset: XMX with 32 tokens, 2 column groups and 128 registers where it takes the GEMM, else the DP4a
  //  default: 16 tokens, 256 registers, one column group)
  const bool pt = p140_take(w, Mp);
  t.form = pt ? 1 : p140_ ? 0 : -1;
  // (the GPU's default, its kind's entry (zero/gemm/kind_defaults.h), unless a switch is set: ARC_GEMM_CG, ARC_GEMM_TM,
  //  ARC_GEMM_SPLIT, ARC_GEMM_RG, ARC_GEMM_WGY)
  const gemm::GpuDefaults& gd = gemm_defaults();
  static const bool cg_set = getenv("ARC_GEMM_CG") != nullptr, tm_set = getenv("ARC_GEMM_TM") != nullptr;
  const int cg_def = gd.tile_cg > 0 && (w.N / 16) % gd.tile_cg == 0 ? gd.tile_cg : 1;
  t.cg = pt ? 2 : p140_ ? 1 : cg_set ? xe2_cg_for(w.N) : cg_def;
  t.tm = pt ? 32 : p140_ ? 16 : tm_set ? gemm_tm() : gd.tile_tm;
  static const int rg_env = getenv("ARC_GEMM_RG") ? std::max(1, atoi(getenv("ARC_GEMM_RG"))) : 0;
  static const bool wgy_set = getenv("ARC_GEMM_WGY") != nullptr;
  static const int wgy_env = wgy_set ? atoi(getenv("ARC_GEMM_WGY")) : 0;
  const int wgy_max = wgy_set ? wgy_env : gd.tile_wgy_max;
  static const int sk_env = getenv("ARC_GEMM_SPLIT") ? std::clamp(atoi(getenv("ARC_GEMM_SPLIT")), 0, 4096) : -1;
  const int sk_sb = sk_env >= 0 ? sk_env : gd.tile_split_sb;
  // Long reductions are split into ~17-superblock pieces (the activation slab of a token-row group then stays in L3);
  // later pieces accumulate into C. Token rows are swept together per weight slice (rgroup).
  // (ARC_GEMM_SPLIT: superblocks per split-K piece, default 17; 0: no split-K; clamped: no overflow of the piece count.
  //  Not bit-identical to one pass: the pieces' float sums are added in another order. 27B, 600-token prompt + 8
  //  tokens, against ARC_GEMM_SPLIT=0: KL mean 0.00067, max 0.0017, the same greedy tokens (laptop, 2026-11-12, audit
  //  "needs a GPU" #1). The fused SwiGLU, acc 2, needs the whole sum in one piece: silu(gate) * (u1 + u2), not
  //  silu(gate) * u1 + u2; no model fuses it over rows longer than 8192 yet)
  const int nsb = w.K / 256;
  t.splits = acc != 2 && w.K > 8192 && sk_sb > 0 ? (nsb + sk_sb - 1) / sk_sb : 1;
  t.rgroup = rg_env > 0 ? rg_env : gd.tile_rgroup;
  t.wgy = 1;
  if (t.tm > 0 && Mp % t.tm == 0)  // (a shape the tile does not cover: mm_tile throws before any launch)
    while (t.wgy < wgy_max && (Mp / t.tm) % (t.wgy * 2) == 0) t.wgy *= 2;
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
  const std::string par = plan_params_text(p);
  const std::string key = std::string(name) + "|" + (w ? ggml_type_name(w->type) : "-") + "|" + gemm::route_name(p.route) +
                          "|" + gemm::shape_name(p.shape) + "|" + par;
  if (!gemm_plans_.insert(key).second) return;
  LOG_INF("gemm-layer plan: %s | %s | T %s -> %s (%s) | %s | entry: %s\n", name, w ? ggml_type_name(w->type) : "-",
          gemm::shape_name(p.shape), gemm::route_name(p.route), p.why, par.c_str(), e ? e->kernels : "none");
}
// (the route's parameters, ARC_GEMM_PLAN's line)
static std::string plan_params_text(const gemm::Plan& p) {
  char b[160];
  switch (p.route) {
    case gemm::Route::Gemv:
      snprintf(b, sizeof b, "%s rows %d (split-K %d x %d) pf %d%s%s", p.gemv.vk ? "gemv_v" : "gemv", p.gemv.rows,
               p.gemv.split, p.gemv.srows, p.gemv.pf, p.gemv.fused ? " Q2F" : "", p.gemv.grf256 ? " grf256" : "");
      return b;
    case gemm::Route::GemvMt:
      snprintf(b, sizeof b, "%s rows %d tb %d%s%s", p.mt.vk ? "gemv_mt_v" : "gemv_mt", p.mt.rows, p.mt.tb,
               p.mt.fused ? " Q2F" : "", p.mt.grf256 ? " grf256" : "");
      return b;
    case gemm::Route::Tile:
      snprintf(b, sizeof b, "form %d tm %d cg %d splits %d wgy %d rgroup %d", p.tile.form, p.tile.tm, p.tile.cg,
               p.tile.splits, p.tile.wgy, p.tile.rgroup);
      return b;
    default: return "-";
  }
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
