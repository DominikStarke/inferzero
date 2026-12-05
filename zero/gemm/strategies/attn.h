// A part of class Engine (zero/engine.h), included inside the class body through zero/gemm/layer.h: the attention
// strategy's Engine side (the prompt-attention tuning plan's step A, 2026-12-05). The plan (gemm::AttnPlan,
// zero/gemm/attn_plan.h) is built once an engine from its GPU kind's entry and the switches (ARC_ATTN_PLAN, and the
// older ones it aliases); the Qwen models' route functions read it: layer_attn / qsa_attention / qsa_float_attention
// (engine_qwen.h), attn_decode_rows (engine.h), the XMX forms' set-up (zero/xe2/engine_xe2.h attnx_* / attnfx_*).
// Today's values everywhere, so the same kernels, options and launches as before. Gemma 4's attention
// (engine_gemma.h) and Inkling's (ink_attn) do not read it; attn_hs / attn_tpw keep Gemma's own rule.

mutable std::once_flag attn_once_;
mutable gemm::AttnPlan attn_plan_;
const gemm::AttnPlan& attn_plan() const {
  std::call_once(attn_once_, [this] {
    gemm::AttnIn in;
    in.kind = gemm_kind(), in.dpas = cl_.xmx, in.integrated = zrt::integrated();
    in.hpg = hp.n_head_kv > 0 ? hp.n_head / hp.n_head_kv : 1;
    in.hd = hp.head_dim, in.fx_hd = hp.qwen3 ? hp.head_dim : 256, in.gemma = hp.gemma;
    const gemm::AttnEnv env = gemm::attn_env_read();
    std::string notes;
    attn_plan_ = gemm::plan_attention(in, env, &notes);
    // (said once a process: the engines of a split read the same switches)
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
      if (!env.plan.empty())
        zlog::eprintf("inferzero: ARC_ATTN_PLAN=%s%s%s\n", env.plan.c_str(), notes.empty() ? "" : ": ", notes.c_str());
      else if (!notes.empty())
        zlog::eprintf("inferzero: attention plan: %s\n", notes.c_str());
      // (the older switches, aliases of ARC_ATTN_PLAN's keys: one line each, they keep working)
      if (env.qwen_ps_set) zlog::eprintf("inferzero: ARC_QWEN_PS is an alias of ARC_ATTN_PLAN's ps keys (ps,pns=,phg=,ptt=,ptpw=,from=)\n");
      if (env.fx_wg_set) zlog::eprintf("inferzero: ARC_ATTN_FX_WG is an alias of ARC_ATTN_PLAN's keys nt=,nh=\n");
      if (env.fa_gq_set) zlog::eprintf("inferzero: ARC_ATTN_FA_GQ is an alias of ARC_ATTN_PLAN's key gq=\n");
    }
  });
  return attn_plan_;
}
// attn_q8's work-group: 16 x its sub-groups a token x its tokens (512 by default; attn_tpw, attn_nsp: Gemma's too)
int attn_lsz() const { return 16 * attn_nsp() * attn_tpw(); }
bool attn_q8x_on_ = false;  // (k_attn_q8_ is the XMX form: attnx_init built it, its check passed)

static gemm::Route attn_catalog_route(gemm::AttnRoute r) {
  switch (r) {
    case gemm::AttnRoute::Q8: return gemm::Route::AttnQ8;
    case gemm::AttnRoute::Q8x: return gemm::Route::AttnQ8x;
    case gemm::AttnRoute::Ps: return gemm::Route::AttnPs;
    case gemm::AttnRoute::Fx: return gemm::Route::AttnFx;
    case gemm::AttnRoute::Fa: return gemm::Route::AttnFa;
    default: return gemm::Route::AttnDec;
  }
}
// The route of one layer's attention over T rows from position p0 (layer_attn's order): the float attention where
// the model keeps float K / V (Qwen4 / Flash Next precise); the sparse masks' attn_q8 -DQSA / attn_decode -DQSA; up to
// 8 rows the decode; a prompt chunk by the plan (attn_prompt_route)
gemm::AttnRoute attn_route(bool sparse, int T, int p0) const {
  if (!opt.attn_int8) return gemm::AttnRoute::Fa;
  if (sparse) return T > 8 ? gemm::AttnRoute::Q8 : gemm::AttnRoute::Dec;
  if (T <= 8) return gemm::AttnRoute::Dec;
  return gemm::attn_prompt_route(attn_plan(), T, p0, k_attn_fx_ != nullptr, attn_q8x_on_);
}
// ARC_GEMM_PLAN=1: the attention's line, once a distinct plan an engine, with its catalog entry (a route the kind's
// catalog lacks is said, as the GEMMs' check mode does)
void attn_note(gemm::AttnRoute r, int T, const char* why) {
  if (!plan_on()) return;
  const gemm::Shape s = gemm::shape_of(T);
  const gemm::Route cr = attn_catalog_route(r);
  const gemm::Entry* e = gemm_catalog().find(cr, gemm::OpKind::Attn, s);
  const std::string par = gemm::attn_plan_text(attn_plan(), r);
  const std::string key = std::string("attention|") + gemm::route_name(cr) + "|" + gemm::shape_name(s) + "|" + why + "|" + par;
  if (!gemm_plans_.insert(key).second) return;
  if (!e)
    LOG_WRN("gemm-layer: route %s for %s rows (attention) is not in GPU kind %s's catalog\n", gemm::route_name(cr),
            gemm::shape_name(s), gemm::kind_name(gemm_kind()));
  LOG_INF("gemm-layer plan: attention | hpg %d hd %d | T %s -> %s (%s) | %s | entry: %s\n", hp.n_head / hp.n_head_kv,
          hp.head_dim, gemm::shape_name(s), gemm::route_name(cr), why, par.c_str(), e ? e->kernels : "none");
}
