// A part of class Engine (zero/engine.h), included inside the class body: a generated token's logits compacted on the
// GPU for the host's sampler (docs/design-step-waits.md step 5). A caller sets defer_logits around one forward() /
// verify(): the head's rows stay in logits_ (no read), then compact_logits() runs lg_max / lg_compact (ops.cl) and
// reads per row the tokens whose raw logit is >= the row's max - delta, the raw logits of the tokens it names
// (the sampler's touched ones) and the row's cut: tools/sampler.h sample_sparse() samples from that exactly as from
// the full row, or says it needs the full row, which full_row() reads while no head has written logits_ since.
// Not on a split model (its rows are gathered from the GPUs) or where a row is not n_vocab logits.
 public:
  struct CompactRow {
    int V = 0;
    float cut = 0.0f;
    bool complete = false;                     // (no NaN in the row, every candidate read)
    std::vector<std::pair<int, float>> cand;   // (token, raw logit), token ascending, every raw logit >= cut
    std::vector<std::pair<int, float>> extra;  // (token, raw logit) of the tokens asked for, as asked (ascending)
  };
  bool defer_logits = false;  // (the caller's, around one forward / verify)
  bool compact_ok() const {
    static const bool off = getenv("ARC_LOGITS_FULL") && atoi(getenv("ARC_LOGITS_FULL")) != 0;
    return !off && !opt.dry && tp_front_ == nullptr && pp_front_ == nullptr && pp_first() && pp_last() &&
           n_logits() == hp.n_vocab && logits_ != nullptr;
  }
  // rows [0, rows) of the deferred head: per row the candidates >= max - delta and the raw logits of `extra`
  // (ascending, each in [0, n_vocab)); max and delta over the tokens not in extra (the sampler's touched ones, whose
  // values it changes). delta: dmax when need is 0, else the smallest quarter step that holds `need` such logits, at
  // most dmax (ops.cl lg_compact). One read sized from the last counts, a second one when a row has more.
  void compact_logits(int rows, float dmax, uint32_t need, const std::vector<int>& extra, std::vector<CompactRow>& out) {
    if (!deferred_ || logits_gen_ != deferred_gen_ || rows < 1 || (size_t)rows * hp.n_vocab * 4 > logits_->size)
      throw std::runtime_error("compact_logits: no deferred head rows");  // (again on the same rows: allowed)
    const uint32_t V = (uint32_t)hp.n_vocab, R = (uint32_t)rows, ne = (uint32_t)extra.size();
    const uint32_t G = (uint32_t)std::min<int>(64, std::max<int>(1, ((int)V + 2047) / 2048)), chunk = (V + G - 1) / G;
    const uint32_t ne_cap = (ne + 1023) / 1024 * 1024;  // (the staging and the buffer grow in steps)
    const size_t out_words = (size_t)R * 4 + (size_t)R * ne_cap + (size_t)R * kCompactCap * 2;
    if (!lg_part_ || lg_part_->size < (size_t)R * G * 2 * 4) { free_buf(lg_part_); lg_part_ = buf((size_t)R * G * 2 * 4); }
    if (!lg_out_ || lg_out_->size < out_words * 4) { free_buf(lg_out_); lg_out_ = buf(out_words * 4); }
    if (!lg_hist_ || lg_hist_->size < (size_t)R * 256 * 4) { free_buf(lg_hist_); lg_hist_ = buf((size_t)R * 256 * 4); }
    if (ne && (!lg_extra_ || lg_extra_->size < (size_t)ne_cap * 4)) { free_buf(lg_extra_); lg_extra_ = buf((size_t)ne_cap * 4); }
    const uint32_t mwords = (V + 31) / 32;
    if (ne) {
      lg_extra_host_.assign(ne_cap, 0);
      std::copy(extra.begin(), extra.end(), lg_extra_host_.begin());
      write_nowait(nw_lgx_, lg_extra_, 0, lg_extra_host_.data(), (size_t)ne_cap * 4);
      // (the same tokens as a bit mask: out of the row's max and the histogram)
      if (!lg_mask_) lg_mask_ = buf((size_t)mwords * 4);
      lg_mask_host_.assign(mwords, 0u);
      for (int t : extra) lg_mask_host_[(uint32_t)t >> 5] |= 1u << ((uint32_t)t & 31);
      write_nowait(nw_lgm_, lg_mask_, 0, lg_mask_host_.data(), (size_t)mwords * 4);
    }
    const uint32_t use_mask = ne ? 1u : 0u;
    cl_mem mk = ne ? lg_mask_ : lg_part_;  // (no mask: any buffer, not read)
    if (!k_lgmax_) k_lgmax_ = kernel("ops", "", "lg_max");
    if (!k_lgcmp_) k_lgcmp_ = kernel("ops", "", "lg_compact");
    if (!k_lghist_) k_lghist_ = kernel("ops", "", "lg_hist");
    const uint32_t ld = V, cap = kCompactCap;
    size_t gws[2] = {(size_t)G * 256, R}, lws[2] = {256, 1};
    set_args(k_lgmax_, 0, logits_, V, ld, chunk, lg_part_, lg_out_, lg_hist_, mk, use_mask);
    run("lg_max", k_lgmax_, 2, gws, lws);
    if (need) {  // (need 0: the cut is max - dmax, no histogram)
      set_args(k_lghist_, 0, logits_, V, ld, chunk, lg_part_, lg_hist_, mk, use_mask);
      run("lg_hist", k_lghist_, 2, gws, lws);
    }
    cl_mem ex = ne ? lg_extra_ : lg_part_;  // (no extra: any buffer, not read)
    set_args(k_lgcmp_, 0, logits_, V, ld, chunk, lg_part_, lg_hist_, need, dmax, ex, ne, lg_out_, R, cap);
    run("lg_compact", k_lgcmp_, 2, gws, lws);
    // the read: every row's header and extras, and the first `want` slots of every row
    const uint32_t want = std::min<uint32_t>(cap, std::max<uint32_t>(256, 2 * lg_last_count_ + 256));
    const size_t P0 = (size_t)R * 4 + (size_t)R * ne;
    lg_host_.resize(P0 + (size_t)R * cap * 2);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, lg_out_, CL_TRUE, 0, (P0 + (size_t)R * want * 2) * 4, lg_host_.data(), 0,
                                 nullptr, nullptr));
    uint32_t most = 0;
    for (uint32_t r = 0; r < R; ++r) most = std::max(most, std::min(lg_host_[(size_t)r * 4], cap));
    if (most > want)  // (a row with more candidates than read: the rest of the slots, once)
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, lg_out_, CL_TRUE, (P0 + (size_t)R * want * 2) * 4,
                                   (size_t)R * (most - want) * 2 * 4, lg_host_.data() + P0 + (size_t)R * want * 2, 0,
                                   nullptr, nullptr));
    lg_last_count_ = most;
    out.resize(R);
    for (uint32_t r = 0; r < R; ++r) {
      CompactRow& o = out[r];
      const uint32_t n = lg_host_[(size_t)r * 4];
      o.V = (int)V;
      std::memcpy(&o.cut, &lg_host_[(size_t)r * 4 + 1], 4);
      o.complete = lg_host_[(size_t)r * 4 + 2] == 0 && n <= cap;
      o.cand.clear();
      if (o.complete) {
        o.cand.reserve(n);
        for (uint32_t s = 0; s < n; ++s) {
          const uint32_t* p = &lg_host_[P0 + ((size_t)s * R + r) * 2];
          float v;
          std::memcpy(&v, p + 1, 4);
          o.cand.push_back({(int)p[0], v});
        }
        std::sort(o.cand.begin(), o.cand.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      }
      o.extra.resize(ne);
      for (uint32_t e = 0; e < ne; ++e) {
        o.extra[e].first = extra[e];
        std::memcpy(&o.extra[e].second, &lg_host_[(size_t)R * 4 + (size_t)r * ne + e], 4);
      }
    }
    compact_gen_ = logits_gen_;
  }
  // the last forward / verify left its rows deferred (defer_logits was set and its path has a deferred read)
  bool compact_pending() const { return deferred_ && logits_gen_ == deferred_gen_; }
  // row r of the head compact_logits() read, in full: false when a head has written logits_ since
  bool full_row(int r, std::vector<float>& dst) {
    if (logits_gen_ != compact_gen_ || r < 0 || (size_t)(r + 1) * hp.n_vocab * 4 > logits_->size) return false;
    dst.resize(hp.n_vocab);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, (size_t)r * hp.n_vocab * 4, (size_t)hp.n_vocab * 4,
                                 dst.data(), 0, nullptr, nullptr));
    return true;
  }

 private:
  static constexpr uint32_t kCompactCap = 16384;  // (candidates read at most per row: 128 KB; more: the full row)
  uint64_t logits_gen_ = 0, deferred_gen_ = 0, compact_gen_ = ~0ull;  // (heads written to logits_: linear() counts)
  bool deferred_ = false;
  cl_mem lg_part_ = nullptr, lg_out_ = nullptr, lg_extra_ = nullptr, lg_hist_ = nullptr, lg_mask_ = nullptr;
  cl_kernel k_lgmax_ = nullptr, k_lgcmp_ = nullptr, k_lghist_ = nullptr;
  NwStage nw_lgx_, nw_lgm_;
  std::vector<int> lg_extra_host_;
  std::vector<uint32_t> lg_mask_host_;
  std::vector<uint32_t> lg_host_;
  uint32_t lg_last_count_ = 0;
  // what forward() / verify() return: nothing when their head was deferred (the host's rows are an older step's: a
  // caller that reads them instead of compact_logits() fails on an empty vector rather than sampling a stale row)
  const std::vector<float>& host_rows(const std::vector<float>& v) const {
    static const std::vector<float> none;
    return compact_pending() ? none : v;
  }
  // a head's read site: false (no read) when the caller deferred it; the rows are then compact_logits()'s
  bool skip_logits_read() {
    if (!defer_logits) return false;
    deferred_ = true;
    deferred_gen_ = logits_gen_;
    return true;
  }
