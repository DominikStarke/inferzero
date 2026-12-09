# The B-series' Qwen4 generation toward 99 % of bandwidth (2026-12-09)

Part of QUEUE.md's 99 % row. The starting point is Andr010's B60 profile (#121 comment 7474714380, 12-07):
- the model: Qwen4-35B-A3B GSQ-RCO IQ3_S, precise mode;
- the driver: 26.40 on Linux;
- the run: `--bench-pp 4096 --n 128 --prof-gen`;
- the result: tg128 47.51 tok/s, 21.05 ms a step with 20.52 ms of kernels.

On .08 the same card runs ~55 tok/s (18.2 ms a step). A competing Level Zero engine reports ~125 tok/s plain on a
B70.

## Per token

Columns:
- ms: the run's kernel time divided by 128;
- MB: the bytes a call times the calls a token;
- floor: the MB at 451.4 GB/s, 99 % of the B60's 456.

| block | kernels | ms | MB | floor ms | gap ms |
|---|---|---|---|---|---|
| HC mixers | hc_up1, hc_down1, hc_combine | 6.39 (.08: ~5.4) | 1,411 (f32) | 3.13 | 3.3 (.08: ~2.3) |
| MoE | moe_gateup, moe_down, gemm_router, router_sh, down_sh, moe_route, moe_quant, moe_combine, swiglu_quant | 4.62 | ~665 | 1.47 | 3.15 |
| attention, 10 layers at 4K | attention, qsa_select, qsa_score, qsa, qsa_ix, attn_prep, attn_combine, attn_gate_quant, gemm_k / v | 3.77 | ~40-80 | ~0.15 | 3.6 |
| dense GEMVs | gemm_qkvz, lm_head, ssm_out, gemm_q, gemm_o, gemm_ab | 5.02 | ~1,316 | 2.92 | 2.1 |
| DeltaNet and the rest | gdn_recur, gdn_conv, gated_norm_quant, ple, lg | 0.62 | ~130 | 0.29 | 0.33 |
| total | | 20.4 | ~3,560 | 7.9 (~127 tok/s) | 12.5 |

This GGUF stores its HC mixers in f32: 1.41 GB of the 3.56 GB a token. The engine stores a mixer in Q8 only where
the file's own Q8_0 / Q6_K comes back bit for bit (`engine_load.h` hc_mixer_weight). As Q8_0 they would be 0.37 GB,
and the floor 5.6 ms (~178 tok/s).

A token takes ~1,000 launches. The small kernels between the products take 3-15 us each, ~1.7 ms a token together.

## The order (the Researcher, 2026-12-09)

1. **Attention at depth: one decode-attention launch per layer.** Each layer now runs 7 launches, each too small for
   the card. The plan:
   - after qsa_select, one launch split over the selected keys;
   - attn_prep and attn_gate_quant in its prologue and epilogue;
   - qsa_score and qsa_ix inside qsa_select;
   - QSA stays at its trained 2,048 keys.

   Measured at 4K and 32K, A B B A, in both modes, on the B60, the 140T and the laptop. Expected: ~1 ms a token
   instead of 3.6.
2. **MoE: every expert's rows in one launch, spread by the GPU's thread count.** moe_down gets swiglu_quant in its
   prologue and moe_combine in its epilogue. Each expert's sums keep their order (bit for bit where it can). The
   router as Q8 rows only with KL checked in both modes. Expected: ~2 ms a token instead of 4.6.
3. **(b) f32 HC mixers stored as Q8_0 where they don't come back exact.** Opt-in in precise mode whatever the KL
   says. In fast mode, the default if its KL passes on the GSQ-RCO file: ~0.05, the same top token >= 98 % without
   near-ties. The before-after row states the bytes saved (1.04 GB of weights a token).

For each step:
- the launch budget must not go OVER;
- the before-after row gives the plan's expected ms next to the measured ms.

## Dropped or set aside

- **ARC_HC_UPQ=0 as the B-series default (3a): dropped.** Andr010's A B B A showed it as a wash on the wall clock:
  plain steps 18.19 / 18.31 ms fused against 18.49 / 17.92 separate.
- **The fused hc_up1 (-DHC_UPQ) at 54 % of bandwidth against the separate form's 68 %: not a gap.** The ~7.7 us a
  launch it adds are fences and barriers, not bytes (docs/lessons-intel-arc-igpu.md, Measurement). The profile
  serializes the kernels, so it shows that cost, but it hides the launch the separate form adds; plain steps show
  both.
- **An idea, not built: -DHC_UPQ_SGA.** Each sub-group would count itself in (256 a superblock) after its own release
  fence, instead of the work-group barriers. The last sub-group to arrive would quantize the superblock's rows. Bit
  for bit; it would need a B60 A B B A to show a gain.
