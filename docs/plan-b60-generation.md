# The B-series' Qwen4 generation toward 99 % of bandwidth (2026-12-09)

Part of QUEUE.md's 99 % row. The baseline is Andr010's B60 profile on 2026.12.09.08 (#121, `bench-prof-gen-08.txt`):
- the model: Qwen4-35B-A3B GSQ-RCO IQ3_S, precise mode;
- the run: `--bench-pp 512 --n 128 --prof-gen`, so the attention sees ~512-640 keys;
- the result: tg128 55.17 tok/s, 17.43 ms of kernels a token, 0.69 ms idle; no spills printed.

The earlier baseline (12-07, at 4K depth on .07: 47.51 tok/s, 20.52 ms of kernels) had attention at 3.77 ms a token.
A competing Level Zero engine reports ~125 tok/s plain on a B70.

## Per token

Columns:
- ms: the run's kernel time divided by 128 (the share of the B60's bandwidth in brackets, where the profile gives it);
- MB: the bytes a call times the calls a token;
- floor: the MB at 451.4 GB/s, 99 % of the B60's 456.

| block | kernels | ms | MB | floor ms | gap ms |
|---|---|---|---|---|---|
| HC mixers | hc_up1 2.82 (54 %), hc_down1 2.40 (67 %) | 5.22 | 1,411 (f32) | 3.13 | 2.1 |
| MoE | moe_gateup 1.78 (33 %), moe_down 1.22 (26 %), the f32 router 0.53, router_sh 0.47, down_sh 0.24, moe_route / moe_quant / moe_combine / swiglu_quant 0.49 | 4.73 | ~665 | 1.47 | 3.3 |
| attention, 10 layers at ~512 keys | attention 1.34 (10 launches of 133 us, 13.5 GB/s), attn_prep 0.25, qsa_ix / qsa / combine / gate 0.17 | 1.76 | < 20 | < 0.05 | 1.7 |
| dense GEMVs | gemm_qkvz 1.70 (64 %), lm_head 1.39 (67 %), ssm_out 0.80 (51 %), gemm_q 0.40, gemm_ab 0.40, gemm_o 0.26 | 4.95 | ~1,316 | 2.92 | 2.0 |
| DeltaNet and the rest | gdn_recur 0.32 (87 %), gdn_conv, gated_norm_quant, ple, lg | ~0.77 | ~130 | 0.29 | 0.5 |
| total | | 17.43 | ~3,560 | 7.9 (~127 tok/s) | 9.5 |

The f32 HC mixers are this file's single largest block of bytes: ~1.4 GB of the 3.56 GB a token, 5.2 ms (160 mixers in
f32, 2 in BF16). The engine stores a mixer in Q8 only where the file's own Q8_0 / Q6_K comes back bit for bit
(`engine_load.h` hc_mixer_weight). As Q8_0 they would be 0.37 GB, and the floor 5.6 ms (~178 tok/s): step 3b.

The attention's 1.34 ms at only ~512 keys is the occupancy problem at shallow depth too: each layer's decode attention
runs a few work-groups for 133 us, far from any byte floor. Step 1 is measured at this depth as well as at 4K and 32K.

A token takes ~1,000 launches. The small kernels between the products take 3-15 us each, ~1.7 ms a token together.

## The order (the Researcher, 2026-12-09)

1. **Attention at depth: one decode-attention launch per layer.** Each layer now runs 7 launches, each too small for
   the card. The plan:
   - after qsa_select, one launch split over the selected keys;
   - attn_prep and attn_gate_quant in its prologue and epilogue;
   - qsa_score and qsa_ix inside qsa_select;
   - QSA stays at its trained 2,048 keys.

   Measured at ~512 keys, 4K and 32K, A B B A, in both modes, on the B60, the 140T and the laptop. Expected: ~1 ms a token
   instead of 3.6 at 4K, and ~0.5 ms instead of 1.76 at ~512 keys.
2. **MoE: every expert's rows in one launch, spread by the GPU's thread count.** moe_down gets swiglu_quant in its
   prologue and moe_combine in its epilogue. Each expert's sums keep their order (bit for bit where it can). The
   router as Q8 rows only with KL checked in both modes. Expected: ~2 ms a token instead of 4.6.
3. **(b) f32 HC mixers stored as Q8_0 where they don't come back exact: measured, not taken (2026-12-11, below).**
   Fast mode already loads every mixer as Q8_0 (`engine_load.h` `load_hc_down` / `hc_mixer_weight` keep f32 / BF16
   rows only in precise mode), so only a precise-mode opt-in was left.

For each step:
- the launch budget must not go OVER;
- the before-after row gives the plan's expected ms next to the measured ms.

## Facts for the measurements

- **With `ARC_XCPU` on (the default on B-series cards when a MoE model streams its experts), the logits depend on the
  expert cache's state.** The CPU computes the experts the GPU's cache misses, in sums of other blocks and order than
  the GPU's: KL-checked, not bit for bit, by design (`zero/cpu/engine_xcpu.h`). Which experts miss depends on what the
  cache holds, so the same command can hash differently from run to run. catduckgnaf's Pro B50 (#124, Qwen4): of 7
  reruns of one setting, the first after other work differed; with `ARC_XCPU=0` all 7 were the same. A bit-for-bit
  check on such a model runs with `ARC_XCPU=0`; `bench/gpu_sweep` does so for its logits checks since 2026-12-10.

## Dropped or set aside

- **Step 3b, precise mode's mixers requantized to Q8_0 (`ARC_HC_Q8REQ=1`, built, not merged): parked.**
  - The setting changes nothing on the laptop's HC models: the Qwen4 35B UD-IQ4_XS mixers are already exact Q8
    (82 Q8_0, 80 Q8 with Q6_K's scales), and Flash Next's are BF16. The 160 f32 mixers are in the GSQ-RCO file.
  - So the measurement is a **proxy, not the GSQ answer**: on the UD file, the 80 Q6_K up projections requantized to
    Q8_0 per 32 (half the mixers; the down projections stayed exact), precise mode, 480 positions against the f32
    reference. KL mean (max), the same top token without near-ties:

    | Text | Prompt, as now | Prompt, requantized | Token by token, as now | Token by token, requantized |
    |---|---|---|---|---|
    | Prose | 0.00350 (0.191), 99.8 % | 0.01526 (0.492), 96.8 % | 0.00367 (0.129), 99.1 % | 0.01578 (0.540), 96.3 % |
    | USAGE.md | 0.00560 (0.130), 97.8 % | 0.01124 (0.311), 97.6 % | 0.00293 (0.091), 98.1 % | 0.01139 (0.300), 97.6 % |
    | Code | 0.00524 (0.455), 98.9 % | 0.02186 (1.251), 96.0 % | 0.00458 (0.127), 98.9 % | 0.02263 (1.298), 95.1 % |

  - Half the mixers, requantized, take precise mode from 0.003-0.006 to 0.011-0.023 and 95-97 % of the same top
    token: over 0.015 on prose and code. The residual stream goes through the mixers in every layer. The GSQ file
    would requantize all 160 of them, so expect worse, about fast mode's accuracy (0.0185 / 0.0189 on the 12-08
    sets), and fast mode already has the Q8_0 mixers and its other savings.

- **ARC_HC_UPQ=0 as the B-series default (3a): dropped.** Andr010's A B B A showed it as a wash on the wall clock:
  plain steps 18.19 / 18.31 ms fused against 18.49 / 17.92 separate.
- **The fused hc_up1 (-DHC_UPQ) at 54 % of bandwidth against the separate form's 68 %: not a gap.** The ~7.7 us a
  launch it adds are fences and barriers, not bytes (docs/lessons-intel-arc-igpu.md, Measurement). The profile
  serializes the kernels, so it shows that cost, but it hides the launch the separate form adds; plain steps show
  both.
- **An idea, not built: -DHC_UPQ_SGA.** Each sub-group would count itself in (256 a superblock) after its own release
  fence, instead of the work-group barriers. The last sub-group to arrive would quantize the superblock's rows. Bit
  for bit; it would need a B60 A B B A to show a gain.
