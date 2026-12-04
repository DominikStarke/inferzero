# Design: Qwen4-35B-A3B, on the shared layer, before the 27B pilot

Written 2026-12-04, the day the model came out, before any code. The user, the same day: "qwen4 is here! the 35B: do
research on it, prepare for implementation; make it before 27B; make sure to implement on shared design".

Sources (read 2026-12-04):
- the official card [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and its `config.json`;
- Hugging Face's launch post (huggingface.co/blog/qwen4);
- the metadata and tensor list of ggml-org's `Qwen4-35B-A3B-Q4_K_M.gguf` (Hugging Face's file viewer);
- unsloth's file list;
- llama.cpp master, `src/models/qwen4exp.cpp` (its first ~40K of 72K characters), `conversion/qwen4exp.py` and
  `src/llama-vocab.cpp`, after commit 74e7f446 "model: qwen4 (#33626)" (2026-12-03).

The tail of `qwen4exp.cpp` (its attention, DeltaNet, PLE, MoE and QSA builders) was not read yet; step 0 reads it
before the loader is written.

## 1. What it is: Flash Next's architecture at the 35B's size

Qwen3.8 Flash Next was Qwen's preview of this design. Its GGUF architecture is `qwen4exp`, and Qwen4's is too: the
same blocks, the same hyper-connections, PLE, QSA and MTP. inferzero runs Flash Next since 2026-10-24
([flash-next-spec.md](flash-next-spec.md)), so every block kind Qwen4 needs exists in the engine. The model's shapes
are those of the Qwen3.6 35B-A3B, which inferzero also runs.

| | Qwen4-35B-A3B (GGUF metadata) | Flash Next | Qwen3.6 35B-A3B |
|---|---|---|---|
| layers | 40: 3 DeltaNet then 1 attention, 10 times | 48, the same pattern | 40, the same pattern |
| n_embd | 2048; 4 hyper-connection streams (8192), low rank 256 | 2560; 4 streams, rank 320 | 2048, one residual |
| attention | 16 q heads, 2 kv heads, head 256, q + gate per head in `attn_q` [2048, 8192], IMRoPE [11, 11, 10, 0] on 64 dims, base 1e7 | 24 q heads, otherwise the same | 16 / 2 / 256 |
| QSA | every attention layer: indexer 4 heads x 128, top_k 2048, blocks of 4 | the same | none |
| DeltaNet | 16 k heads, 32 v heads, head 128, inner 4096, conv 4, **sigmoid** output gate | 48 v heads, sigmoid | 32 v heads, silu gate |
| MoE | 256 experts, 8 used, expert FFN 512, shared expert 512 with a sigmoid gate | 512, 10 used, 640 | 256, 8 used, 512 |
| PLE | layer 1; 2- and 3-grams, 8 heads each = 16 heads x **128** = 2048; table [128, 160,003,584] | layer 1, 16 x 160 | none |
| MTP | one layer (full attention), a separate `mtp-*.gguf` | the same | built in (nextn) |
| vision | Qwen3-VL encoder: 27 layers of 1152, output 2048, in `mmproj-*.gguf` (BF16 / F16 / F32) | output 2560 | output 2048 |
| context | 1,048,576 | | 262,144 |
| tokenizer | vocab 248,320, pre `qwen4`, eos 248046, pad 248044 | pre `qwen35` | pre `qwen35` |

Parameters: 35B in the model plus a 20B PLE table and the 2B MTP layer; about 3B active a token. The PLE table is
read 16 rows a token, as Flash Next's is: from the SSD, on the CPU.

### What differs from Flash Next in the file (the loader's work)

1. **Fused tensors.** llama.cpp's converter now writes:
   - `attn_qkv_gate` [2048, 12288] = q | k | v | z, rows concatenated (not interleaved per head);
   - `ssm_beta_alpha` [2048, 64] = beta | alpha, 32 rows each;
   - `hc_attn_down_inject` / `hc_ffn_down_inject` [8192, 260] = the 256 low-rank rows, then the 4 inject rows.

   llama.cpp loads either form (`create_merged`: the fused name, else the pair). Our loader already stacks q | k | v | z
   and down | inject into one buffer, so the fused tensors are the same rows already in place. Our alpha / beta stack
   is alpha first: the fused one is beta first, so its two halves swap. The V rows are in the converter's tiled order
   (`_LinearAttentionVReorderBase`), as in the Qwen3.5 / 3.6 files.
2. **The PLE table's head size** comes from `embedding_length_per_layer_input` (128 here, 160 for Flash Next), and its
   type varies:
   - ggml-org: Q5_0;
   - unsloth: IQ4_NL, in the file's second part, with BF16, Q5_1 and Q8_0 versions of that part in its `engram/` folder.

   `ple_key` / `ple_value` are Q4_K (Flash Next: BF16), `ple_conv1d` is BF16 (Flash Next: F16), and the router
   `ffn_gate_inp` is F32 (Flash Next: BF16).
3. **The pre-tokenizer** `qwen4` = Qwen3.5's regex with `ignore_merges` (a word that is a token as a whole is that
   token). `src/tokenizer.h` has `ignore_merges_` already, for Inkling.
4. **The chat template:**
   - the system turn always opens with "Reasoning effort is set to {xhigh | high | low | off}." (default high);
   - `<think>` always opens the assistant turn (closed at once when the effort is off);
   - `preserve_thinking` is on by default, so earlier turns keep their reasoning;
   - tool calls use the XML form (`<tool_call><function=...><parameter=...>`).
5. **Its identity.** Today every `qwen4exp` file is taken for Flash Next (`server_catalog.h` `flashnext`, its
   `--fast` / precise modes, its context and chunk defaults, `runz`'s label). Qwen4 needs its own flag, set from the
   shapes (40 layers of 2048; fine-tunes keep them), not from a name a fine-tune may change.

### What llama.cpp's graph says about the blocks (read so far)

- The DeltaNet output gate is sigmoid, as Flash Next's.
- The hyper-connection mix: one product of `down_inject`, scaled by 1/4, then split. silu(lo), then `up`; inject
  through 2 · sigmoid in the combine. These are Flash Next's formulas.
- PLE is allowed on one linear-attention layer only; its head size and head count come from the hyperparameters.
- QSA: one compress ratio for every QSA layer, top_k a multiple of the pool, the incomplete tail always kept.
- MTP: `eh_proj` takes [embedding norm | hidden norm], as Flash Next's head.

## 2. How it is built: the shared layer's pilot, with its own bit-for-bit baseline

The plan of 2026-11-30 made the 27B the pilot of Phase 2, because the 27B could be proven bit for bit on the simplest
chain before a new model, checked by KL only, used the layer. The user's order now puts Qwen4 first, on the shared
design. The same safety is kept this way:

- **Step 0 runs Qwen4 on today's code** through Flash Next's path. This is mostly code the shared design needs anyway:
  the loader, the tokenizer, the template, the catalog and the f32 reference. Its logits are checked against the f32
  reference (KL ≤ 0.015 over hundreds of positions) and its greedy text against llama.cpp. The golden hashes it
  records are the **bit-for-bit baseline** for every later step. **Step 0 is a reference only** (the user,
  2026-12-04): it is never released for Qwen4. Users get the model once every part runs on the shared layer.
- **Phase 2 is then built with Qwen4 as the pilot.** Each part moves Qwen4 onto the shared layer and must give step
  0's logits bit for bit, so a new model gets the same proof the 27B would have given.
- **The 27B follows as the second model on the parts**, bit for bit against its own golden, and the plan continues as
  written: item 7, Spark-X, Flash Next and the rest. Flash Next's turn becomes small, since Qwen4 brings its blocks.

What the pilot brings into the shared layer, in Phase 2's order (design-shared-gemm.md; design-model-parity.md
section 2):

1. **The catalog, the planner, the budgets and the route table**: every Qwen4 product as a `GemmOp`.
2. **The dense tile and GEMV strategies**:
   - the attention and DeltaNet projections;
   - the hyper-connection products (f32 / BF16 today, `hc_gemm_f32`);
   - the PLE key and value;
   - the head.
3. **ExpertTiles for its MoE** (256 x 512, Q4_K / Q6_K / IQ types). This part was item 7's (Inkling + the 35B's
   experts); it moves forward because the pilot is a mixture-of-experts model. The 35B shares the expert shape, so it
   is the second model through it.
4. **The submission layer with replay** for every model, as the plan requires. Qwen4's done condition: 0 fallbacks
   on the B-series.
5. **The DeltaNet chain and the attention on the shared tile functions**, QSA's indexer included.
6. **The hyper-connection mixer and PLE as blocks** with the parity contract:
   - the state description: the KV of 10 layers, QSA's pooled keys, DeltaNet's state and conv tails, PLE's conv state;
   - the split rules: tensor parallel as Flash Next's, and the layer split, new for this family;
   - drafting: MTP and copy drafting;
   - sessions.

Every step: bit for bit against step 0, the launch budget (a Qwen4 row added at step 0), gemm_check, no new spills
(the fixed `kernel_isa`, with `-DriverIgc` for Windows), and the iGPU path unchanged.

## 3. Step 0 in detail (one Developer branch: `feat/qwen4`)

1. **Read the rest of llama.cpp's `qwen4exp.cpp`**: build_layer_attn, build_layer_attn_linear, build_ple (the conv's
   dilation and the n-gram EOS reset), the MoE call (softmax, top-k renorm), QSA's own-block rule. Note each
   difference from flash-next-spec.md in this file.
2. **Loader** (`engine_load.h`, `engine_flashnext.h`):
   - the fused names with the pair as fallback; beta | alpha swapped into our order;
   - PLE head size from the metadata; CPU row decode for Q5_0, Q5_1, IQ4_NL, Q8_0 and BF16 tables;
   - Q4_K PLE projections, the F32 router, the BF16 conv;
   - split GGUF (unsloth's two parts; Flash Next's path has it).
3. **`hp.qwen4`** from the shapes, and each Flash Next-only default checked: `--fast` / precise, `fn_ab32`, the HC
   F32 modes, chunk, context and the catalog's applies words. Qwen4's default must hold KL ≤ 0.015.
4. **Tokenizer:** pre `qwen4` → Qwen3.5's regex + `ignore_merges`, checked token for token against llama.cpp on a
   mixed text (code, CJK, combining marks).
5. **Server:** the Qwen4 template with the reasoning effort mapped from `reasoning_effort` / `--think-budget`, and
   `preserve_thinking`; the tool-call parser (XML form); a catalog entry for Windows and Linux, hidden until the
   shared-layer version is done (step 0 is not released).
6. **Vision:** the Qwen3-VL encoder from a BF16 / F16 / F32 mmproj with output 2048; image rows take the PLE token
   248056 as Flash Next's do.
7. **MTP:** the `mtp-*.gguf` sidecar through Flash Next's path (`engine.h` ~592).
8. **f32 reference** (`tools/ref_forward.cpp` qwen4exp_layers): Qwen4's shapes and names. Then KL ≤ 0.015 and the
   same top token ≥ 98 % (reference near-ties apart) token by token over hundreds of positions, reporting the max.
   Greedy text equal to a llama.cpp build at or after 74e7f446 (the local builds in `C:\Users\rizag\llama-builds` are
   older: a new one is needed).
9. **Golden hashes, the launch budget row, gemm_check's shapes;** `--slots-check`, `--snap-test`; the kit's model
   list.
10. **Docs:** the CHANGELOG and a before-after row with the KL. models.md, USAGE.md and CONTRIBUTING 3.2's table
    row wait for the shared-layer version, the one users get.

Not in step 0: the layer split for this family (Phase 2's contract), and speed work. Generation speed should land
near the 35B's, less the hyper-connection mixers' cost, plus 16 SSD row reads a token for PLE.

## 4. What the laptop needs

The model must run from C: (D: hangs under random access). The files in use (the user, 2026-12-04): unsloth
UD-IQ4_XS with the MTP Q8_0 and the mmproj BF16, downloaded with `scripts\hf-get.ps1` after the Flash Next package and
three expert files were deleted to make room. ggml-org's Q4_K_M can follow, with the user's OK. The sizes:

| File set | Model | PLE table | All |
|---|---|---|---|
| unsloth UD-IQ3_XXS | 17.2 GB | 11.5 GB (IQ4_NL) | 28.7 GB |
| unsloth UD-IQ4_XS | 20.5 GB | 11.5 GB | 32.0 GB |
| unsloth UD-Q4_K_M | 23.7 GB | 11.5 GB | 35.2 GB |
| ggml-org Q4_K_M | 36.0 GB in one file (PLE Q5_0 14.1 GB) | | 36.0 GB |

Plus the MTP sidecar (Q4_K_M 1.3 GB, Q8_0 2.0 GB) and the mmproj (BF16 0.9 GB). Two file sets are worth having: one
of unsloth's (the split form, IQ4_NL PLE) and ggml-org's (the single file, Q5_0 PLE), so both loader forms are tested.

## 5. Decided (the user, 2026-12-04)

- Qwen4 is Phase 2's pilot, before the 27B, on the shared design.
- Step 0 runs it through Flash Next's path as the **reference only**: the bit-for-bit baseline for the parts that
  follow. Every part then moves onto the shared layer, and the old path is never released for Qwen4.
- The files: section 4. Progress is posted on GitHub #135.
