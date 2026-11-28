---
created: 2026-11-28T05:40:00Z
branch: feat/v60-l8-wp23-lora-trainer
author: Larry Klosowski + Claude Opus 5.5
status: proposed
wp: L8-WP23 (AR-E11.2, RT-4)
planset: citrate-federation .agentile/planset/2026-11-07-v060, lanes/L8_TRAIN_TOGETHER.md
---

# ADR-L8-WP23: the pinned LoRA trainer (spike result and decision)

## Context

Train together needs a LoRA trainer bundled with the device worker. The worker runs it
through the `CITRATE_LORA_*` contract (`training-worker/src/fl/trainer.rs`) and checks that
the trained adapter has the start adapter's tensors (`runner.rs`). The bar, from the WP's
Gherkin: the bundled trainer writes a GGUF LoRA with the start adapter's tensors, within the
lease hours, on a 16 GB Apple silicon Mac and on a Linux x86 machine, with no network.

The round's base model is **Gemma 4 E4B** (`gemma-4-E4B-it-Q4_0.gguf`, the model core ships
and the FL fixtures name). Its published header (ggml-org/gemma-4-E4B-it-GGUF, Q4_0 file
sha256 `a555b900214b477d8880e7832e0b8925e139b0159640036b09fe472b6f2097f2`, 4,590,807,392 bytes), read for this ADR:

| Fact | Value |
|---|---|
| Parameters | 7.463 B (`general.size_label` 7.5B) |
| Tensor types | 343 Q4_0, 1 Q8_0 (`token_embd`), 1 BF16 (`per_layer_model_proj`), 321 F32 norms |
| Blocks | 42; `embedding_length` 2560, `feed_forward_length` 10240, 8 heads, 2 KV heads |
| Per-layer embeddings | `per_layer_token_embd.weight` [10752, 262144] (2.82 B parameters), `per_layer_model_proj`, and `inp_gate` [2560, 256] / `proj` [256, 2560] in every block |
| Shared KV | `attention.shared_kv_layers` 18: `attn_k` / `attn_v` exist in 24 of 42 blocks |
| Heads | sliding-window layers 256-dim keys and values, global layers 512-dim, window 512 |
| Vocabulary | 262,144 tokens, tied output, final logit softcap 30 |

## The spike: two candidates

### A. llama.cpp `llama-finetune` at b10909

The tag core pins for `llama-server` (`release/components.json`, rev `a2878d30`, 2026-09-11).
Read from source at that rev:

- **No LoRA training.** `llama_context::opt_init` (`src/llama-context.cpp:3407-3452`) marks
  only the base model's own tensors as trainable. Adapter tensors loaded with `--lora` are
  never parameters. `examples/training/finetune.cpp` saves the whole model
  (`llama_model_save_to_file`), not an adapter. The old LoRA `finetune` example was removed
  upstream in #8669, and upstream master at `8e23278c` (2026-11-27) still has no LoRA training.
- **FP32 only.** The example's README: "technically functional (for FP32 models and limited
  hardware setups)", "LLaMA 3.2 1b seems to work with 24 GB of memory". The K and V caches are
  forced to F32 (no F16 `OUT_PROD`).
- **Memory for E4B**, full FP32 fine-tune with AdamW: weights 29.9 GB, gradients 29.9 GB,
  moments 59.7 GB, so 119.4 GB before activations.
- **Licence**: MIT. **Supply chain**: already in the app bundle, no new risk.
- **Time**: not measured; there is no LoRA path to time.

Result: does not meet the bar on any platform. Rejected.

### B. candle (huggingface/candle)

This repo already builds candle-core and candle-nn 0.8 behind `candle-gpu`. The latest
release is 0.11.0. Read from source at 0.11.0:

- **Gemma 4 E4B does not run.** `candle-transformers/src/models/gemma4` (added 2026-04-02,
  `097655a2`) has no per-layer embeddings and no shared KV layers (no `per_layer`, `inp_gate`
  or `shared_kv` anywhere in it), which E4B needs, and there is no GGUF (quantized) Gemma 4
  model. It loads safetensors only.
- **No backward through quantized weights.** `QMatMul::forward` on a quantized tensor is
  `apply_op1_no_bwd` (`candle-core/src/quantized/mod.rs:1313`). With the base kept in Q4_0, no
  gradient reaches a LoRA tensor below the first frozen layer.
- **Dequantizing does not fit**: the base in BF16 is 15.05 GB (the published BF16 GGUF is
  15,053,092,064 bytes), in F32 29.9 GB. Either is over a 16 GB Mac before activations.
- **Licence**: MIT or Apache-2.0. **Supply chain**: Hugging Face, active (last commit
  2026-11-26), already in the tree at 0.8; 0.11 adds `gemm`, `half`, `safetensors` updates, and
  `metal` / `objc2` on Apple.
- **Time**: not measured; E4B cannot be run forward.

Result: does not meet the bar as released, on either platform.

## Decision

1. **Neither candidate is pinned as is.** Per the WP's risk clause, Train together says
   "This computer can't train this round's model yet" from a probe, never a fake control, on
   every platform, until an engine meets the bar.
2. **This WP ships that probe and the trainer's contract**, as the `lora-trainer` crate
   (`citrate-lora-trainer`):
   - the `CITRATE_LORA_*` contract, read strictly, refusing any `CITRATE_TRAINING_*` variable;
   - the GGUF LoRA adapter reader and writer, moved from `training-worker` so the worker and
     the trainer check adapters with one reader;
   - `--probe`: one JSON report from the two headers (the layout llama.cpp's adapter loader
     accepts, then the engine verdict). This build has no engine, so the verdict is always
     "can't train yet" with the architecture named. A training run exits 3 with that reason
     and writes no adapter; the worker declines the job.
   - a dependency allowlist (`trainer_links_no_network_crate`): the trainer links nothing that
     can reach the network.
3. **The engine is built on candle**, not llama.cpp. The gaps are Rust code this repo can own
   and test (a backward for quantized matmul, the E4B text model, a tokenizer), while the
   llama.cpp path needs LoRA parameters added to ggml-opt in a C++ fork. The design:
   - the base stays in its GGUF types in memory (4.59 GB as shipped);
   - a quantized matmul with a backward for its input only (`dx = dy * W`, one block
     dequantized at a time), since the base is frozen;
   - LoRA A and B in F32 with AdamW, seeded from the round id;
   - layer-input checkpointing and a chunked loss over the 262k vocabulary.

   Estimates for E4B on that design (to be replaced by measurements in WP23c):

   | Item | Estimate |
   |---|---|
   | Base weights | 4.59 GB |
   | Rank-16 LoRA on q, k, v, o (8.55 M values), with gradients and moments | 0.14 GB |
   | Layer inputs kept for recompute, 1024 tokens | 0.44 GB |
   | Logits for 1024 tokens if not chunked | 1.07 GB (chunked: a fraction) |
   | Total, before allocator overhead | about 6.5 GB, under 16 GB |
   | Compute | about 9.1 GFLOP per token forward (4.53 B matmul parameters), about 4x that per trained token with recompute |

   **The time bar is the risk.** At 36 GFLOP per trained token, 300k tokens (500 rows of 600
   tokens) is about 11 PFLOP: hours on Apple silicon, longer on an 8-core x86 CPU. The probe
   gains a time check from measured throughput, and declines a round it cannot finish in the
   lease, with the reason.

## Consequences and the split

The engine is well over the 400-line limit for one WP (09 section 9), so it is split. The lane
leader re-plans these; none starts without that:

| WP | Scope | Tests it brings from the WP23 list |
|---|---|---|
| WP23a (this PR) | ADR, contract, probe, shared GGUF reader, dependency allowlist | contract and probe tests; `no_socket_opened` by construction |
| WP23b | quantized matmul backward, LoRA linear, AdamW on candle `=0.11.0` (supply-chain review), finite-difference gradient checks | `deterministic_with_round_seed`, `respects_timeout` |
| WP23c | Gemma 4 E4B text forward from GGUF (per-layer embeddings, shared KV, two head sizes, softcap), logits checked against `llama-server` b10909 on fixed prompts; memory and time measured on a 16 GB Apple silicon Mac and Linux x86 | the platform numbers for an ADR follow-up |
| WP23d | tokenizer from the GGUF vocabulary and merges, the Gemma 4 chat template for `citrate-fl-sft-v1` rows (vectors shared with core), the `Trainable` verdict | `output_layout_equals_start_adapter` end to end, `no_socket_opened` under the `fl-trainer` sandbox (L2) |

Until WP23d merges, WP24 bundles a trainer that only probes, and WP19 records "can't train
yet" on both machines. That is the honest state, and nothing downstream claims more.

## Open questions (for the lane leader, then the owner)

1. If measured throughput puts a 500-row round past the lease on an 8-core x86 machine,
   should Linux x86 rounds use a smaller base (for example Gemma 4 E2B) or a lower row cap,
   rather than the platform staying off?
2. Should a later llama.cpp with LoRA training (if upstream adds one) be re-spiked, given
   that the inference runtime already ships it?

## Sources

- llama.cpp `a2878d30`: `examples/training/README.md`, `examples/training/finetune.cpp`,
  `src/llama-context.cpp` (`opt_init`), `src/llama-adapter.cpp` (adapter shape checks).
- candle `0.11.0`: `candle-transformers/src/models/gemma4/`, `candle-core/src/quantized/mod.rs`.
- Gemma 4 E4B header: `ggml-org/gemma-4-E4B-it-GGUF`, `gemma-4-E4B-it-Q4_0.gguf` (first 24 MiB
  read), file list via the Hugging Face API.
