---
created: 2026-11-29T16:50:00Z
branch: feat/v60-l8-wp23b-trainer-replan
author: Larry Klosowski + Claude Opus 5.5 (L8 lane leader)
status: proposed
wp: L8-WP23b, WP23c, WP23d (AR-E11.2, RT-4)
amends: .agentile/adrs/ADR-L8-WP23-lora-trainer.md (Decision 3 "The engine is built on candle" and its design notes; section "Consequences and the split")
---

# ADR-L8-WP23 addendum 1: the engine re-plan

The WP23 ADR left the engine split (WP23b, WP23c, WP23d) for the lane leader to re-plan before
any of it started. This addendum is that re-plan. The spike, the verdict ("neither candidate is
pinned as is") and the probe-first rule stand unchanged. This addendum replaces Decision 3 (the
engine is built on candle) with point 1 below, and the split table with the one below. It is
`proposed`, like the ADR it amends, until the lane's G8 review accepts both.

## What changes

1. **A reference engine in the crate comes first; candle comes later, and only as an
   accelerator.** The ADR chose candle. Reading the gaps again, candle would carry very little of
   the work: its quantized matmul has no backward (we write that op either way), its Gemma 4
   model cannot run E4B (we write that model either way), and the ops it would differentiate for
   us (RMSNorm, softmax, GeGLU, softcap) are a few lines each with a known backward. What candle
   adds is fast kernels (Metal, SIMD gemm) and a large dependency tree (`gemm`, `ug`, `zip`,
   `rand 0.9`, `metal` / `objc2` on Apple). So:
   - WP23b and WP23c write the engine as plain Rust over `f32` in `lora-trainer/src/engine/`,
     with a fixed reduction order. It is the reference: every op has a finite-difference
     gradient check, and results are bit-identical run to run on one machine
     (`deterministic_with_round_seed` holds by construction, not by seeding a library).
   - The trainer's dependency allowlist (`trainer_links_no_network_crate`) does not change in
     WP23b or WP23c.
   - An accelerated backend (candle, or `gemm` alone) is a separate WP (WP23e below), behind the
     same kernel interface, checked against the reference on every op, and it enters only when
     the measured time on a platform misses the lease bar. Its version (the `=0.8.4` already in
     the lock, or `=0.11.0`) and its supply-chain review are decided there, with numbers.
2. **The base model is read from its GGUF blocks, one row at a time.** The engine dequantizes a
   row of a frozen weight (Q4_0, Q8_0, F16, BF16, F32 for E4B's tensor types) when it needs it
   and never keeps a dequantized matrix (the ADR's design said one block at a time; a row is the
   unit the matmul loops use). Dequantization then adds no more than one row per op to the
   4.59 GB base-weight estimate, to be measured in WP23c2.
3. **The slices are smaller.** Each is one PR of about 400 lines or less excluding tests (09
   section 9), red tests first.

## The slices

| WP | Scope | Tests |
|---|---|---|
| WP23b1 | GGML block dequantization (Q4_0, Q8_0, F16, BF16, F32) with hand-computed vectors; a frozen base weight read by row; the LoRA linear forward and its backward (input, A, B), base frozen | dequant vectors, bounds refusals, finite-difference checks for `dx`, `dA`, `dB`, `lora_b_zero_is_base_only` |
| WP23b2 | AdamW over the LoRA tensors; start adapter values as the init, seeded noise only where the round asks for it; a step deadline | `deterministic_with_round_seed`, `respects_timeout`, AdamW against a worked example |
| WP23c1 | E4B block ops with backward: RMSNorm, attention with sliding and global heads and shared KV, GeGLU, per-layer embedding input, final softcap and a chunked cross-entropy | finite-difference checks on a tiny synthetic E4B-shaped config |
| WP23c2 | E4B forward from the real GGUF; logits against `llama-server` b10909 on fixed prompts; memory and time on Linux x86 (build host 2) | logits parity within a stated tolerance; numbers recorded in addendum 2 |
| WP23d1 | Tokenizer from the GGUF vocabulary and merges, vectors shared with core | token vectors equal core's |
| WP23d2 | The Gemma 4 chat template for `citrate-fl-sft-v1` rows, the training loop, the adapter written through `gguf::encode_f32`, the `Trainable` verdict with a time check from measured throughput | `output_layout_equals_start_adapter` end to end; `no_socket_opened` under the `fl-trainer` sandbox (L2) |
| WP23e | Accelerated backend (Metal on Apple silicon, SIMD on x86), only if WP23c2 or the Apple measurement misses the lease bar | every op equal to the reference within tolerance; supply-chain review of the backend crates |

## Measurement rule

No training run happens on the owner's Mac. Linux x86 numbers come from build host 2. Apple
silicon numbers need a 16 GB Apple silicon QA machine; until the owner names one, the probe
keeps saying "This computer can't train this round's model yet" on macOS, with the reason.

## What does not change

- Until WP23d2 merges the probe's verdict stays `NoEngine` on every platform, the trainer writes
  no adapter, and nothing downstream (WP24, WP19, Train together) claims more.
- The `CITRATE_LORA_*` contract, the refusal of any `CITRATE_TRAINING_*` variable, and the
  shared GGUF adapter reader.
- The ADR's two open questions (a smaller base on slow x86, a later llama.cpp re-spike) stay
  open for the owner.
