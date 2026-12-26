# Qwen4-35B-A3B Uncensored on 64 GB Apple M4 Max — Production Retrospective & Preserved Lessons

**Authors:** Chengyi Xu and Nexora — **Nexora Research**  
**Production Window:** December 7, 2026 – December 26, 2026  
**Prior Full Study:** [GitHub (`chengyixu/inkling2-to-qwen4-splash-m4max-eval`)](https://github.com/chengyixu/inkling2-to-qwen4-splash-m4max-eval) · [Hugging Face Dataset (`ChengyiX/inkling2-to-qwen4-splash-m4max-eval`)](https://huggingface.co/datasets/ChengyiX/inkling2-to-qwen4-splash-m4max-eval)

---

## What Worked Exceptionally Well on Qwen4-35B-A3B

1. **Unmatched Raw MoE Decode Velocity (`137.5–217.2 tok/s` Rested):** With only 3B active parameters per token paired with `RadixArk/Qwen4-35B-A3B-Dflash2` on `Splash 1.7.7-frontier`, Qwen4-35B-A3B achieved `196.3 tok/s` median (`151.4` worst, `228.4` peak) on fresh SQL, `217.2 tok/s` on cached replay, and `137.5 tok/s` across 3.6K-token Python generations (`4.9 tok/cycle` median DFlash 2 acceptance).
2. **64 GB Unified-Memory PLE Law (`--ple-memory auto` + `--weights original`):** Qwen4 carries an `11.0 GiB` Per-Layer Embedding (PLE) n-gram table alongside `19.2 GiB` of routed MoE experts. Keeping `--ple-memory auto` + OS file-cache pre-warming (`PR #1005`) held active `phys_footprint` to `25.29 GiB` (preventing the `36.31 GiB` host starvation cliff under `--ple-memory off`), while `--weights original` outperformed `--weights auto` (`196.3` vs `167.0 tok/s`) on activation-distilled MLX weights.
3. **Zero-Invalidation Tail-Anchored Effort Switching (`qwen4-tail-effort.jinja`):** Moving `Reasoning effort is set to <effort>.` out of token 0 into `add_generation_prompt` preserved `11,392 / 11,421` cached tokens (`99.75%`) across mid-session `none -> low` escalations, cutting 8K latency from `31.03s` to `0.37s` (`84.1×` speedup).
4. **Thinking Budgets (`PR #1000`) & Bimodal Repair Law:** Enforcing `--thinking-token-budget 2800` at `max_tokens=4096` raised single-shot pass rate on `EXTENDED_TASKS` from `30%–40%` to `60%`, and appending failed drafts **only** when they executed with a concrete runtime/assertion traceback (using clean-slate retry on truncations) raised pass rate to `70%`.
5. **Strong Factual Recall (`AA-Omniscience v1.1: +2.0`) & Fast Vision OCR (`0.43–0.57s`):** Retaining all `333` BF16 vision tensors inside `AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit` (`33.13 GiB`) gave sub-second PNG OCR with `0/15` refusals.

## Why We Migrated to Meta Muse Glimmer 1.5 30B Uncensored

1. **Agentic Coding Quality Gap:** Across independent and vendor agentic coding benchmarks, Qwen4-35B-A3B trailed Muse Glimmer 1.5 by **7 to 13.7 points** (`DeepSWE v1.1`: `63.0%` vs. `74.1%`; `Terminal-Bench 4.1`: `21.2%` vs. `34.8%`; `FrontierCode-AA 2.0`: `16.1%` vs. `26.2%`). On our own local 10-task `EXTENDED_TASKS` suite, Qwen4 topped out at `60%` single-shot / `70%` repaired, whereas Muse Glimmer 1.5 hit **`80%` single-shot** and **`80%` repaired**.
2. **Output Token Verbosity Offset Raw MoE `tok/s`:** Qwen4 emitted **2.0× to 3.1× more tokens per coding task** (`8,400` vs. `4,168` tokens on direct `EXTENDED_TASKS`; `205.1K` vs. `66.2K` on Artificial Analysis `xhigh`). Consequently, Qwen4 was actually **slower in end-to-end wall clock** on direct 10-task coding (`170.1s` vs. `126.4s`) and slightly slower on the full bimodal-repair suite (`450.4s` for `70%` vs. `448.7s` for `80%`).
3. **1M Context Memory Headroom on 64 GB Unified Memory:** Qwen4's `25.29 GiB` base footprint plus `10.06 GiB` INT8 KV at 1M context (`~35.4 GiB`) pushed right against our observed `36.31 GiB` macOS starvation cliff, whereas Muse Glimmer 1.5 `Q4_K_M` + Meta INT4 DFlash2 + native trained 4-bit KV (`q4_gs32_zpf16`) stays inside **`23.41 GiB` base / `~27.4 GiB` at full 1M context**.
4. **Disk Footprint (`33.9 GiB` vs. `21.0 GiB`):** Retiring Qwen4's 7-shard MLX-AD-4bit checkpoint + draft + custom `Splash 1.7.7-frontier` binary freed `~34.3 GiB` on our 926 GiB internal SSD.

All archived Qwen4 configs, scripts, `qwen4-tail-effort.jinja`, and the cryptographic `qwen4-retirement-receipt.json` are preserved verbatim in this folder.
