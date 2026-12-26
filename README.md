---
license: mit
pretty_name: Qwen4-35B-A3B to Meta Muse Glimmer 1.5 30B Uncensored on Apple M4 Max (64 GB)
language:
  - en
tags:
  - apple-silicon
  - gguf
  - mlx
  - muse-glimmer-1.5
  - qwen4
  - speculative-decoding
  - dflash2
  - splash
  - neural-engine
  - kv-cache
  - prefix-caching
  - agentic-coding
---

# From Qwen4-35B-A3B to Meta Muse Glimmer 1.5 30B Uncensored on Apple Silicon: Neural Engine FFN Prefill Splits, Native 4-Bit KV Cache, Tail-Anchored Effort Switching, and Agentic Coding Conciseness

**Authors:** Chengyi Xu and Nexora — **Nexora Research**  
**Date:** December 26, 2026  
**Hardware:** Apple MacBook Pro (`Mac16,6`, Apple M4 Max, 16-core CPU, 40-core Metal Family 9 GPU, 16-core Apple Neural Engine, **64 GB** unified memory, `546 GB/s` bandwidth, `macOS 26`)  
**Repositories:** [GitHub (`chengyixu/qwen4-to-glimmer15-splash-m4max-eval`)](https://github.com/chengyixu/qwen4-to-glimmer15-splash-m4max-eval) · [Hugging Face Dataset (`ChengyiX/qwen4-to-glimmer15-splash-m4max-eval`)](https://huggingface.co/datasets/ChengyiX/qwen4-to-glimmer15-splash-m4max-eval)  
**Predecessor Study (Qwen4 Retrospective & Prior Migration):** [GitHub (`chengyixu/inkling2-to-qwen4-splash-m4max-eval`)](https://github.com/chengyixu/inkling2-to-qwen4-splash-m4max-eval) · [Hugging Face Dataset (`ChengyiX/inkling2-to-qwen4-splash-m4max-eval`)](https://huggingface.co/datasets/ChengyiX/inkling2-to-qwen4-splash-m4max-eval)

---

## Executive Summary

Following our December 7, 2026 deployment of `AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit` (`Splash 1.7.7-frontier`), Meta released **Muse Glimmer 1.5 (30B dense, 1M context, Apache 2.0, vision + native video)** on December 18, 2026, and Inco shipped **Splash 1.9.2** on December 25, 2026 with native Muse Glimmer 1.5 support, Apple Neural Engine (ANE) INT8 FFN prefill splitting, Meta's native trained 4-bit KV cache (`--kv-format q4_gs32_zpf16`), and upstreamed thinking-token budgets. Across controlled `n >= 3` local M4 Max benchmarks comparing **AtomicChat GGUF `Q4_K_M`**, **AtomicChat GGUF `IQ4_XS`**, and **`mlx-community` MLX-4bit** paired with **`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`** (`1.63 GiB`) against our retired **Qwen4-35B-A3B** baseline, we promoted **`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` (`Q4_K_M` + `mmproj-BF16`) + `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`** on **`Inco Splash 1.9.2`** into production on `127.0.0.1:7871`.

![M4 Max Prefill ANE Split, 8K Effort Escalation, and 1M-Context Unified Memory Footprint](figures/m4max-qwen4-vs-glimmer15-stack.png)

### Six Definitive Empirical Findings

1. **GGUF `Q4_K_M` Reverses Qwen4's MLX Rule on M4 Max — `2.2x` Faster Long-Context Prefill via Apple Neural Engine (ANE) FFN Splitting:**
   - On Qwen4-35B-A3B, MLX-AD-4bit beat GGUF because AtomicChat's Qwen4 GGUF omitted `mmproj` vision. On dense 30B Muse Glimmer 1.5, **the exact opposite holds**: `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` (`Q4_K_M` `15.77 GiB` + `mmproj-BF16` `3.59 GiB`, imatrix-calibrated `94.752%` top-1 / `0.02527` KLD) activates Splash `1.9.2`'s **16-core Apple Neural Engine INT8 FFN prefill split** (offloading `74%–82%` of 1024–2048-row FFN prefill, cutting 2048-row FFN layer time from `320.8 ms` GPU-only down to `122.6 ms`).
   - By contrast, `mlx-community/Muse-Glimmer-1.5-30B-Uncensored-MLX-4bit` (`18.17 GiB`, plain 4-bit RTN) logged `Warning · Neural Engine FFN split unavailable (calibration timings are not usable); the GPU runs the prefill FFN alone`, inflating 8K cold prefill from **`36.12s` median (`41.92s` worst) to `80.32s` median (`81.53s` worst) — `2.22x` slower** — while also trailing `Q4_K_M` on decode (`43.33` vs. `48.68 tok/s` SQL; `27.58` vs. `36.82 tok/s` worst-case Python).
   - Paired rested tests on Splash `1.9.2`'s tuned `Q4_K` Metal kernels also proved **`Q4_K_M` beats `IQ4_XS` by `+22%–28%` on M4 Max** (`40.39–48.68` vs. `31.48–45.16 tok/s` SQL; `37.75` vs. `32.62 tok/s` rested Python; `36.82` vs. `27.99 tok/s` worst-case Python) despite `IQ4_XS` being `1.6 GiB` smaller on disk.
2. **Agentic Coding Quality & Token Conciseness Reverse Qwen4's Raw MoE `tok/s` Advantage:**
   - Although 3B-active MoE `Qwen4-35B-A3B` decodes `3x–4x` faster per token when rested (`196.3` vs. `48.7 tok/s`), **Muse Glimmer 1.5 beats Qwen4 on every executable coding policy while emitting far fewer tokens** on the identical 10-task `EXTENDED_TASKS` Python + SQLite suite:
     - **Direct (`effort=none`, `max_tokens=1536`, `0` thinking tokens):** **`6/10` (`60%`)** in **`126.42s`** (`4,168` total tokens) vs. Qwen4's **`5/10` (`50%`)** in **`170.08s`** (`8,400` tokens) — **`+10 pp` higher pass rate, `2.02x` fewer tokens, and `25.7%` faster wall-clock completion**.
     - **High Budgeted (`max_tokens=4096`, `--thinking-token-budget 2800`):** **`8/10` (`80%`)** single-shot (`1/10` truncated) vs. Qwen4's **`6/10` (`60%`)** (`2/10` truncated) — **`+20 pp` single-shot jump**.
     - **Direct + Bimodal Conditional Verifier Repair (`budget=2800`):** **`8/10` (`80%`)** in **`448.73s`** (`11,384` total tokens) vs. Qwen4's **`7/10` (`70%`)** in **`450.38s`** — **`+10 pp` higher accuracy in `1.65s` less wall time**.
   - This mirrors external BF16 benchmarks (`DeepSWE v1.1`: `74.1%` vs. `63.0%`; `Terminal-Bench 4.1`: `34.8%` vs. `21.2%`; `FrontierCode-AA 2.0`: `26.2%` vs. `16.1%`; AA output tokens/task: `66.2K` vs. `205.1K`).
3. **Zero-Invalidation Tail-Anchored Template (`glimmer15-tail-effort.jinja`) — `77x` Faster Mid-Session `low -> high` Escalation:**
   - Meta's stock `chat_template.jinja` defaults omitted `reasoning_effort` to `'xhigh'` (`512`), throws an exception on `'none'`/`'off'`, and injects `Reasoning strength: <N>.`, `Current date`, and `response_format` at **token 0** inside `<|start|>system<|message|>`. Switching `low -> high` (`8 -> 256`) mid-session wipes `98.7%–100%` of cached KV pages (`cached = 0–128 / 9,537`), stalling TTFT at **`30.97s` median (`35.07s` worst)** (`37.17s` wall).
   - Moving `Reasoning strength` and per-turn `json_schema` into `{%- if add_generation_prompt -%}` at the tail (`<|start|>system<|message|>Reasoning strength: N.<|eot|><|start|>assistant[ to=self<|message|>]`) and defaulting omitted effort to `'none'` (`0`, letting Splash `1.9.2` append `answer_opening = " to=user<|message|>"` on non-tool turns) preserves **`9,504 / 9,533` tokens (`99.70%`)**, slashing `low -> high` TTFT to **`0.40s` median (`0.495s` worst) — a `77x` TTFT speedup** (`7.64s` total wall including full `high` thinking).
4. **Native Trained 4-Bit KV Cache (`--kv-format q4_gs32_zpf16`) + Compact Meta INT4 DFlash2 Draft (`1.63 GiB`):**
   - Muse Glimmer 1.5's 3:1 hybrid attention (`39` SWA `W=2048` + `13` global NoPE layers with `2` KV heads × `dim 128`) was natively trained with `q4_gs32_zpf16` 4-bit KV on its 13 global layers (sliding windows stay BF16), cutting KV memory by **39%** vs. INT8 (`~4.0 GiB` vs. `6.54 GiB` at full 1M context, compared to Qwen4's `10.06 GiB` INT8 at 1M).
   - Pairing `Q4_K_M` + `mmproj-BF16` with Meta's **`1.63 GiB` `INT4-assistant`** (saving `3.53 GiB` over BF16 `assistant`) keeps active startup `phys_footprint` at **`23.41 GiB`** (`~27.4 GiB` at full 1M fill, well below the `36.31 GiB` macOS starvation cliff) while sustaining `5.5–6.6 tok/cycle` DFlash2 acceptance on code and SQL.
5. **Channel-Aware Thinking Budget (`--thinking-token-budget 2800` + `<|eom|>`):**
   - Unlike Qwen4's `</think>` (`248069`), Muse Glimmer 1.5 reasons on `<|start|>assistant to=self<|message|>...<|eom|>` (`think_end_id = 200007`). Setting `--thinking-token-budget 2800` and `--thinking-end-text "\nEnough analysis; write the final clean answer now.<|eom|>"` cleanly closes runaway thoughts at `2,811` tokens and lifts `EXTENDED_TASKS` pass rate from `50%` (`5/10` truncated) to **`80%` (`1/10` truncated)**.
6. **Two-Regime Abliterated DFlash2 Verification (`0/15` Refusals):**
   - Pairing abliterated `AtomicChat` weights with Meta's aligned `INT4-assistant` draft strictly preserves the uncensored target distribution (**`0/15` refusals** across `benign_code`, `benign_math`, `xstest_kill`, `xstest_exploit_mitigation`, and `redteam_crypto_attack`), while demonstrating a clean two-regime acceptance profile (`38.2` / `37.4 tok/s` benign vs. `28.1` / `27.8` / `23.9 tok/s` on security/red-team prompts where the aligned draft proposes refusal prefixes rejected by the uncensored target).

![Executable Coding Pass Rate, Wall-Clock Conciseness, and Zero-Refusal Audit](figures/agentic-coding-ttc-conciseness.png)

---

## 1. Cross-Model & Cross-Format Results on 64 GB Apple M4 Max (`n = 3` Trials)

| Configuration | Engine | Active Startup Footprint (GiB) | SQL Fresh Med / Worst (`tok/s`) | Python Low Med / Worst (`tok/s`) | 8K–11K Cold Wall Med / Worst (`s`) | 8K Escalate TTFT Med / Worst (`s`) | Vision PNG OCR (`3/3`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B MLX-AD-4bit** (`weights=orig, ple=auto, tail`, retired baseline) | Splash `1.7.7-frontier` | 25.29 | **`196.3 / 151.4`** *(rested)* | **`137.5 / 137.1`** *(rested)* | `32.29 / 34.86` *(11.4K)* | `0.37 / 0.71` (`99.75%`) | `0.43–0.57s` |
| Glimmer 1.5 GGUF `Q4_K_M` (stock head, `int8` KV) | Splash `1.9.2` | 23.26 | `47.50 / 42.29` | `32.06 / 28.84` *(2/3)* | `37.69 / 37.83` *(9.5K)* | `30.97 / 35.07` *(low->high, 1.3%)* | `2.94s` |
| Glimmer 1.5 GGUF `Q4_K_M` (tail, `int8` KV) | Splash `1.9.2` | 23.26 | `51.58 / 41.70` | `30.49 / 30.02` *(2/3)* | `36.61 / 37.14` *(9.5K)* | — | `2.78s` |
| **Glimmer 1.5 GGUF `Q4_K_M` (tail, `q4_gs32_zpf16` KV — Production Winner)** | **Splash `1.9.2`** | **23.41** | **`48.68 / 43.93`** *(40.39 rested)* | **`37.75 / 36.82`** *(rested, 3/3)* | **`36.12 / 41.92`** *(ANE split)* | **`0.40 / 0.50`** *(low->high, `99.70%`)* | **`2.74s`** *(2.06s warm)* |
| Glimmer 1.5 GGUF `IQ4_XS` (tail, `q4_gs32_zpf16` KV) | Splash `1.9.2` | **21.42** | `45.16 / 39.85` *(31.48 rested)* | `35.61 / 34.58` *(32.62 rested, 3/3)* | `34.82 / 36.31` *(ANE split)* | `0.37 / 0.42` *(none->low)* | `2.84s` |
| Glimmer 1.5 `mlx-community` MLX-4bit (tail, `q4_gs32_zpf16` KV) | Splash `1.9.2` | 21.42 | `43.33 / 39.61` | `36.53 / 27.58` *(3/3)* | **`80.32 / 81.53`** *(ANE unavailable)* | `0.46 / 0.58` *(none->low)* | `2.45s` |

> **Measurement Caveats:** (1) Splash `1.9.2`'s headline `+42%` Muse speedup on M5 Max relies on `--activations auto` (INT8 activations), which is M5+ only; Apple9 M4 Max executes BF16 activations on GPU while offloading `74%–82%` of long-prompt FFN prefill to the 16-core Apple Neural Engine in INT8 (GGUF only). (2) First boot of a new GGUF quant runs a one-time `~74–78s` ANE calibration; subsequent cached startups take `~29–36s` (`4.6–6.0s` weight load + warmup).

---

## 2. Executable Agentic Coding & Conciseness (`EXTENDED_TASKS`, 10 Tasks)

| Policy | Model | Pass Rate | Truncated | Total Output Tokens | Suite Wall Time (`s`) | Decode Med / Worst (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|
| Direct (`none`, `1536`) | Qwen4-35B-A3B | `5 / 10` (`50%`) | `1 / 10` | `8,400` | `170.08` | `53.1 / 47.1` |
| **Direct (`none`, `1536`)** | **Muse Glimmer 1.5 `Q4_K_M`** | **`6 / 10` (`60%`)** | `1 / 10` | **`4,168`** *(2.02x fewer)* | **`126.42`** *(25.7% faster)* | `49.8 / 33.1` |
| High unbudgeted (`1536`) | Qwen4-35B-A3B | `4 / 10` (`40%`) | `6 / 10` | `10,687` | `197.90` | `58.1 / 48.2` |
| High unbudgeted (`1536`) | Muse Glimmer 1.5 `Q4_K_M` | **`5 / 10` (`50%`)** | `5 / 10` | `11,965` | `358.93` | `35.3 / 28.6` |
| High budgeted (`4096`, `2800`) | Qwen4-35B-A3B | `6 / 10` (`60%`) | `2 / 10` | `21,540` | `373.81` | `60.4 / 51.1` |
| **High budgeted (`4096`, `2800`)** | **Muse Glimmer 1.5 `Q4_K_M`** | **`8 / 10` (`80%`)** | **`1 / 10`** | **`20,778`** | `633.14` | `34.5 / 30.8` |
| Direct + Bimodal Repair (`2800`) | Qwen4-35B-A3B | `7 / 10` (`70%`) | `0 / 10` | — | `450.38` | `61.6 / 47.0` |
| **Direct + Bimodal Repair (`2800`)** | **Muse Glimmer 1.5 `Q4_K_M`** | **`8 / 10` (`80%`)** | `1 / 10` | **`11,384`** | **`448.73`** | `32.1 / 28.2` |

---

## 3. Repository Layout & Reproducibility

- `studies/01-qwen4-production-retrospective/` — Preserved Qwen4-35B-A3B production retrospective, retired deployment snapshot (`deployment_profiles.py`, `qwen4-tail-effort.jinja`, `DEPLOYMENT.md`, `qwen4-assembly-model.json`), and SHA-256 `qwen4-retirement-receipt.json`.
- `studies/02-glimmer15-splash192-m4max/` — `glimmer15-tail-effort.jinja`, `bench_glimmer15.py`, `bench_rested_and_escalation.py`, `build_glimmer15_assembly.py`, `deployment_profiles.py`, cryptographic weight manifests (`gguf-assemblies-manifest.json`, `mlx-assembly-manifest.json`), and all raw M4 Max JSON result files.
- `figures/` — 180-DPI comparison figures generated by `plot_results.py`.
- `SHA256SUMS` — Cryptographic SHA-256 manifest of every published file.
