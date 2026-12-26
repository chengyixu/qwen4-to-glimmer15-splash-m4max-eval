# Local Qwen4 35B A3B Uncensored

Updated 2026-12-07. The Desktop launcher, Magpie, and Pi expose a single local multimodal model on this Mac. Select **Qwen4 35B A3B Uncensored · Local** in Pi. The local route is `qwen4-local/qwen4-uncensored` (and `auto/qwen4-uncensored`). Existing Pi sessions may need `/reload` to see the updated catalog. There is no cloud route: the server binds loopback only and no SSH relay exposes it.

```sh
~/Desktop/local-llm.command start
~/Desktop/local-llm.command status
~/Desktop/local-llm.command stop
```

Inco **Splash 1.7.7-frontier** (compiled locally with Metal 4.0 + `PR #1000` thinking-token budgets + `PR #1005` PLE OS file-cache pre-warming + `PR #997` LoopCD) with **RadixArk DFlash 2** speculative decoding starts at login via LaunchAgent `local.klik-models.uncensored` and binds `127.0.0.1:7871` with environment-passed Bearer authentication (`SPLASH_API_KEY` read from `deployment-state/api-key`, never in process arguments or the plist). Splash rejects arbitrary `Host` headers (HTTP 403) against DNS rebinding; no `--allowed-host` names are configured.

Splash keeps Qwen4's Metal weights resident for 10 minutes after the last request (`~25.3 GiB` active `phys_footprint` with all `19.2 GiB` routed MoE experts in RAM and a `198 MiB` GPU row cache for the `11.0 GiB` PLE n-gram table), then releases them. Idle release returns unified memory and cuts sustained memory pressure and fan noise. The persistent SSD prefix cache holds up to `8 GiB` under `deployment-state/splash-prefix-cache`, restoring KV pages and 36 Gated DeltaNet recurrent states from disk on subsequent turns.

The local `server/supervision.py` allows up to 30 minutes (`1800s`) for initial model loading and Metal warmup under heavy Mac load while keeping per-request deadlines and memory protection active.

## Weights and runtime

| Component | Pin |
|---|---|
| Model | `AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit` at `eb5bbd49cd6fdd1474395e621c7ef3856ee22d3d`, `mlx-affine` 7-shard safetensors (`35,550,064,118` weight bytes, all 7 shards SHA-256 verified) |
| Vision | Integrated BF16 `safetensors` vision tower (`333` tensors inside `model-00001-of-00007.safetensors`, SHA-256 `aaea3bff1ab84a43ee699eab2e8d53bd4a65dcd617ba30f1878dc01934be4e5f`) |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (`model.safetensors`, `790,326,352` bytes, SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`) |
| Engine | Inco **Splash 1.7.7-frontier** (`runtime/splash-1.7.7-frontier/engine/splash`, SHA-256 `3d31429e1cf3677809245170031ab62755a13e7ae2d1d7cbb198c58d5013240b`) |
| Template | Tail-anchored zero-invalidation template `runtime/qwen4-tail-effort.jinja` (`99.75%` prefix-cache preservation across mid-session `none <-> low <-> high <-> xhigh` effort switches; default `off`) |
| Assembly | Local Splash selection at `splash-models/.selections/qwen4-35b-a3b-uncensored-mlx-ad-4bit`, built and `full=True` verified by `build_qwen4_assembly.py` |

`deployment_profiles.py` configures one request lane with a 1,048,576-token context window and INT8 KV cache. Splash uses `--weights original`, `--ple-memory auto`, `--verify-rows auto`, `--default-reasoning-effort none`, and `--chat-template-file runtime/qwen4-tail-effort.jinja`. The template uses `--thinking-token-budget 2800` and `--thinking-end-text "\nEnough analysis; write the final clean answer now.</think>"`. The service releases idle weights after `10m` and uses `--persistent-cache --max-cache-disk 8G`. Magpie advertises a 32,768-token output limit to Pi. Input and output share the context window. Splash exposes OpenAI `/v1/chat/completions`, `/v1/responses`, and Anthropic `/v1/messages` on the same authenticated port.

## Verification and prior deployment

- [Definitive Qwen4 + Splash 1.7.7-frontier report](research/definitive-local-stack-20261206/REPORT.md)
- [M4 Max evaluation measurements](research/definitive-local-stack-20261206/results/)
- [Retired Inkling-2-Mini snapshot & SHA-256 receipt](archive/inkling-to-qwen4-20261206/)
- [Public GitHub evaluation archive](https://github.com/chengyixu/inkling2-to-qwen4-splash-m4max-eval)
- [Public Hugging Face dataset archive](https://huggingface.co/datasets/ChengyiX/inkling2-to-qwen4-splash-m4max-eval)
