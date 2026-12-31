# Local Serving & Speculative Decoding Optimizations (Fork Summary)

This fork of [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) focuses on **fast, lossless, multi-turn local agent serving** on Apple Silicon MacBooks (OpenAI-compatible `mlx_lm.server` for coding/tool-calling agent harnesses).

---

## Highlights & Measured Benchmarks

All benchmarks were run over live streaming HTTP (`POST /v1/chat/completions`, `stream=True`) on an Apple Silicon MacBook across four agentic scenarios: cold long-context tool call (~7.6k–8k tokens), warm Turn 2 prose continuation, post-sidecar Turn 3 continuation (verifying prompt-cache protection), and a 320-token Python code-edit task—with **100% lossless FP16 KV cache** (no KV quantization).

| Configuration | Cold TTFT (~7.6k–8k) | Warm T2 TTFT (Cache Hit) | T2 Decode (8k ctx) | Code-Edit Decode | **Avg Decode** | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` (4-bit, baseline FP16 KV) | 5,668 ms | 206 ms (`97.9%`) | 36.0 tok/s | 53.0 tok/s | **41.8 tok/s** | 2.44 GB |
| **`Qwen3-4B` + `Qwen3-0.6B` (`k=4`, `--draft-max-kv 1024`)** | **5,152 ms** | **232 ms (`97.9%`)** | **40.5 tok/s** *(81.6 on 8k code)* | **88.1 tok/s** | **70.1 tok/s (+67.7%)** | **2.84 GB** |
| `Qwen3.5-9B` (4-bit hybrid, segment cache) | 11,715 ms | 373 ms (`97.5%`) | 24.5 tok/s | 25.7 tok/s | **23.5 tok/s** | 5.20 GB |
| **`Qwen3.5-9B` + `Qwen3.5-0.8B` (`k=4`, rollbackable `ArraysCache`)** | **10,228 ms** | **402 ms (`97.4%`)** | **42.3 tok/s** | **62.8 tok/s** | **47.6 tok/s (2.03×)** | **5.91 GB** |

---

## Summary of Changes

| # | Optimization | Files Modified | Impact |
| :--- | :--- | :--- | :--- |
| **1** | **Rollbackable `ArraysCache` + `return_all_states` Gated DeltaNet Metal kernel** | `mlx_lm/kernels/gated_delta.py`, `mlx_lm/layers/recurrent.py`, `mlx_lm/models/qwen3_5/layers.py`, `mlx_lm/models/cache.py`, `mlx_lm/generate.py` | Enables **bit-exact speculative decoding on hybrid linear-attention models (`Qwen3.5`)** with `O(1)` rollback and zero recomputation (**2.03×** decode speedup on `Qwen3.5-9B` + `0.8B`, `0.0` kernel diff, `120/120` exact greedy match). |
| **2** | **Bounded draft KV (`--draft-max-kv`) + greedy draft proposals** | `mlx_lm/server.py`, `mlx_lm/generate.py` | Fixes long-context speculative slowdown when the draft model has a large KV cache (`Qwen3-0.6B` has 8 KV heads → `115 MB / 1k toks`). Caps only draft KV while keeping the target 100% lossless full-context FP16; greedy drafting skips `k` full-vocab `top_p` sorts per step while preserving the exact target sampling distribution (**+67.7%** avg decode on `Qwen3-4B`). |
| **3** | **Speculative multi-turn KV cache sync fix** | `mlx_lm/generate.py`, `mlx_lm/server.py` | Fixes an off-by-1 desync between `model_cache`, `draft_cache`, and `LRUPromptCache`'s `cache_key` when generation stops after accepting all `k` draft tokens, and ensures `token_generator.close()` runs before the final yield. |
| **4** | **Hybrid segment checkpointing for non-trimmable caches** | `mlx_lm/server.py` | Checkpoints `system` and `user`/`tool` segments right *before* the generation prompt (`add_generation_prompt=False`) into both `model_cache` and `draft_cache`. Unlocks **`97%+` Turn 2+ and compaction prefix-cache hits** on hybrid `ArraysCache` models even with `--no-batching` or seeded requests. |
| **5** | **`TextStateMachine` literal `<think>` safeguard + `--chat-template` file support** | `mlx_lm/generate.py`, `mlx_lm/server.py` | Prevents literal `<think>` text in prose/code from hijacking output into `delta.reasoning` when thinking is disabled (or after closing the initial `</think>` block). Also lets `--chat-template` load a `.jinja` file path directly. |
| **6** | **Lossless sequential mode (`--no-batching`), wired `--prompt-cache-bytes`, & graceful shutdown cleanup** | `mlx_lm/server.py` | Adds `--no-batching` for crash-isolated lossless FP16 KV serving, passes `--prompt-cache-bytes` into `LRUPromptCache`, handles both `SIGINT` and `SIGTERM`, and frees KV caches + Metal buffer pools cleanly on exit. |

---

## How the Key Optimizations Work

### 1. Rollbackable `ArraysCache` & Gated DeltaNet Metal Kernel (`Qwen3.5`)
Standard speculative decoding fails on hybrid linear-attention models (`ValueError: Speculative decoding requires a trimmable prompt cache (got {'ArraysCache'})`) because Gated DeltaNet layers update their recurrent matrix $S_t$ in-place during the $k + 1$ target verification pass.

- **Metal kernel (`mlx_lm/kernels/gated_delta.py`):** Added a `return_all_states=True` sibling to `_gated_delta_kernel_packed` (and the generic kernels) that writes the register-resident state `state[0..31]` to `(T, B, Hv, Dv, Dk)` on every iteration `t = 0..T-1`. Putting `t` on axis 0 makes every `state_out[t]` a contiguous `(B, Hv, Dv, Dk)` slice. For `T = 5`, all 24 linear layers write ~250 MB (~2 ms) vs ~52 ms to read 9B weights.
- **Zero-cost `conv_state` & draft snapshots (`mlx_lm/models/qwen3_5/layers.py`, `mlx_lm/models/cache.py`):** `conv_input` already holds all intermediate 3-token sliding windows `conv_input[:, t+1 : t+1+n_keep, :]`, and draft steps (`T = 1`) only keep immutable array references (zero extra GPU writes).
- **Scoped lifecycle (`mlx_lm/generate.py`):** `ArraysCache.enable_rollback(num_draft_tokens + 2)` is turned on **only after prefill** and turned off in `finally:` (calling `mx.contiguous()` so `LRUPromptCache` never pins the multi-step temporary buffer). Normal non-speculative prefill and decode pay zero overhead.

### 2. Bounded Draft KV (`--draft-max-kv`) + Greedy Drafting
On long contexts (~7.6k tokens), `Qwen3-0.6B-4bit` (`28` layers × `8` KV heads = `115 MB / 1k toks`) reads `0.87 GB` of KV per draft step alongside `0.35 GB` of weights, causing stock speculative decoding to run slower than the 4B target alone.

- Passing `--draft-max-kv 1024` prefills the **full prompt** into the target's lossless FP16 KV cache while bounding **only** the draft cache to `<= 1024` tokens (refreshing to the latest `512`-token suffix when exceeded). Because every draft token is still verified against the full-context target distribution, output quality is **mathematically unchanged**.
- Passing `greedy_draft=True` (active in `server.py` when no logits processors are set) takes `mx.argmax` on draft logits instead of running `apply_top_p` across the full vocabulary `k` times per cycle, while target verification still uses the full configured sampler.

### 3. Hybrid Segment Checkpointing for Multi-Turn & Compaction Reuse
Because `ArraysCache` cannot be trimmed backward in `LRUPromptCache`, saving a cache only at the end of an assistant turn (after `<|im_start|>assistant\n<think>...`) causes cache misses whenever the next request strips `<think>` or appends a new `user` message (such as agent context compaction).

- `_tokenize()` now segments both `"user"` and `"tool"` messages and places `tail_start` right before the generation prompt (`add_generation_prompt=False`).
- `_serve_single()` snapshots `system` and `user`/`tool` prefixes into `LRUPromptCache` (for both target and draft caches) so subsequent turns and compaction calls hit `97%+` of the warm prefix as an exact shorter match—zero trimming required.

---

## Usage Examples

### Serving `Qwen3.5-9B-4bit` with Rollbackable Speculative Decoding
```bash
mlx_lm.server \
  --model mlx-community/Qwen3.5-9B-4bit \
  --draft-model mlx-community/Qwen3.5-0.8B-4bit \
  --num-draft-tokens 4 \
  --draft-max-kv 0 \
  --no-batching \
  --chat-template-args '{"enable_thinking":false,"preserve_thinking":true}' \
  --temp 0.7 --top-p 0.8 --top-k 20 \
  --max-tokens 8192 \
  --prompt-cache-size 8 \
  --prompt-cache-bytes 4.5G \
  --prefill-step-size 2048
```
*(Tip: if your agent harness appends new user messages or compaction prompts and sends `preserve_thinking: true`, pass a `--chat-template path/to/template.jinja` that honors `preserve_thinking` so prior assistant turns are not rewritten mid-session.)*

### Serving a Standard Transformer (`Qwen3-4B`) with Bounded Draft KV
```bash
mlx_lm.server \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --draft-model mlx-community/Qwen3-0.6B-4bit \
  --num-draft-tokens 4 \
  --draft-max-kv 1024 \
  --no-batching \
  --temp 0.6 --top-p 0.8 --top-k 20 \
  --max-tokens 8192 \
  --prompt-cache-size 4 \
  --prompt-cache-bytes 6G \
  --prefill-step-size 2048
```
