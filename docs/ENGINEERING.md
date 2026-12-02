# Engineering notes — Windows + ROCm

These are the things that cost the most time and are not visible from the paper-level description.

## 1. ROCm recompiles kernels per tensor shape

Measured on RX 7900 XT / torch 2.9.1+rocm7.2.1 / Windows 11:

| shape | first call | steady state |
|---|---|---|
| 512×512, bs8 | 1.70 s | 1.14 s |
| 512×512, bs16 | 58.37 s | 2.32 s |
| random aspect ratios, bs4 | 78.19 s | — |

Triton JIT compiles for each new (batch, sequence-length) combination. With random image sizes every
step is a new shape, so every step pays compilation again. The symptom looks exactly like "the GPU is slow"
and it is easy to spend a day tuning hyper-parameters that were never the problem.

**Rule:** resize everything to a fixed size, keep the evaluation batch on the same shape, and warm up once
before timing anything.

## 2. `no_grad` boundary around the trainable projector

```python
with torch.no_grad():
    h_t, deep_t = run_tower(teacher, pv, grid)      # frozen
    h_s, deep_s = run_tower(student, pv, grid)      # frozen

out_s = student.merger(h_s)                         # outside no_grad — needs grad_fn
```

If the merger forward is also inside `no_grad`, `loss.backward()` fails with
`element 0 of tensors does not require grad and does not have a grad_fn`.
Freezing the towers is what makes batch 8–32 fit in 20 GB; the merger graph is tiny.

## 3. Teacher features must be post-merger (4096-d)

The LLM consumes the projector output, not the ViT output. Use the original vision tower's
`merger(...)` result plus its three deepstack outputs as targets. Comparing against SigLIP2's 1152-d
features is a dimension mismatch, and even with a projection it aligns to a space the LLM never saw.

## 4. Vision token count grows with the square of resolution

| input | patches | tokens after 2×2 merge |
|---|---|---|
| 384 | 576 | 144 |
| 512 | 1024 | 256 |
| 768 | 2304 | 576 |

512 is the knee for this card: 768 pushes activations close to the 20 GB limit and per-step time degrades
5×, well beyond the 2.25× token increase.

## 5. Small Windows-specific landmines

- `torchvision.io.decode_png` is unavailable in this build (no libPNG). Always hand **`PIL.Image` objects**
  to `apply_chat_template`, never file paths.
- `use_cache=True` is incompatible with gradient checkpointing; transformers disables it with a warning.
- `Qwen3VLVisionModel.load_state_dict` expects keys **without** the `model.visual.` prefix when you load the
  vision tower standalone, and **with** it when you load the full `Qwen3VLForConditionalGeneration`.
  Both directions are easy to get wrong; the failure is silent (all-zero cos).

## 6. What is simply not available here

`aiter` installs but reports `Windows: CK and HIP ops are not available. Triton ops only.`
`flash_attn` falls back to a Triton implementation. `vllm` has no Windows build.
Liger Kernel can be patched in, and measured **zero** speedup (8.69 → 8.69 tok/s) because decode is bound by
per-layer dispatch, not by elementwise kernel granularity.
