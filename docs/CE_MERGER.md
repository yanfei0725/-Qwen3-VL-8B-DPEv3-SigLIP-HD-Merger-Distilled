# CE-trained Gated Merger & the Native + Add-on Stack

This note records the two follow-up lines that came **after** the feature-distillation
stage described in the main README. They are reported with their measured results,
including the negative ones. Read this before deciding which checkpoint to use.

## 1. Cross-entropy training of the merger (CE-merger)

Instead of imitating the teacher's features (cosine alignment, which plateaued at
cos ≈ 0.608), this line trains the projector with the **downstream answer-token
cross-entropy**. The frozen 8B LLM supplies the gradient signal; only the merger
branches receive updates.

### Architecture: GatedResidualMerger

The original `Qwen3VLVisionPatchMerger` is kept intact; a zero-initialised SwiGLU
residual branch is added alongside it:

```
out = base_merger(x) + down( SiLU(gate(h)) * up(h) )
```

- `down.weight` is zero-init, so the **initial output is element-wise identical** to
  the native merger (delta = 0). Training only learns the delta.
- 4 mergers × 3 new tensors = 12 tensors, ≈ **436.2 M** trainable parameters.
- `use_postshuffle_norm=True` is handled correctly (reshape → norm → delta).
- Export / resume via `collect_gated_state()` / `load_state_dict(strict=False)`.

`scripts/merger_variants.py` implements both `PixelShuffleMerger` (a numerically
equivalent layout rewrite, **zero added capacity**, kept only as a control) and
`GatedResidualMerger` (the real added capacity used here).

### Engineering fix: ViT-block cache

The naive CE script crashed twice on Windows ROCm 10.2 — `hipErrorLaunchFailure`
inside `slow_conv2d_backward_cuda` (the ViT's patch-embed convolution in backward).
The cached variant avoids it:

1. Pre-scan the unique images (604) and cache the `hidden_states` of 4 block
   extraction points (8 / 16 / 24 / 26) to CPU (~53 s).
2. At training time, run the gated merger on the cached hidden states and inject
   the result through `mm_encoder_outputs`; the whole ViT is skipped in backward.
3. Gradient still flows from the answer tokens through the frozen LLM into the
   12 gated tensors.

`scripts/probe_vit_cache.py` verifies the chain:

| Check | Result |
|---|---|
| `capture_blocks` | 4 block outputs captured (448×1152) |
| `merger_output_parity` | max abs diff **0.00e+00** (cached path == normal path) |
| `loss_parity` | relative diff 6.69e-03 (bf16 accumulation order, not a chain error) |
| `grad_to_gated` | 4 of 12 tensors non-zero on the first step (zero-init: only `down` has grad) — expected |

Speed: **50 steps in 123 s (2.5 s/step)**, ~20× faster than the naive CE path
(40–80 s/step) and ~6× faster than LoRA SFT (15–18 s/step). No crash, `EXIT=0`.

### Measured result (17-question / 10-category side-by-side)

| Category | align-only | CE-merger (50 steps) | v5 LoRA |
|---|---:|---:|---:|
| Synthetic large-text OCR | 0.083 | 0.333 | 0.917 |
| White-background acceptance image | 0.000 | 0.167 | 1.000 |
| Multi-image: read headings in order | 0.000 | 0.375 | 1.000 |
| Multi-image: cross-image lookup | 1.000 | 1.000 | 1.000 |
| Video: text in middle frame | 0.000 | 0.000 | 0.000 |
| Video: temporal order | 0.000 | 0.333 | 0.333 |
| Real scanned document field | 0.000 | 0.000 | 0.000 |
| Real scanned document QA | 0.167 | 0.000 | 0.167 |
| No-text negative sample | 0.000 | 0.750 | 1.000 |
| General VQA | 0.000 | **0.500** | 0.000 |
| **Total** | **0.093** | **0.326** | **0.554** |

- ID15 ("Fax transmission"): CE-merger answers correctly where v5 fails — direct
  evidence that CE training does **not** forget VQA the way LoRA SFT does.
- Extending CE to 150 steps **overfit** (total dropped to 0.279); CE-400 crashed at
  step 48. Root cause of the latter was later isolated to a Windows gfx1100 PAL
  SDMA fence race (`rocm-systems#12535`), worked around with `PAL_DISABLE_SDMA=1`.
- Stacking CE-50 on top of v5 gave 0.365 — the two lines interfere; not recommended.

**Verdict:** the CE route is engineering-valid (runs fast and stable, does not
forget VQA) but **did not beat v5 LoRA** (0.326 < 0.554). It is kept as a
reproducible negative/control result, not as the recommended checkpoint.

## 2. LoRA SFT and the 0.755 native + add-on stack

LoRA SFT (r16/α32 on the LLM, 36-layer residual hooks, frozen ViT + merger) reached
**0.554** on the same 17-question suite on the swapped-tower branch. Its strength is
white-background OCR and no-text negatives; its weakness is scanned-document QA and
general VQA, which could not be recovered by continued training (the anchor images
were over-exposed at ~75 epochs each, pinning wrong answers).

The decisive result came from **not swapping the tower at all**:

| Stack | 17-question total |
|---|---:|
| Official base model | 0.735 |
| Community DPE v3 (native, untouched) | 0.735 |
| **Community DPE v3 + v5 add-on layers** | **0.755** |

The add-on stack keeps the community DPE v3 snapshot **byte-for-byte** — native
vision tower, native mergers, native LLM — and only overlays:

- `ocr_sft_v5_150/adapter_model.safetensors` — LoRA adapter applied in parallel on
  LLM linear layers (never overwrites weights);
- `ocr_sft_v5_150/residual.pt` — 36-layer residual gains (`out + gain * in`).

It explicitly does **not** load `merger_aligned2.pt`: that file rewrites all 24 keys
of the native merger (L1 relative diff 17.77%) and is a *replacement*, not an add-on.
White-background acceptance image improved from 0.834 → **1.000**, with every other
category unchanged. This is the **recommended inference stack** and the only
configuration so far with a measured, zero-regression gain over the native model.

> Environment note: the add-on stack loads ~17 GB in bf16 and fits a single 21 GB
> card. Do not load a second model in the same process. On Windows gfx1100 set
> `PAL_DISABLE_SDMA=1` (SDMA fence race) and `HIP_VISIBLE_DEVICES=1` (the iGPU is
> `cuda:0`); flash/efficient SDPA are broken on this ROCm build, force MATH.

## 3. Files added by this note

```
scripts/merger_variants.py          # GatedResidualMerger + PixelShuffleMerger + helpers
scripts/train_merger_ce.py          # CE training, naive path (kept as reference)
scripts/train_merger_ce_cached.py   # CE training, ViT-block-cache path (the working one)
scripts/probe_vit_cache.py          # cache -> gated merger -> LLM chain verification
docs/CE_MERGER.md                   # this note
```

All scripts take paths from environment variables with relative defaults; no
machine-specific absolute paths or credentials are included.
