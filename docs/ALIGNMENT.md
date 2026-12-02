# Alignment attempts

Three routes were tried before landing on feature distillation. The failures are kept here because they
explain the design choices in `scripts/train_align2.py`.

## Route 1 — pure merger regression on synthetic data (failed)

Teacher: original Qwen3-VL vision tower → merger (4096-d) + 3 deepstack outputs.
Student: SigLIP-HD + our merger, everything else frozen.
Data: 900 locally rendered 512×512 text images.
500 steps, batch 8, AdamW 5e-5, `loss = MSE + 0.5·(1−cos)`.

| metric | start | end |
|---|---|---|
| loss | 3.22 | 0.396 |
| cos (main) | −0.003 | **0.523** |
| feature std ratio | — | **0.67** |

cos plateaued at 0.53 and the student's feature scale collapsed to two thirds of the teacher's:
MSE keeps decreasing while information is being thrown away. OCR stayed wrong
(`SGD 2` → `数字 8 排成网格`).

Two bugs were found afterwards and fixed in route 3:

1. the student merger was **randomly initialized** — it should be hot-started from the teacher;
2. nothing constrained the feature scale — an explicit variance term is needed.

## Route 2 — end-to-end (merger + LoRA, CE loss)

Frozen SigLIP-HD tower, trainable mergers (160.5 M) + LoRA r16 (43.6 M, 0.50% of the model),
600 synthetic images, 200 steps, 1121 s (5.6 s/step).

It works, in the sense that OCR came back:

```
ocr_test.png → SIGLIP-HD 2.26 / Order QV-8841-XB / Invoice 1,284.50 / ...
peru.png     → D A Y 6 / ... 2.14 ...
```

But it memorizes the synthetic vocabulary (outputs contain `DPE Merit`, `AITER`, `Batch`, `Serial`)
and it is 13× more expensive per sample than route 3, because every gradient step runs the full 8B model.

## Route 3 — feature distillation, no LLM (this repo)

Both vision towers under `no_grad`, only the 4 mergers get gradients, real DocVQA pages,
512×512 fixed shape, batch 8, 2000 steps, ~74 minutes on one RX 7900 XT.

Changes vs route 1:

| | route 1 | route 3 |
|---|---|---|
| merger init | random | **hot start from teacher** |
| loss | MSE + cos | MSE + cos + **0.3·L1(std)** |
| data | 900 synthetic | 2536 real documents, 9 scene groups |
| shape | 512 random aspect | **512×512 fixed** |
| steps × batch | 500 × 8 | 2000 × 8 |

Held-out cos: 0.588 (250) → 0.612 (500) → 0.622 (750) → _final pending_, with std ratio back to 1.00.
