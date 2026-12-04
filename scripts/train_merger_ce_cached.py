"""CE 训 gated merger（ViT-block 缓存版）。

与 train_merger_ce.py 的唯一区别：视觉塔的 patch_embed(conv)+27 blocks 不再进反向图。
做法：预扫描数据集，把 4 个抽取点（block 8/16/24/26）的 hidden_states 缓存到 CPU；
训练时现场过 gated merger 得到 visual tokens，用 mm_encoder_outputs 注入主模型。

收益：
  - 绕开 ROCm 10.2 Windows 的 slow_conv2d_backward_cuda 坏内核（前两轮 step3/6 崩在这里）
  - 省掉每步 ViT 重算，速度应显著快于 40-80s/step

不变：LLM 全程冻结，只有 4 个 gated 分支的 12 个 tensor 可训。

产物：OUT/gated_merger.pt + train_log.json，与 train_merger_ce.py 完全兼容。
"""
import os, json, time, random
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures
from merger_variants import (install_merger_variant, collect_gated_state,
                             unfreeze_gated, MERGER_PATHS)

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

BASE = os.environ.get("BASE", os.environ.get("BASE", "hongruijia/Qwen3_VL_8B_Instruct_DPE_v3"))
MERGER = os.environ.get("MERGER", os.environ.get("MERGER", "mergers.pt"))
DATA = os.environ.get("DATA", os.environ.get("DATA", "data/train.jsonl"))
OUT = os.environ.get("OUT", os.environ.get("OUT", "out/merger_ce_cached"))
GATED_MERGER_CKPT = os.environ.get("GATED_MERGER_CKPT", "").strip()
STEPS = int(os.environ.get("STEPS", "50"))
ACC = int(os.environ.get("ACC", "4"))
LR = float(os.environ.get("LR", "1e-4"))
GATED_EXPAND = int(os.environ.get("GATED_EXPAND", "8192"))
RES = int(os.environ.get("RES", "512"))
GRAD_CKPT = int(os.environ.get("GRAD_CKPT", "1"))
SEED = int(os.environ.get("SEED", "3"))
CLIP = float(os.environ.get("CLIP", "1.0"))
TEXT_PROB = float(os.environ.get("TEXT_PROB", "0.40"))
NEG_PROB = float(os.environ.get("NEG_PROB", "0.15"))
DOC_FIELD_PROB = float(os.environ.get("DOC_FIELD_PROB", "0.10"))  # 扫描图+heading prompt→JSON
REP_PENALTY = float(os.environ.get("REP_PENALTY", "1.2"))         # 压重复循环
CACHE_REUSE = os.environ.get("CACHE_REUSE", "0") == "1"   # 复用磁盘缓存
CACHE_SEED = os.environ.get("CACHE_SEED", "").strip()     # 增量缓存：从已有缓存起步补新图
os.makedirs(OUT, exist_ok=True)

EVAL_IMGS = [os.environ.get("EVAL_IMG", "assets/peru.png"), os.environ.get("EVAL_IMG2", "assets/ocr_test.png")]
EVAL_PROMPT = 'Read the heading text in this image. Output JSON: {"text": "..."}'
EVAL_EXPECT = {"peru.png": "DAY 6: PERU'S KIDS", "ocr_test.png": "SIGLIP-HD 2026"}
DEEP_IDX = [8, 16, 24]
FINAL_IDX = 26
CAPTURE = sorted(DEEP_IDX + [FINAL_IDX])
DEEP_PATHS = [p for p in MERGER_PATHS if "deepstack" in p]
MAIN_PATH = [p for p in MERGER_PATHS if "deepstack" not in p][0]


def load_resized(path):
    img = Image.open(path).convert("RGB")
    if RES and max(img.size) > RES:
        s = RES / max(img.size)
        img = img.resize((max(1, int(img.size[0]*s)), max(1, int(img.size[1]*s))), Image.LANCZOS)
    return img


def text_enc(proc, img, prompt, answer):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "text", "text": prompt}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    full = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ponl = proc.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
    enc = proc(text=[full], images=[img], return_tensors="pt", padding=False)
    ep = proc(text=[ponl], images=[img], return_tensors="pt", padding=False)
    labels = enc["input_ids"].clone()
    labels[:, :ep["input_ids"].shape[1]] = -100
    enc["labels"] = labels
    return enc


def build_mm(cap, grid, imap, visual):
    """从缓存的 block hidden_states 现场过 gated merger，构造 mm_encoder_outputs。"""
    merged = imap[MAIN_PATH](cap[FINAL_IDX])
    deeps = [imap[p](cap[k]) for k, p in zip(DEEP_IDX, DEEP_PATHS)]
    split = (grid.prod(-1) // (visual.spatial_merge_size ** 2)).tolist()
    return BaseModelOutputWithDeepstackFeatures(
        last_hidden_state=None,
        pooler_output=list(torch.split(merged, split, dim=0)),
        deepstack_features=[list(torch.split(f, split, dim=0)) for f in deeps],
    )


def build_cache(proc, model, rows):
    """预扫描唯一图，缓存 4 个 block 输出（CPU bf16）。"""
    cache_path = os.path.join(OUT, "vit_block_cache.pt")
    if CACHE_REUSE and os.path.isfile(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=False)
        print("cache reused: %d images" % len(d), flush=True)
        return d
    visual = model.model.visual
    paths = list(dict.fromkeys([r["image"] for r in rows] + EVAL_IMGS))
    paths = [p for p in paths if os.path.isfile(p)]
    # 增量缓存：从 SEED 缓存起步，只构建缺失图（RES 必须一致）
    cache = {}
    if CACHE_SEED and os.path.isfile(CACHE_SEED):
        cache = torch.load(CACHE_SEED, map_location="cpu", weights_only=False)
        print("cache seed: %d images from %s" % (len(cache), CACHE_SEED), flush=True)
    paths = [p for p in paths if p not in cache]
    if not paths:
        print("cache complete: %d images (no new)" % len(cache), flush=True)
        torch.save(cache, cache_path)
        return cache
    handles = []
    captured = {}
    for idx in CAPTURE:
        def make_hook(i):
            def fn(mod, inp, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                captured[i] = t.detach().cpu().clone()
            return fn
        handles.append(visual.blocks[idx].register_forward_hook(make_hook(idx)))

    model.eval()
    t0 = time.time()
    for n, p in enumerate(paths, 1):
        captured.clear()
        img = load_resized(p)
        enc = proc(text=[""], images=[img], return_tensors="pt", padding=False)
        pv = enc["pixel_values"].to("cuda")
        grid = enc["image_grid_thw"].to("cuda")
        with torch.no_grad():
            model.get_image_features(pv, grid, return_dict=True)
        cap = {k: captured[k] for k in CAPTURE}
        assert all(v is not None for v in cap.values()), p
        cache[p] = {"cap": cap, "grid": grid.cpu()}
        if n % 40 == 0 or n == len(paths):
            print("cache +%d/%d | %.1fs | grid=%s | total=%d" %
                  (n, len(paths), time.time()-t0, grid.tolist(), len(cache)), flush=True)
    for h in handles:
        h.remove()
    model.train()
    torch.save(cache, cache_path)
    print("cache saved: %d images -> %s" % (len(cache), cache_path), flush=True)
    return cache


def evaluate(proc, model, cache, imap, visual):
    model.eval()
    out = {}
    for p in EVAL_IMGS:
        if not os.path.isfile(p):
            continue
        img = load_resized(p)
        msgs = [{"role":"user","content":[{"type":"image","image":img},{"type":"text","text":EVAL_PROMPT}]}]
        x = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                     return_dict=True, return_tensors="pt")
        x = {k: v.to("cuda") for k, v in x.items()}
        # 注入 precomputed visual embedding 时不能同时带 raw pixels
        x.pop("pixel_values", None)
        x.pop("image_grid_thw", None)
        c = cache[p]
        mm = {"image": build_mm({k: v.to("cuda") for k, v in c["cap"].items()},
                                c["grid"].to("cuda"), imap, visual)}
        with torch.no_grad():
            g = model.generate(**x, mm_encoder_outputs=mm, max_new_tokens=64,
                               do_sample=False, repetition_penalty=REP_PENALTY)
        ans = proc.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        name = os.path.basename(p)
        exp = EVAL_EXPECT.get(name, "")
        ok = exp.lower().replace(" ", "") in ans.lower().replace(" ", "")
        out[name] = {"answer": ans, "expect": exp, "pass": ok}
        print("EVAL %s -> %s | PASS=%s" % (name, repr(ans)[:180], ok), flush=True)
    model.train()
    return out


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    proc = AutoProcessor.from_pretrained(BASE)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True)

    ck = torch.load(MERGER, map_location="cpu", weights_only=False)
    model.load_state_dict(ck, strict=False)
    installed = install_merger_variant(model, "gated_residual", expand=GATED_EXPAND,
                                       hidden_size=1152, out_hidden_size=4096, merge_size=2)
    imap = dict(installed)
    if GATED_MERGER_CKPT and os.path.isfile(GATED_MERGER_CKPT):
        gs = torch.load(GATED_MERGER_CKPT, map_location="cpu", weights_only=False)
        gm, gu = model.load_state_dict(gs, strict=False)
        print("gated resumed: %d keys | unexpected %d" % (len(gs), len(gu)), flush=True)

    n_all = 0
    for p in model.parameters():
        p.requires_grad_(False)
        n_all += p.numel()
    gated = unfreeze_gated(installed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == 12
    print("FROZEN all=%.3fB | TRAINABLE gated=%.3fM" %
          (n_all/1e9, sum(p.numel() for p in trainable)/1e6), flush=True)

    if GRAD_CKPT:
        lm = model.model.language_model
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        print("grad ckpt ON (language_model only)", flush=True)
    model.config.use_cache = False
    visual = model.model.visual

    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    tp = [r for r in rows if r.get("category") == "heading" or r.get("source") in ("text", "anchor")]
    ng = [r for r in rows if r.get("source") == "negative" or r.get("category") in ("landscape", "objects")]
    vq = [r for r in rows if r.get("category") == "vqa" or r.get("source") in ("vqa_docvqa", "vqa_scene")]
    df = [r for r in rows if r.get("category") == "doc_field"]
    assert tp and ng and vq
    print("pools text=%d neg=%d vqa=%d doc_field=%d | probs %.2f/%.2f/%.2f/%.2f" %
          (len(tp), len(ng), len(vq), len(df),
           TEXT_PROB, NEG_PROB, DOC_FIELD_PROB,
           1 - TEXT_PROB - NEG_PROB - DOC_FIELD_PROB), flush=True)

    cache = build_cache(proc, model, rows)
    model.train()

    opt = torch.optim.AdamW(trainable, lr=LR)
    log = []
    t0 = time.time()
    for step in range(1, STEPS + 1):
        opt.zero_grad(set_to_none=True)
        losses = []
        for j in range(ACC):
            u = random.random()
            if u < TEXT_PROB:
                r = random.choice(tp)
            elif u < TEXT_PROB + NEG_PROB:
                r = random.choice(ng)
            elif u < TEXT_PROB + NEG_PROB + DOC_FIELD_PROB and df:
                r = random.choice(df)
            else:
                r = random.choice(vq)
            img_path = r["image"]
            if img_path not in cache:
                continue
            img = load_resized(img_path)
            target = r.get("text", r.get("answer", ""))
            answer = r.get("answer") or json.dumps({"text": target}, ensure_ascii=False)
            enc = text_enc(proc, img, r.get("prompt") or EVAL_PROMPT, answer)
            enc = {k: v.to("cuda") for k, v in enc.items()}
            enc.pop("pixel_values", None)   # 关键：不进 ViT
            c = cache[img_path]
            mm = {"image": build_mm({k: v.to("cuda") for k, v in c["cap"].items()},
                                    c["grid"].to("cuda"), imap, visual)}
            extra = {"mm_token_type_ids": enc.get("mm_token_type_ids")}
            extra = {k: v for k, v in extra.items() if v is not None}
            out = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                        labels=enc["labels"], mm_encoder_outputs=mm, **extra)
            (out.loss / ACC).backward()
            losses.append(out.loss.item())
        if not losses:
            print("step %d NO_DATA_SKIP" % step, flush=True)
            continue
        gn = torch.nn.utils.clip_grad_norm_(trainable, CLIP)
        opt.step()
        rec = {"step": step, "loss": round(sum(losses)/len(losses), 4),
               "gnorm": round(float(gn), 4), "lr": LR, "sec": round(time.time()-t0, 1)}
        log.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    torch.save(collect_gated_state(installed), os.path.join(OUT, "gated_merger.pt"))
    ev = evaluate(proc, model, cache, imap, visual)
    cfg = dict(base=BASE, merger=MERGER, data=DATA, steps=STEPS, acc=ACC, lr=LR,
               expand=GATED_EXPAND, res=RES, grad_ckpt=GRAD_CKPT, seed=SEED,
               text_prob=TEXT_PROB, neg_prob=NEG_PROB, doc_field_prob=DOC_FIELD_PROB,
               rep_penalty=REP_PENALTY, mode="vit_block_cache",
               cache_images=len(cache), trainable_m=sum(p.numel() for p in trainable)/1e6)
    with open(os.path.join(OUT, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"cfg": cfg, "log": log, "eval": ev}, f, ensure_ascii=False, indent=2)
    print("saved ->", OUT, flush=True)


if __name__ == "__main__":
    main()
