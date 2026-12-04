"""CE 训 merger：冻结 ViT + 冻结 LLM，只训 4 个 GatedResidualMerger 的 gate/up/down。

目的：验证「CE（答案对不对）」能否走通「冻结 LLM 读 SigLIP-HD token」这条路。
与 align2 的 cos（输出像不像 teacher）是不同目标；与 LoRA SFT 的区别是 LLM 权重一格不动，
因此结构上不存在「补 VQA 伤 OCR」的遗忘冲突。

起点：BASE(Qwen3_VL_8B_DPE_v3-SigLIP-HD) + align2 r400 merger(24 keys) + GatedResidual(zero-init)
梯度：答案 token 的 CrossEntropy 穿过冻结 LLM 回传到 gate/up/down（test_gated_e2e.py 已验证）。
产物：OUT/gated_merger.pt（12 tensors，436.208M 参数）+ train_log.json
"""
import os, json, time, random
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from merger_variants import install_merger_variant, collect_gated_state, unfreeze_gated

# ROCm 10.2 / gfx1100 Windows: flash & efficient SDPA kernels are invalid.
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

BASE = os.environ.get("BASE", os.environ.get("BASE", "hongruijia/Qwen3_VL_8B_Instruct_DPE_v3"))
MERGER = os.environ.get("MERGER", os.environ.get("MERGER", "mergers.pt"))
DATA = os.environ.get("DATA", os.environ.get("DATA", "data/train.jsonl"))
OUT = os.environ.get("OUT", os.environ.get("OUT", "out/merger_ce"))
GATED_MERGER_CKPT = os.environ.get("GATED_MERGER_CKPT", "").strip()
STEPS = int(os.environ.get("STEPS", "50"))
ACC = int(os.environ.get("ACC", "4"))
LR = float(os.environ.get("LR", "1e-4"))          # gated zero-init，需要足够 LR 才生效
GATED_EXPAND = int(os.environ.get("GATED_EXPAND", "8192"))
RES = int(os.environ.get("RES", "512"))           # 长边缩放，控显存
GRAD_CKPT = int(os.environ.get("GRAD_CKPT", "1"))
SEED = int(os.environ.get("SEED", "3"))
CLIP = float(os.environ.get("CLIP", "1.0"))
TEXT_PROB = float(os.environ.get("TEXT_PROB", "0.39"))
NEG_PROB = float(os.environ.get("NEG_PROB", "0.15"))
os.makedirs(OUT, exist_ok=True)

EVAL_IMGS = [os.environ.get("EVAL_IMG", "assets/peru.png"), os.environ.get("EVAL_IMG2", "assets/ocr_test.png")]
EVAL_PROMPT = 'Read the heading text in this image. Output JSON: {"text": "..."}'
EVAL_EXPECT = {"peru.png": "DAY 6: PERU'S KIDS", "ocr_test.png": "SIGLIP-HD 2026"}


def collate(proc, img_path, target, prompt, answer_override=None):
    img = Image.open(img_path).convert("RGB")
    if RES and max(img.size) > RES:
        s = RES / max(img.size)
        img = img.resize((max(1, int(img.size[0] * s)), max(1, int(img.size[1] * s))), Image.LANCZOS)
    answer = answer_override if answer_override else json.dumps({"text": target}, ensure_ascii=False)
    msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "text", "text": prompt}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    full = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    prompt_only = proc.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
    enc = proc(text=[full], images=[img], return_tensors="pt", padding=False)
    enc_p = proc(text=[prompt_only], images=[img], return_tensors="pt", padding=False)
    labels = enc["input_ids"].clone()
    labels[:, : enc_p["input_ids"].shape[1]] = -100
    enc["labels"] = labels
    return enc


def evaluate(proc, model):
    """靶图贪心生成，检查是否从乱码变成正确文字。"""
    model.eval()
    out = {}
    for p in EVAL_IMGS:
        img = Image.open(p).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": EVAL_PROMPT}]}]
        x = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                     return_dict=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            g = model.generate(**x, max_new_tokens=64, do_sample=False,
                               repetition_penalty=1.1)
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

    # 1) align2 r400 merger 权重
    ck = torch.load(MERGER, map_location="cpu", weights_only=False)
    mm, mu = model.load_state_dict(ck, strict=False)
    print("merger loaded: %d keys | missing %d unexpected %d" % (len(ck), len(mm), len(mu)), flush=True)

    # 2) 安装 gated 分支
    installed = install_merger_variant(model, "gated_residual", expand=GATED_EXPAND,
                                       hidden_size=1152, out_hidden_size=4096, merge_size=2)
    if GATED_MERGER_CKPT and os.path.isfile(GATED_MERGER_CKPT):
        gs = torch.load(GATED_MERGER_CKPT, map_location="cpu", weights_only=False)
        gm, gu = model.load_state_dict(gs, strict=False)
        print("gated resumed: %d keys | missing %d unexpected %d" % (len(gs), len(gm), len(gu)), flush=True)

    # 3) 冻结全部参数，只解冻 gated 分支（LLM 权重一格不动）
    n_all = 0
    for p in model.parameters():
        p.requires_grad_(False)
        n_all += p.numel()
    gated = unfreeze_gated(installed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == 12 and all(p.numel() for p in trainable)
    print("FROZEN all=%.3fB | TRAINABLE gated only=%.3fM (12 tensors)" %
          (n_all / 1e9, sum(p.numel() for p in trainable) / 1e6), flush=True)

    if GRAD_CKPT:
        # 关键：不能对整个 model 开 checkpointing——ViT 全冻结，但其 conv 仍会在
        # recompute 时走 slow_conv2d_backward_cuda，触发 ROCm 10.2 MIOpen 坏内核
        # (hipErrorLaunchFailure, step6 实测)。只对 language_model 开，ViT 正常前向。
        lm = model.model.language_model
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        print("gradient checkpointing ON (language_model only, ViT excluded)", flush=True)
    model.config.use_cache = False
    model.train()

    # 4) 数据三池
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    tp = [r for r in rows if r.get("category") == "heading" or r.get("source") in ("text", "anchor")]
    ng = [r for r in rows if r.get("source") == "negative" or r.get("category") in ("landscape", "objects")]
    vq = [r for r in rows if r.get("category") == "vqa" or r.get("source") in ("vqa_docvqa", "vqa_scene")]
    assert tp and ng and vq, (len(tp), len(ng), len(vq))
    print("pools text=%d neg=%d vqa=%d | probs %.3f/%.3f/%.3f" %
          (len(tp), len(ng), len(vq), TEXT_PROB, NEG_PROB, 1 - TEXT_PROB - NEG_PROB), flush=True)

    opt = torch.optim.AdamW(trainable, lr=LR)
    log = []
    t0 = time.time()
    for step in range(1, STEPS + 1):
        opt.zero_grad(set_to_none=True)
        losses = []
        for j in range(ACC):
            u = random.random()
            r = random.choice(tp if u < TEXT_PROB else (ng if u < TEXT_PROB + NEG_PROB else vq))
            enc = collate(proc, r["image"], r.get("text", r.get("answer", "")),
                          r.get("prompt") or EVAL_PROMPT, r.get("answer"))
            enc = {k: v.to("cuda") for k, v in enc.items()}
            out = model(**enc)
            (out.loss / ACC).backward()
            losses.append(out.loss.item())
        gn = torch.nn.utils.clip_grad_norm_(trainable, CLIP)
        opt.step()
        rec = {"step": step, "loss": round(sum(losses) / len(losses), 4),
               "gnorm": round(float(gn), 4), "lr": LR, "sec": round(time.time() - t0, 1)}
        log.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    torch.save(collect_gated_state(installed), os.path.join(OUT, "gated_merger.pt"))
    ev = evaluate(proc, model)
    cfg = dict(base=BASE, merger=MERGER, data=DATA, steps=STEPS, acc=ACC, lr=LR,
               expand=GATED_EXPAND, res=RES, grad_ckpt=GRAD_CKPT, seed=SEED,
               text_prob=TEXT_PROB, neg_prob=NEG_PROB,
               trainable_m=sum(p.numel() for p in trainable) / 1e6)
    with open(os.path.join(OUT, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"cfg": cfg, "log": log, "eval": ev}, f, ensure_ascii=False, indent=2)
    print("saved ->", OUT, flush=True)


if __name__ == "__main__":
    main()
