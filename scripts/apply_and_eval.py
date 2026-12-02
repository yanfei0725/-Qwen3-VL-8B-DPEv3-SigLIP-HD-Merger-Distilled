"""把对齐后的 merger 套回 SigLIP-HD 版 checkpoint：
  1) 打补丁并跑 OCR 验收（旧 vs 新）
  2) BAKE=1 时固化成独立目录（3 个 shard 硬链，shard4 重写）
"""
import os, sys, json, gc, shutil
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from safetensors.torch import load_file, save_file

BASE = os.environ.get("BASE", "./Qwen3-VL-8B-DPEv3-SigLIP-HD")
CKPT = os.environ.get("CKPT", "./mergers.pt")
DST = os.environ.get("DST", BASE + "-aligned")
OUT = os.environ.get("TEST_OUT", "./out/gen_test")
PROMPT = "Read all the text in this image verbatim, then describe what you see in one sentence."


def make_tests():
    os.makedirs(OUT, exist_ok=True)
    specs = {
        "ocr_test.png": [((30, 30), "SIGLIP-HD 2026", 64),
                         ((30, 140), "Order No. QV-8841-XB  |  Invoice Total: 1,284.50 CNY", 22),
                         ((30, 200), "Bryan / HOOKA (small font)", 22),
                         ((30, 260), "仓库：深圳市南山区科技园 3 号楼 12 层", 22)],
        "peru.png": [((40, 40), "DAY 6", 80),
                     ((40, 160), "PERU'S KIDS", 56),
                     ((40, 260), "Lima, 2,140 m altitude", 24),
                     ((40, 320), "photo by M. Alvarez", 20)],
    }
    for name, items in specs.items():
        p = os.path.join(OUT, name)
        if os.path.exists(p):
            continue
        img = Image.new("RGB", (896, 400), "white")
        d = ImageDraw.Draw(img)
        for (xy, txt, size) in items:
            try:
                f = ImageFont.truetype("arial.ttf", size)
            except Exception:
                f = ImageFont.load_default()
            d.text(xy, txt, fill="black", font=f)
        img.save(p)
    return [os.path.join(OUT, n) for n in specs]


def gen(model, proc, path):
    msgs = [{"role": "user", "content": [{"type": "image", "image": Image.open(path).convert("RGB")},
                                         {"type": "text", "text": PROMPT}]}]
    inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                      return_dict=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=100, do_sample=False)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def main():
    tests = make_tests()
    proc = AutoProcessor.from_pretrained(BASE)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True).eval()

    print("=== before (SigLIP-HD, 原 merger) ===", flush=True)
    before = {os.path.basename(t): gen(model, proc, t) for t in tests}
    for k, v in before.items():
        print(f"[{k}]\n{v}\n", flush=True)

    ckpt = torch.load(CKPT, map_location="cpu")
    sd = {("model.visual." + k.split("model.visual.", 1)[1]) if k.startswith("model.visual.") else k: v
          for k, v in ckpt.items()}
    res = model.load_state_dict(sd, strict=False)
    consumed = sum(1 for k in sd if k not in res.unexpected_keys)
    print(f"merger patch: {consumed}/{len(sd)} keys applied, unexpected={len(res.unexpected_keys)}, "
          f"missing={len(res.missing_keys)}", flush=True)

    print("=== after (aligned merger) ===", flush=True)
    after = {os.path.basename(t): gen(model, proc, t) for t in tests}
    for k, v in after.items():
        print(f"[{k}]\n{v}\n", flush=True)

    with open(os.path.join(OUT, "align_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"before": before, "after": after}, f, ensure_ascii=False, indent=1)

    if os.environ.get("BAKE") == "1":
        print("=== baking new checkpoint ===", flush=True)
        os.makedirs(DST, exist_ok=True)
        src4 = os.path.join(BASE, "model-00004-of-00004.safetensors")
        sd4 = load_file(src4)
        for k, v in sd.items():
            sd4[k] = v.to(torch.bfloat16)
        save_file({k: v.contiguous() for k, v in sd4.items()},
                  os.path.join(DST, "model-00004-of-00004.safetensors"), metadata={"format": "pt"})
        for f in os.listdir(BASE):
            if f == "model-00004-of-00004.safetensors":
                continue
            s, d = os.path.join(BASE, f), os.path.join(DST, f)
            if os.path.exists(d):
                continue
            if f.endswith(".safetensors") and f.startswith("model-0000"):
                os.link(s, d)
            else:
                shutil.copy2(s, d)
        log = os.environ.get("TRAIN_LOG", "")
        if log and os.path.exists(log):
            shutil.copy2(log, os.path.join(DST, "ALIGN_TRAIN_LOG.json"))
        print("baked ->", DST, flush=True)


if __name__ == "__main__":
    main()
