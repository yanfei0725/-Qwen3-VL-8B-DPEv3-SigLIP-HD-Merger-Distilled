"""严格 JSON 输出推理通道：system prompt 锁定 + 贪心解码 + stop_strings + 正则/解码器兜底清洗。

用法：
  python infer_json.py img1.png img2.png
  MERGERS=./mergers.pt ADAPTER=./lora_adapter python infer_json.py a.png
"""
import os, re, sys, json, ast, time
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

BASE = os.environ.get("BASE", "./Qwen3-VL-8B-DPEv3-SigLIP-HD")
MERGERS = os.environ.get("MERGERS", "")
ADAPTER = os.environ.get("ADAPTER", "")
MAXNEW = int(os.environ.get("MAXNEW", "256"))

SYSTEM = ("你是一个只输出纯 JSON 的 API 接口。你绝对不能输出任何解释性文字，"
          "不能使用 ```json 代码块包裹，不能有换行之外的任何多余字符。"
          "你的输出必须直接以 { 开头，以 } 结尾。")
USER = ("提取图中文字、物体和动作，输出包含 text, objects, action 三个键的 JSON。"
        'text 为图中所有可见文字的原文，objects 为物体列表，action 为一句话动作描述。')


def load():
    proc = AutoProcessor.from_pretrained(BASE)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True).eval()
    if MERGERS:
        ck = torch.load(MERGERS, map_location="cpu")
        prefix = {"merger": "model.visual.merger",
                  **{f"deepstack{i}": f"model.visual.deepstack_merger_list.{i}" for i in range(3)}}
        sd = {}
        for k, v in ck.items():
            if k in prefix:
                for kk, vv in v.items():
                    sd[f"{prefix[k]}.{kk}"] = vv.to(torch.bfloat16)
            else:
                sd[k] = v
        res = model.load_state_dict(sd, strict=False)
        print(f"[mergers] applied {len(sd) - len(res.unexpected_keys)}/{len(sd)} keys", flush=True)
    if ADAPTER:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER).eval()
        print(f"[lora] loaded {ADAPTER}", flush=True)
    return model, proc


def generate(model, proc, path):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image", "image": Image.open(path).convert("RGB")},
                                         {"type": "text", "text": USER}]}]
    inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                      return_dict=True, return_tensors="pt").to("cuda")
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAXNEW, do_sample=False,
                             repetition_penalty=1.05,
                             stop_strings=["```", "<|im_end|>"], tokenizer=proc.tokenizer)
    dt = time.time() - t0
    new = out[:, inputs["input_ids"].shape[1]:]
    raw = proc.batch_decode(new, skip_special_tokens=True)[0]
    return raw, new.shape[1], dt


def extract_json(raw: str):
    """先严格解析，失败才做温和修复（不会像 replace("'", '"') 那样毁掉 PERU'S）。"""
    s = raw.strip()
    s = re.sub(r"^\s*```(?:json)?", "", s)
    s = re.sub(r"```\s*$", "", s).strip()
    i = s.find("{")
    if i < 0:
        return {"error": "No JSON found", "raw": raw}
    s = s[i:]
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(s)
        return obj
    except json.JSONDecodeError:
        pass
    t = (s.replace("“", '"').replace("”", '"')
          .replace("‘", "'").replace("’", "'")
          .replace("：", ":").replace("，", ","))
    t = re.sub(r",\s*([}\]])", r"\1", t)          # 尾逗号
    try:
        obj, _ = dec.raw_decode(t)
        return obj
    except json.JSONDecodeError:
        pass
    if t.count('"') < 2:                           # 全程单引号才替换
        t2 = re.sub(r",\s*([}\]])", r"\1", t.replace("'", '"'))
        try:
            obj, _ = dec.raw_decode(t2)
            return obj
        except json.JSONDecodeError:
            pass
    try:
        v = ast.literal_eval(t)
        if isinstance(v, dict):
            return v
    except Exception:
        pass
    return {"error": "Invalid JSON", "raw": t}


def main():
    files = sys.argv[1:]
    if not files:
        files = []
    model, proc = load()
    for f in files:
        raw, ntok, dt = generate(model, proc, f)
        obj = extract_json(raw)
        print(f"\n=== {os.path.basename(f)}  ({ntok} tok / {dt:.1f}s) ===")
        print("--- raw ---")
        print(raw)
        print("--- parsed ---")
        print(json.dumps(obj, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
