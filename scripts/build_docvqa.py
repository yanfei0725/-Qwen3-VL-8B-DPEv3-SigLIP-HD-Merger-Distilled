"""把 DocVQA parquet 转成端到端训练用的 jsonl（真实扫描文档图文对）。
- 质量筛：答案非空且 <=60 字符、图像可解码、短边 >=400
- 每页只保留一条 QA，避免同图重复
- 按 question_types 分组（场景），组间轮转采样，不混池
- 统一缩放到长边 768，存 JPEG
"""
import sys, os, io, json, glob, random, collections

import pyarrow.parquet as pq
from PIL import Image

SRC = os.environ.get("PARQUET_DIR", "./data/docvqa/parquet")   # *.parquet shards
OUT = os.environ.get("OUT", "./data/docvqa")                       # -> img/ + train.jsonl + val.jsonl
N_TRAIN = int(os.environ.get("N_TRAIN", "2400"))
N_VAL = int(os.environ.get("N_VAL", "200"))
MAXSIDE = 768
os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
random.seed(7)


def rows():
    for f in sorted(glob.glob(os.path.join(SRC, "*.parquet"))):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=256, columns=["question", "answers", "image", "docId", "question_types", "data_split", "ucsf_document_id", "ucsf_document_page_no"]):
            for r in batch.to_pylist():
                yield r


def main():
    seen = set()
    groups = collections.defaultdict(list)
    kept = rej = 0
    for r in rows():
        ans = (r["answers"] or [""])[0].strip()
        q = (r["question"] or "").strip()
        if not q or not ans or len(ans) > 60:
            rej += 1
            continue
        key = (r["docId"], r.get("ucsf_document_page_no"))
        if key in seen:
            rej += 1
            continue
        raw = (r["image"] or {}).get("bytes")
        if not raw:
            rej += 1
            continue
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            rej += 1
            continue
        if min(img.size) < 400:
            rej += 1
            continue
        w, h = img.size
        s = MAXSIDE / max(w, h)
        if s < 1:
            img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
        seen.add(key)
        kept += 1
        g = (r["question_types"] or ["other"])[0]
        groups[g].append({"img": img, "q": q, "a": ans, "doc": r["ucsf_document_id"],
                          "split": r["data_split"], "group": g})

    print("kept", kept, "rejected", rej, "groups", {k: len(v) for k, v in groups.items()}, flush=True)

    # 组间轮转，保证每个场景都有
    order = [k for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))]
    pool, idx = [], {k: 0 for k in order}
    while len(pool) < N_TRAIN + N_VAL and any(idx[k] < len(groups[k]) for k in order):
        for k in order:
            if idx[k] < len(groups[k]):
                pool.append(groups[k][idx[k]])
                idx[k] += 1
                if len(pool) >= N_TRAIN + N_VAL:
                    break
    random.shuffle(pool)
    train, val = pool[:N_TRAIN], pool[N_TRAIN:N_TRAIN + N_VAL]

    def dump(rows, name):
        out = []
        for i, r in enumerate(rows):
            p = os.path.join(OUT, "img", f"{name}_{i:05d}.jpg")
            r["img"].save(p, quality=92)
            out.append({"image": p,
                        "prompt": "Read the document image carefully, then answer the question.\nQuestion: " + r["q"],
                        "text": r["a"], "group": r["group"], "doc": r["doc"]})
        with open(os.path.join(OUT, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for x in out:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        c = collections.Counter(x["group"] for x in out)
        print(name, len(out), dict(c), flush=True)

    dump(train, "train")
    dump(val, "val")
    print("done ->", OUT)


if __name__ == "__main__":
    main()
