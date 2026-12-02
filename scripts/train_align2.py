"""Merger 纯特征对齐（无 LLM、无 CE、无梯度检查点）

Teacher: 原版 Qwen3-VL 视觉塔（SigLIP2 + 原生 merger）的 post-merger 输出
Student: SigLIP-HD 视觉塔 + 可训练 merger（4 个，teacher 热启动）

两个塔全程 no_grad（参数冻结），梯度只落在 4 个 merger 上 → 显存 <2GB 权重级，batch 可开大。
Loss = MSE + 0.5*(1-cos) + 0.3*方差差  （末项专治上次的特征压扁）
"""
import os, json, time, random
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionModel, get_vision_interpolation_indices_and_weights,
    get_vision_position_ids, get_vision_attention_seqlens)
from safetensors.torch import load_file

SRC = os.environ.get("BASE_MODEL", "")   # original Qwen3-VL (teacher) snapshot
SIG = os.environ.get("SIGLIP_HD", "")    # SigLIP-HD weights
DATA = os.environ.get("DATA", "./data/docvqa/img")
OUTDIR = os.environ.get("OUT", "./out/align2")
os.makedirs(OUTDIR, exist_ok=True)

STEPS = int(os.environ.get("STEPS", "2000"))
BS = int(os.environ.get("BS", "16"))
LR = float(os.environ.get("LR", "2e-4"))
RES = int(os.environ.get("RES", "512"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "250"))


def build_siglip_table():
    sig = load_file(SIG)
    rep = {}
    pe = sig["vision_model.embeddings.position_embedding.weight"].float()
    p = pe.reshape(1, 32, 32, -1).permute(0, 3, 1, 2)
    p = F.interpolate(p, size=(48, 48), mode="bicubic", align_corners=False)
    rep["pos_embed.weight"] = p.permute(0, 2, 3, 1).reshape(48 * 48, -1)
    w = sig["vision_model.embeddings.patch_embedding.weight"].float()
    rep["patch_embed.proj.weight"] = w.unsqueeze(2).repeat(1, 1, 2, 1, 1) / 2.0
    rep["patch_embed.proj.bias"] = sig["vision_model.embeddings.patch_embedding.bias"]
    for i in range(27):
        p = f"vision_model.encoder.layers.{i}."; q = f"blocks.{i}."
        rep[q + "attn.qkv.weight"] = torch.cat([sig[p + "self_attn.q_proj.weight"],
                                                sig[p + "self_attn.k_proj.weight"],
                                                sig[p + "self_attn.v_proj.weight"]], 0)
        rep[q + "attn.qkv.bias"] = torch.cat([sig[p + "self_attn.q_proj.bias"],
                                              sig[p + "self_attn.k_proj.bias"],
                                              sig[p + "self_attn.v_proj.bias"]], 0)
        rep[q + "attn.proj.weight"] = sig[p + "self_attn.out_proj.weight"]
        rep[q + "attn.proj.bias"] = sig[p + "self_attn.out_proj.bias"]
        rep[q + "mlp.linear_fc1.weight"] = sig[p + "mlp.fc1.weight"]
        rep[q + "mlp.linear_fc1.bias"] = sig[p + "mlp.fc1.bias"]
        rep[q + "mlp.linear_fc2.weight"] = sig[p + "mlp.fc2.weight"]
        rep[q + "mlp.linear_fc2.bias"] = sig[p + "mlp.fc2.bias"]
        rep[q + "norm1.weight"] = sig[p + "layer_norm1.weight"]
        rep[q + "norm1.bias"] = sig[p + "layer_norm1.bias"]
        rep[q + "norm2.weight"] = sig[p + "layer_norm2.weight"]
        rep[q + "norm2.bias"] = sig[p + "layer_norm2.bias"]
    return rep


def run_tower(vis, pv, grid, want_deepstack=True):
    interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=vis.num_grid_per_side, mode=vis.interpolation_mode,
        align_corners=vis.interpolation_align_corners,
        spatial_merge_size=vis.config.spatial_merge_size, kwargs={})
    pos_ids = get_vision_position_ids(grid, vis.config.spatial_merge_size, kwargs={})
    cu, mx = get_vision_attention_seqlens(grid, vis.config, kwargs={})
    h = vis.patch_embed(pv)
    pos = (vis.pos_embed(interp_idx) * interp_w[:, :, None]).sum(1)
    h = h + pos.to(h.dtype)
    pe = vis.rotary_pos_emb(h, pos_ids)
    h = h.reshape(h.shape[0], -1)
    feats = {}
    for i, blk in enumerate(vis.blocks):
        h = blk(h, cu_seqlens=cu, max_seqlen=mx, position_embeddings=pe)
        if want_deepstack and i in vis.deepstack_visual_indexes:
            feats[i] = h
    return h, [feats[i] for i in vis.deepstack_visual_indexes]


def load_imgs(paths, res):
    """固定 res×res 正方形：避免 ROCm 按形状重复编译内核（这是之前每步几秒甚至几十秒的真凶）"""
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((res, res), Image.LANCZOS)
        out.append(im)
    return out


def batch_feats(teacher, student, proc, imgs, dev, dtype):
    inputs = proc.image_processor(images=imgs, return_tensors="pt")
    pv = inputs["pixel_values"].to(dev, dtype)
    grid = inputs["image_grid_thw"].to(dev)
    with torch.no_grad():
        th_h, th_deep_in = run_tower(teacher, pv, grid)
        th_main = teacher.merger(th_h)
        th_deep = [m(f) for m, f in zip(teacher.deepstack_merger_list, th_deep_in)]
        st_h, st_deep_in = run_tower(student, pv, grid)
    # merger 前向必须在 no_grad 之外，否则 loss 没有 grad_fn
    st_main = student.merger(st_h)
    st_deep = [m(f) for m, f in zip(student.deepstack_merger_list, st_deep_in)]
    return st_main, st_deep, th_main, th_deep


def crit(a, b):
    a, b = a.float(), b.float()
    mse = F.mse_loss(a, b)
    cos = (1 - F.cosine_similarity(a, b, dim=-1)).mean()
    var = F.l1_loss(a.std(dim=(0, 1)), b.std(dim=(0, 1)))
    return mse + 0.5 * cos + 0.3 * var, mse.item(), cos.item(), var.item()


def main():
    cfg = Qwen3VLConfig.from_pretrained(SRC)
    vcfg = cfg.vision_config
    dtype, dev = torch.bfloat16, "cuda"

    teacher = Qwen3VLVisionModel(vcfg).to(dev, dtype).eval()
    sd = load_file(os.path.join(SRC, "model-00004-of-00004.safetensors"))
    vis_sd = {k[len("model.visual."):]: v for k, v in sd.items() if k.startswith("model.visual.")}
    miss, unexp = teacher.load_state_dict(vis_sd, strict=False)
    print("teacher:", "missing", len(miss), "unexpected", len(unexp), flush=True)

    student = Qwen3VLVisionModel(vcfg).to(dev, dtype).eval()
    rep = build_siglip_table()
    stu_sd = student.state_dict()
    with torch.no_grad():
        for k, v in rep.items():
            stu_sd[k].copy_(v.to(stu_sd[k].dtype))
    del stu_sd
    student.merger.load_state_dict(teacher.merger.state_dict())
    for i, m in enumerate(student.deepstack_merger_list):
        m.load_state_dict(teacher.deepstack_merger_list[i].state_dict())
    print("student <- SigLIP-HD tensors:", len(rep), "| mergers hot-started", flush=True)

    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in student.parameters():
        p.requires_grad_(False)
    train_params = []
    for mod in [student.merger, *student.deepstack_merger_list]:
        for p in mod.parameters():
            p.requires_grad_(True)
            train_params.append(p)
    print("trainable: %.2fM" % (sum(p.numel() for p in train_params) / 1e6), flush=True)

    opt = torch.optim.AdamW(train_params, lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.05)

    proc = AutoProcessor.from_pretrained(SRC)
    files = sorted(f for f in os.listdir(DATA) if f.lower().endswith((".jpg", ".png")))
    random.seed(1); random.shuffle(files)
    eval_files = files[:64]
    train_files = files[64:]
    print("images: train", len(train_files), "heldout", len(eval_files), flush=True)

    log, t0 = [], time.time()
    opt.zero_grad(set_to_none=True)
    for step in range(1, STEPS + 1):
        paths = [os.path.join(DATA, f) for f in random.sample(train_files, BS)]
        st_main, st_deep, th_main, th_deep = batch_feats(
            teacher, student, proc, load_imgs(paths, RES), dev, dtype)

        l_main, mse_m, cos_m, var_m = crit(st_main, th_main)
        l_deep = sum(crit(s, t)[0] for s, t in zip(st_deep, th_deep)) / 3
        loss = l_main + 0.5 * l_deep

        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

        if step % 20 == 0 or step == 1:
            rec = dict(step=step, loss=round(loss.item(), 4), mse=round(mse_m, 4),
                       cos=round(cos_m, 4), var=round(var_m, 5),
                       sec=round(time.time() - t0, 1), s_per_step=round((time.time() - t0) / step, 3))
            log.append(rec); print(json.dumps(rec), flush=True)

        if step % EVAL_EVERY == 0 or step == STEPS:
            with torch.inference_mode():
                a, _, b, _ = batch_feats(teacher, student, proc,
                                          load_imgs([os.path.join(DATA, f) for f in eval_files[:BS]], RES), dev, dtype)
                ev = dict(step=step,
                          cos=round(F.cosine_similarity(a.float(), b.float(), dim=-1).mean().item(), 4),
                          std_ratio=round((a.float().std() / b.float().std()).item(), 4))
            log.append({"eval": ev}); print("[EVAL]", json.dumps(ev), flush=True)

    ckpt = {}
    for name, mod in [("merger", student.merger)] + \
                     [(f"deepstack_merger_list.{i}", m) for i, m in enumerate(student.deepstack_merger_list)]:
        for k, v in mod.state_dict().items():
            ckpt[f"model.visual.{name}.{k}"] = v.detach().to(torch.bfloat16).cpu()
    torch.save(ckpt, os.path.join(OUTDIR, "merger_aligned2.pt"))
    json.dump(log, open(os.path.join(OUTDIR, "train_log.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved ->", OUTDIR, "tensors", len(ckpt), flush=True)


if __name__ == "__main__":
    main()
