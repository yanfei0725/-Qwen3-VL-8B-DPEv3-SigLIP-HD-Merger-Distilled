"""把 Qwen3-VL 的视觉塔无缝替换为 SigLIP-HD (siglip2-so400m-patch16-512)。

只替换 encoder（patch_embed / pos_embed / 27 个 block），
merger、deepstack_merger_list 与语言模型保持原样。
"""
import json, os, shutil
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

SRC = os.environ.get("SRC_MODEL", "")   # base Qwen3-VL snapshot dir
SIG = os.environ.get("SIGLIP_HD", "")    # SigLIP-HD model.safetensors
DST = os.environ.get("DST_MODEL", "./Qwen3-VL-8B-DPEv3-SigLIP-HD")

NUM_LAYERS = 27
POS_SRC, POS_DST = 32, 48     # SigLIP 512/16=32 ; Qwen3-VL pos_embed 2304=48*48


def main():
    os.makedirs(DST, exist_ok=True)
    print("loading siglip-hd ...")
    sig = load_file(SIG)

    print("loading qwen shard-4 ...")
    sd = load_file(os.path.join(SRC, "model-00004-of-00004.safetensors"))
    report = {"num_layers": NUM_LAYERS, "tensors_replaced": 0, "mapping": {}}

    def put(name, tensor, note):
        assert name in sd, f"missing target {name}"
        old = sd[name].shape
        assert tuple(old) == tuple(tensor.shape), f"shape mismatch {name}: {tuple(old)} vs {tuple(tensor.shape)}"
        sd[name] = tensor.to(torch.bfloat16).contiguous()
        report["tensors_replaced"] += 1
        report["mapping"][name] = {"from": note, "shape": list(old)}

    # ---- patch embedding: 2D conv -> 3D conv(T=2)，两帧求和，故除 2 ----
    w = sig["vision_model.embeddings.patch_embedding.weight"].float()      # (1152,3,16,16)
    w3d = w.unsqueeze(2).repeat(1, 1, 2, 1, 1) / 2.0                        # (1152,3,2,16,16)
    put("model.visual.patch_embed.proj.weight", w3d, "embeddings.patch_embedding.weight /2")
    put("model.visual.patch_embed.proj.bias", sig["vision_model.embeddings.patch_embedding.bias"],
        "embeddings.patch_embedding.bias")

    # ---- 位置编码：32x32 -> 48x48 双三次插值 ----
    pe = sig["vision_model.embeddings.position_embedding.weight"].float()   # (1024,1152)
    pe = pe.reshape(1, POS_SRC, POS_SRC, -1).permute(0, 3, 1, 2)            # (1,C,32,32)
    pe = F.interpolate(pe, size=(POS_DST, POS_DST), mode="bicubic", align_corners=False)
    pe = pe.permute(0, 2, 3, 1).reshape(POS_DST * POS_DST, -1)
    put("model.visual.pos_embed.weight", pe, "position_embedding.weight bicubic 32x32->48x48")

    # ---- 27 个 block ----
    for i in range(NUM_LAYERS):
        p = f"vision_model.encoder.layers.{i}."
        q = f"model.visual.blocks.{i}."
        qkv_w = torch.cat([sig[p + "self_attn.q_proj.weight"],
                           sig[p + "self_attn.k_proj.weight"],
                           sig[p + "self_attn.v_proj.weight"]], dim=0)
        qkv_b = torch.cat([sig[p + "self_attn.q_proj.bias"],
                           sig[p + "self_attn.k_proj.bias"],
                           sig[p + "self_attn.v_proj.bias"]], dim=0)
        put(q + "attn.qkv.weight", qkv_w, p + "self_attn.[q,k,v]_proj.weight concat")
        put(q + "attn.qkv.bias", qkv_b, p + "self_attn.[q,k,v]_proj.bias concat")
        put(q + "attn.proj.weight", sig[p + "self_attn.out_proj.weight"], p + "self_attn.out_proj.weight")
        put(q + "attn.proj.bias", sig[p + "self_attn.out_proj.bias"], p + "self_attn.out_proj.bias")
        put(q + "mlp.linear_fc1.weight", sig[p + "mlp.fc1.weight"], p + "mlp.fc1.weight")
        put(q + "mlp.linear_fc1.bias", sig[p + "mlp.fc1.bias"], p + "mlp.fc1.bias")
        put(q + "mlp.linear_fc2.weight", sig[p + "mlp.fc2.weight"], p + "mlp.fc2.weight")
        put(q + "mlp.linear_fc2.bias", sig[p + "mlp.fc2.bias"], p + "mlp.fc2.bias")
        put(q + "norm1.weight", sig[p + "layer_norm1.weight"], p + "layer_norm1.weight")
        put(q + "norm1.bias", sig[p + "layer_norm1.bias"], p + "layer_norm1.bias")
        put(q + "norm2.weight", sig[p + "layer_norm2.weight"], p + "layer_norm2.weight")
        put(q + "norm2.bias", sig[p + "layer_norm2.bias"], p + "layer_norm2.bias")

    report["unused_siglip_tensors"] = [
        k for k in sig if k.startswith("vision_model.head") or k == "vision_model.post_layernorm.weight"
        or k == "vision_model.post_layernorm.bias"]

    print(f"replaced {report['tensors_replaced']} tensors -> {os.path.basename(DST)}")
    assert report["tensors_replaced"] == 2 + 1 + NUM_LAYERS * 12, report["tensors_replaced"]

    # ---- 落盘：shard4 重写，其余文件复制/硬链 ----
    out_shard4 = os.path.join(DST, "model-00004-of-00004.safetensors")
    save_file({k: v.contiguous() for k, v in sd.items()}, out_shard4, metadata={"format": "pt"})
    print("written", out_shard4, f"{os.path.getsize(out_shard4)/2**30:.2f} GB")

    for f in os.listdir(SRC):
        dst_p = os.path.join(DST, f)
        src_p = os.path.join(SRC, f)
        if f == "model-00004-of-00004.safetensors" or os.path.exists(dst_p):
            continue
        if f.startswith("model-0000") and f.endswith(".safetensors"):
            os.link(src_p, dst_p)          # 硬链，不额外占空间
        else:
            shutil.copy2(src_p, dst_p)

    with open(os.path.join(DST, "SWAP_INFO.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print("done")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# In-memory variant, for people who already loaded the base model:
#
#   from scripts.swap_vision_siglip_hd import swap
#   swap(model, "LiheYoung/SigLIP-HD")       # HF id, a .safetensors file, or a dir
#
# Replaces the 327 vision-tower tensors of `model` in place. Returns the count.
# ---------------------------------------------------------------------------
def build_mapping(sig):
    """SigLIP-HD tensors -> {qwen_param_name: tensor} (all 327 of them)."""
    m = {}
    w = sig["vision_model.embeddings.patch_embedding.weight"].float()
    m["model.visual.patch_embed.proj.weight"] = w.unsqueeze(2).repeat(1, 1, 2, 1, 1) / 2.0
    m["model.visual.patch_embed.proj.bias"] = sig["vision_model.embeddings.patch_embedding.bias"]
    pe = sig["vision_model.embeddings.position_embedding.weight"].float()
    pe = pe.reshape(1, POS_SRC, POS_SRC, -1).permute(0, 3, 1, 2)
    pe = F.interpolate(pe, size=(POS_DST, POS_DST), mode="bicubic", align_corners=False)
    m["model.visual.pos_embed.weight"] = pe.permute(0, 2, 3, 1).reshape(POS_DST * POS_DST, -1)
    for i in range(NUM_LAYERS):
        p, q = f"vision_model.encoder.layers.{i}.", f"model.visual.blocks.{i}."
        m[q + "attn.qkv.weight"] = torch.cat([sig[p + "self_attn.q_proj.weight"],
                                              sig[p + "self_attn.k_proj.weight"],
                                              sig[p + "self_attn.v_proj.weight"]], 0)
        m[q + "attn.qkv.bias"] = torch.cat([sig[p + "self_attn.q_proj.bias"],
                                            sig[p + "self_attn.k_proj.bias"],
                                            sig[p + "self_attn.v_proj.bias"]], 0)
        m[q + "attn.proj.weight"] = sig[p + "self_attn.out_proj.weight"]
        m[q + "attn.proj.bias"] = sig[p + "self_attn.out_proj.bias"]
        m[q + "mlp.linear_fc1.weight"] = sig[p + "mlp.fc1.weight"]
        m[q + "mlp.linear_fc1.bias"] = sig[p + "mlp.fc1.bias"]
        m[q + "mlp.linear_fc2.weight"] = sig[p + "mlp.fc2.weight"]
        m[q + "mlp.linear_fc2.bias"] = sig[p + "mlp.fc2.bias"]
        m[q + "norm1.weight"] = sig[p + "layer_norm1.weight"]
        m[q + "norm1.bias"] = sig[p + "layer_norm1.bias"]
        m[q + "norm2.weight"] = sig[p + "layer_norm2.weight"]
        m[q + "norm2.bias"] = sig[p + "layer_norm2.bias"]
    return m


def swap(model, siglip_hd_path):
    if os.path.isdir(siglip_hd_path):
        path = os.path.join(siglip_hd_path, "model.safetensors")
    elif siglip_hd_path.endswith(".safetensors"):
        path = siglip_hd_path
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(siglip_hd_path, "model.safetensors")
    mapping = build_mapping(load_file(path))
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in mapping.items():
            params[k].copy_(v.to(params[k].dtype).reshape(params[k].shape))
    return len(mapping)
