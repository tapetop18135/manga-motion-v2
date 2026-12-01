"""Magi v2 panel detection (adapted from manga-motion/service/panel_detector) — runs with ComfyUI's embedded Python.
Usage: python_embeded\python.exe scripts\magi_panels.py OUT_DIR IMG [IMG...]
Writes OUT_DIR/<stem>.json with panels in Magi reading order (+ text boxes), and crops OUT_DIR/<stem>_pNN.png."""
import json, os, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "pylibs"))
import numpy as np
from PIL import Image
import torch

def _remap(ckpt):
    simple = [("backbone.conv_encoder.model.", "backbone.model."), (".sa_v_proj.", ".self_attn.v_proj."),
              (".sa_qcontent_proj.", ".self_attn.q_content_proj."), (".sa_qpos_proj.", ".self_attn.q_pos_proj."),
              (".sa_kcontent_proj.", ".self_attn.k_content_proj."), (".sa_kpos_proj.", ".self_attn.k_pos_proj."),
              (".self_attn.out_proj.", ".self_attn.o_proj."), (".encoder_attn.out_proj.", ".encoder_attn.o_proj."),
              (".ca_qcontent_proj.", ".encoder_attn.q_content_proj."), (".ca_qpos_sine_proj.", ".encoder_attn.q_pos_sine_proj."),
              (".ca_qpos_proj.", ".encoder_attn.q_pos_proj."), (".ca_v_proj.", ".encoder_attn.v_proj."),
              (".ca_kpos_proj.", ".encoder_attn.k_pos_proj."), (".ca_kcontent_proj.", ".encoder_attn.k_content_proj.")]
    def rn(k):
        k = re.sub(r'(backbone\.model)\.conv1\.', r'\1.embedder.embedder.convolution.', k)
        k = re.sub(r'(backbone\.model)\.bn1\.', r'\1.embedder.embedder.normalization.', k)
        k = re.sub(r'(backbone\.model)\.layer(\d+)\.0\.downsample\.0\.', lambda m: f'{m.group(1)}.encoder.stages.{int(m.group(2))-1}.layers.0.shortcut.convolution.', k)
        k = re.sub(r'(backbone\.model)\.layer(\d+)\.0\.downsample\.1\.', lambda m: f'{m.group(1)}.encoder.stages.{int(m.group(2))-1}.layers.0.shortcut.normalization.', k)
        k = re.sub(r'(backbone\.model)\.layer(\d+)\.(\d+)\.conv(\d+)\.', lambda m: f'{m.group(1)}.encoder.stages.{int(m.group(2))-1}.layers.{m.group(3)}.layer.{int(m.group(4))-1}.convolution.', k)
        k = re.sub(r'(backbone\.model)\.layer(\d+)\.(\d+)\.bn(\d+)\.', lambda m: f'{m.group(1)}.encoder.stages.{int(m.group(2))-1}.layers.{m.group(3)}.layer.{int(m.group(4))-1}.normalization.', k)
        return k
    out = {}
    for k, v in ckpt.items():
        for a, b in simple: k = k.replace(a, b)
        k = re.sub(r'((encoder|decoder)\.layers\.\d+)\.(fc[12])\.', r'\1.mlp.\3.', k)
        out[rn(k)] = v
    return out

def load():
    from transformers import AutoModel, AutoConfig, ConditionalDetrConfig, ViTMAEConfig
    from transformers.modeling_utils import PreTrainedModel
    from huggingface_hub import snapshot_download
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"): PreTrainedModel.all_tied_weights_keys = {}
    cfg = AutoConfig.from_pretrained("ragavsachdeva/magiv2", trust_remote_code=True)
    if getattr(cfg, "detection_model_config", None) is not None:
        d = cfg.detection_model_config.to_dict(); d["model_type"] = "conditional_detr"
        if not d.get("backbone_config"): d["backbone_config"] = {"model_type": "resnet"}
        cfg.detection_model_config = ConditionalDetrConfig(**d)
    if getattr(cfg, "crop_embedding_model_config", None) is not None:
        c = cfg.crop_embedding_model_config.to_dict(); c["model_type"] = "vit_mae"
        cfg.crop_embedding_model_config = ViTMAEConfig(**c)
    m = AutoModel.from_pretrained("ragavsachdeva/magiv2", config=cfg, trust_remote_code=True)
    p = Path(snapshot_download("ragavsachdeva/magiv2", local_files_only=True)) / "pytorch_model.bin"
    if p.exists():
        missing, unexpected = m.load_state_dict(_remap(torch.load(p, map_location="cpu", weights_only=True)), strict=False)
        print(f"  state_dict: missing {len(missing)}, unexpected {len(unexpected)}")
    return m.eval()

out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
DEV = os.environ.get("MAGI_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
THR = float(os.environ.get("MAGI_PANEL_THR", "0.2"))
t = time.time(); model = load().to(DEV); print(f"loaded in {time.time()-t:.1f}s on {DEV}, panel threshold {THR}")
for path in sys.argv[2:]:
    img = Image.open(path).convert("RGB"); W, H = img.size
    t = time.time()
    with torch.no_grad():
        r = model.predict_detections_and_associations([np.array(img)], panel_detection_threshold=THR)[0]
    panels = [[int(v) for v in b] for b in r.get("panels", [])]   # Magi returns panels already sorted in reading order
    texts = [[int(v) for v in b] for b in r.get("texts", [])]
    stem = Path(path).stem
    for i, b in enumerate(panels, 1): img.crop(tuple(b)).save(out_dir / f"{stem}_p{i:02d}.png")
    json.dump({"image": str(path), "size": [W, H], "panels": panels, "texts": texts}, open(out_dir / f"{stem}.json", "w"), indent=1)
    print(f"{stem}: {len(panels)} panels in {time.time()-t:.1f}s -> {panels}")
