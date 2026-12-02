"""ComfyUI API graphs for Wan 2.2 I2V and First-Last-Frame, plus how progress maps onto them."""
from .config import MODELS, MOTION_LORA_TRIGGERS, MOTION_LORAS

# progress groups: node ids → (label, pct_from, pct_to). Same label = same stage in the UI.
STAGES = [
    ("โหลด text encoder + encode prompt", 0, 8, {"7", "8", "9"}),
    ("เตรียมภาพ (VAE encode)", 8, 12, {"10", "11", "18", "12"}),
    ("Sampling high-noise", 12, 50, {"1", "3", "5", "13", "19"}),
    ("Sampling low-noise", 50, 88, {"2", "4", "6", "14", "20"}),
    ("VAE decode", 88, 97, {"15"}),
    ("บันทึก mp4", 97, 100, {"16", "17"}),
]
STAGE_ORDER = [s[0] for s in STAGES]
NODE_STAGE = {n: (label, lo, hi) for label, lo, hi, nodes in STAGES for n in nodes}


def build(mode: str, params: dict, inputs: dict, job_id: int) -> dict:
    p = params
    half = p["steps"] // 2
    prompt = p["prompt"]
    for name, strength in (p.get("loras") or {}).items():
        trig = MOTION_LORA_TRIGGERS.get(name)
        if strength and trig and trig.lower() not in prompt.lower():
            prompt = prompt.rstrip() + " " + trig
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": MODELS["high"]}},
        "2": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": MODELS["low"]}},
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": MODELS["lora_high"], "strength_model": p["lora"]}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": MODELS["lora_low"], "strength_model": p["lora"]}},
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": p["shift"]}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": p["shift"]}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": MODELS["text_encoder"], "type": "wan", "device": "default"}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": prompt}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": p["negative"]}},
        "10": {"class_type": "VAELoader", "inputs": {"vae_name": MODELS["vae"]}},
        "11": {"class_type": "LoadImage", "inputs": {"image": inputs["a"]}},
        "13": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["5", 0], "positive": ["12", 0], "negative": ["12", 1], "latent_image": ["12", 2],
            "add_noise": "enable", "noise_seed": p["seed"], "steps": p["steps"], "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple", "start_at_step": 0, "end_at_step": half,
            "return_with_leftover_noise": "enable"}},
        "14": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["6", 0], "positive": ["12", 0], "negative": ["12", 1], "latent_image": ["13", 0],
            "add_noise": "disable", "noise_seed": 0, "steps": p["steps"], "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple", "start_at_step": half, "end_at_step": 10000,
            "return_with_leftover_noise": "disable"}},
        "15": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["14", 0], "vae": ["10", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}},
        "16": {"class_type": "CreateVideo", "inputs": {"images": ["15", 0], "fps": p["fps"]}},
        # SaveVideo's codec is a dynamic combo nested under format → key "format.codec"
        "17": {"class_type": "SaveVideo", "inputs": {"video": ["16", 0], "filename_prefix": f"{mode}/job{job_id:05d}", "format": "auto", "format.codec": "auto"}},
    }
    common = {"positive": ["8", 0], "negative": ["9", 0], "vae": ["10", 0],
              "width": p["width"], "height": p["height"], "length": p["length"], "batch_size": 1}
    # optional motion LoRAs (e.g. bounce) chained after the lightx2v LoRA on each expert, before ModelSamplingSD3
    nid = 100
    for name, strength in (p.get("loras") or {}).items():
        if name not in MOTION_LORAS or not strength:
            continue
        for src_key, file in (("5", MOTION_LORAS[name][0]), ("6", MOTION_LORAS[name][1])):
            prev = g[src_key]["inputs"]["model"]
            g[str(nid)] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": prev, "lora_name": file, "strength_model": float(strength)}}
            g[src_key]["inputs"]["model"] = [str(nid), 0]
            NODE_STAGE.setdefault(str(nid), NODE_STAGE["1"] if src_key == "5" else NODE_STAGE["2"])
            nid += 1
    # CFG stays 1 for the 4-step LoRA, which makes ComfyUI skip the negative entirely.
    # NAG (KJNodes WanVideoNAG) applies the negative inside cross-attention instead — near-zero extra cost.
    nag = float(p.get("nag", 0) or 0)
    if nag > 0:
        for nid, src in (("19", "5"), ("20", "6")):
            g[nid] = {"class_type": "WanVideoNAG", "inputs": {"model": [src, 0], "conditioning": ["9", 0],
                      "nag_scale": nag, "nag_alpha": 0.25, "nag_tau": 2.5}}
        g["13"]["inputs"]["model"] = ["19", 0]
        g["14"]["inputs"]["model"] = ["20", 0]
    if mode == "flf":
        g["18"] = {"class_type": "LoadImage", "inputs": {"image": inputs["b"]}}
        g["12"] = {"class_type": "WanFirstLastFrameToVideo", "inputs": {**common, "start_image": ["11", 0], "end_image": ["18", 0]}}
    else:
        amp = float(p.get("motion_amp", 1.0) or 1.0)
        if amp > 1.0:
            # PainterI2V: drop-in for WanImageToVideo that scales the motion latent (slow-motion fix for 4-step LoRAs)
            g["12"] = {"class_type": "PainterI2V", "inputs": {**common, "start_image": ["11", 0], "motion_amplitude": amp}}
        else:
            g["12"] = {"class_type": "WanImageToVideo", "inputs": {**common, "start_image": ["11", 0]}}
    return g
