"""Paths and constants. Everything lives under C:\\work\\manga-animate."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
INPUTS = ROOT / "inputs"     # ComfyUI --input-directory points here
OUTPUTS = ROOT / "outputs"   # ComfyUI --output-directory points here
WEB = ROOT / "web"
DB_PATH = DATA / "manga_animate.db"

COMFY_URL = os.getenv("COMFY_URL", "http://127.0.0.1:8188")
COMFY_WS = COMFY_URL.replace("http", "ws", 1)
FFMPEG = os.getenv("FFMPEG", "ffmpeg")

for _p in (DATA, INPUTS, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)

# Model files (under models\, wired into ComfyUI by ComfyUI\extra_model_paths.yaml)
MODELS = {
    "high": "Wan2.2-I2V-A14B-HighNoise-Q3_K_M.gguf",
    "low": "Wan2.2-I2V-A14B-LowNoise-Q3_K_M.gguf",
    "lora_high": "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
    "lora_low": "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors",
    "text_encoder": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "vae": "Wan2_1_VAE_bf16.safetensors",
}
MODEL_LABEL = "Wan 2.2 I2V-A14B · Q3_K_M · Lightning 4-step"

DEFAULT_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走, realistic, 3d, photo"
)

# Optional motion LoRAs, stacked after lightx2v on both experts: name -> (high-noise file, low-noise file)
MOTION_LORAS = {
    # civitai 1944129 v1.0 (epoch 5); ComfyUI lists subfolders with a backslash on Windows
    "bounce": (r"motion\slop_bounce_HighNoise-000005.safetensors", r"motion\slop_bounce_LowNoise-000005.safetensors"),
}

# English trigger appended to the prompt whenever that LoRA is on (LoRA was captioned in English; user-verified 2026-12-02)
MOTION_LORA_TRIGGERS = {
    "bounce": "Her breasts bounce, shake, jiggle and sway.",
}
