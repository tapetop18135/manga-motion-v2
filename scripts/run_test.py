"""Run one Wan 2.2 I2V job through ComfyUI API (same graph as the web page) and record time / peak VRAM / peak RAM."""
import json, sys, time, threading, uuid, subprocess, urllib.request
from pathlib import Path

SERVER = "http://127.0.0.1:8188"
img_path = Path(sys.argv[1]); W, H, L = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
prompt_text = sys.argv[5] if len(sys.argv) > 5 else "anime style, 2D cel shading, the character slowly turns head and blinks, hair swaying gently"

def req(path, data=None, headers=None):
    r = urllib.request.Request(SERVER + path, data=data, headers=headers or {})
    return json.loads(urllib.request.urlopen(r, timeout=60).read())

# upload
boundary = uuid.uuid4().hex
body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{img_path.name}\"\r\nContent-Type: image/png\r\n\r\n").encode() \
    + img_path.read_bytes() + f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode()
up = req("/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})

NEG = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走, realistic, 3d, photo"
wf = {
 "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Wan2.2-I2V-A14B-HighNoise-Q3_K_M.gguf"}},
 "2": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Wan2.2-I2V-A14B-LowNoise-Q3_K_M.gguf"}},
 "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors", "strength_model": 1.0}},
 "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors", "strength_model": 1.0}},
 "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": 5.0}},
 "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": 5.0}},
 "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
 "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": prompt_text}},
 "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": NEG}},
 "10": {"class_type": "VAELoader", "inputs": {"vae_name": "Wan2_1_VAE_bf16.safetensors"}},
 "11": {"class_type": "LoadImage", "inputs": {"image": up["name"]}},
 "12": {"class_type": "WanImageToVideo", "inputs": {"positive": ["8", 0], "negative": ["9", 0], "vae": ["10", 0], "start_image": ["11", 0], "width": W, "height": H, "length": L, "batch_size": 1}},
 "13": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["5", 0], "positive": ["12", 0], "negative": ["12", 1], "latent_image": ["12", 2], "add_noise": "enable", "noise_seed": 42, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "start_at_step": 0, "end_at_step": 2, "return_with_leftover_noise": "enable"}},
 "14": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["6", 0], "positive": ["12", 0], "negative": ["12", 1], "latent_image": ["13", 0], "add_noise": "disable", "noise_seed": 0, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "start_at_step": 2, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
 "15": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["14", 0], "vae": ["10", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}},
 "16": {"class_type": "CreateVideo", "inputs": {"images": ["15", 0], "fps": 16}},
 "17": {"class_type": "SaveVideo", "inputs": {"video": ["16", 0], "filename_prefix": "i2v-test/wan22", "format": "auto", "format.codec": "auto"}},
}

peak = {"vram": 0, "ram_used": 0}
stop = False
def sampler():
    import ctypes
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    while not stop:
        try:
            v = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip())
            peak["vram"] = max(peak["vram"], v)
        except Exception: pass
        m = MS(); m.dwLength = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        peak["ram_used"] = max(peak["ram_used"], (m.ullTotalPhys - m.ullAvailPhys) / 2**30)
        time.sleep(1)
threading.Thread(target=sampler, daemon=True).start()

t0 = time.time()
r = req("/prompt", json.dumps({"prompt": wf, "client_id": "cli-test"}).encode(), {"Content-Type": "application/json"})
pid = r["prompt_id"]; print("queued", pid, f"{W}x{H} {L}f", flush=True)
while True:
    time.sleep(3)
    h = req(f"/history/{pid}")
    if pid in h:
        st = h[pid]["status"]
        if st.get("completed") or st.get("status_str") in ("success", "error"):
            break
dt = time.time() - t0; stop = True
print("status:", st.get("status_str"))
if st.get("status_str") == "error":
    for m in st.get("messages", []):
        if m[0] == "execution_error": print(m[1].get("node_type"), m[1].get("exception_message"))
for o in h[pid]["outputs"].values():
    for k, v in o.items():
        if isinstance(v, list):
            for f in v:
                if isinstance(f, dict) and "filename" in f: print("output:", f.get("subfolder"), f["filename"])
print(f"time {dt:.1f}s | peak VRAM {peak['vram']} MiB | peak system RAM used {peak['ram_used']:.1f} GiB")
