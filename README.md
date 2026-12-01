# manga-animate

ที่ทดสอบ: ช่องมังงะ/ภาพ + prompt → คลิปอนิเมะ ด้วย Wan 2.2 I2V-A14B (GGUF Q3_K_M + Lightning 4-step) บนเครื่องตัวเอง
(RTX 5060 Ti 8GB · RAM 32GB — **RAM คือคอขวด**)

## เปิด / ปิด

```powershell
powershell -ExecutionPolicy Bypass -File scripts\stack.ps1 up        # เปิด ComfyUI + เว็บ (หน้าต่างนี้ = หน้าจอ log, ปิด = ปิดระบบ)
powershell -ExecutionPolicy Bypass -File scripts\stack.ps1 up -NoShow # รันซ่อนเบื้องหลัง
... stack.ps1 status | logs comfyui | logs api | restart api | open | down
```

เว็บ: http://127.0.0.1:8020 · ComfyUI: http://127.0.0.1:8188 · log: `data\logs\`

## โครง

| ที่ | อะไร |
|---|---|
| `app\` | FastAPI: เสิร์ฟเว็บ, เก็บ jobs ใน SQLite (`data\manga_animate.db`), ส่งงานเข้า ComfyUI ทีละงาน, ส่ง progress ผ่าน WebSocket |
| `app\workflows.py` | graph ของ I2V และ First-Last Frame (FLF2V) + การแบ่งขั้นของ progress |
| `web\index.html` | หน้าเว็บ (ฟอร์ม · ตัวเล่น/progress · คิว Jobs) |
| `models\` | โมเดล Wan — ComfyUI อ่านผ่าน `C:\ComfyUI_windows_portable\ComfyUI\extra_model_paths.yaml` (ลง ComfyUI ใหม่ โมเดลไม่หาย) |
| `inputs\` / `outputs\` | ภาพที่อัปโหลด / วิดีโอที่ได้ (ComfyUI ใช้เป็น `--input-directory` / `--output-directory`) |
| `process-compose.yaml`, `scripts\stack.ps1` | เปิดปิดทั้งระบบ (process-compose ตัวเดียวกับระบบมังงะ, API port 8095) |

ComfyUI ตัวโปรแกรมอยู่ที่ `C:\ComfyUI_windows_portable` (v0.46, torch 2.14 cu130, custom node: ComfyUI-GGUF)

## ผลวัดจริง (2026-12-01)

| งาน | เวลา | peak VRAM | peak RAM |
|---|---|---|---|
| I2V 304×736 · 33 เฟรม · 4 steps | 80s | 7.5 GB | 31.8 / 32 GB |
| FLF 304×736 · 33 เฟรม · 4 steps (โมเดลอยู่ในแรมแล้ว) | 67s | 7.0 GB | 30.2 / 32 GB |

RAM ก่อนเริ่มงานอยู่ที่ ~25 GB เพราะมีโปรแกรมอื่นเปิดอยู่ — ปิดโปรแกรมที่ไม่ใช้ก่อนรันงานยาว (81 เฟรม)

## เอกสารที่เกี่ยวข้อง
`C:\Users\usEr\Downloads\animate\` — research I2V 8GB, handoff, เสียงสำหรับคลิป, โมเดลตัดช่องมังงะ

## Auto prompt pipeline (experimental, 2026-12)

Goal: page in → clip out, no hand-written prompts. Fix problems with general rules, never per image.

```
page ─► Magi v2 (panels, reading order)        scripts/magi_panels.py   (ComfyUI embedded python, GPU)
     ─► position names from box coords          scripts/pipeline/full.py
     ─► ToriiGate-0.5 caption per panel (EN)    scripts/pipeline/page2.py (llama.cpp llama-server :8091)
     ─► Qwen3-VL-8B abliterated → CN motion line scripts/pipeline/qwen_v3.py (Ollama; rule checks + retry)
     ─► assembled CN page prompt ─► Wan 2.2 I2V job (FastAPI :8020)
     ─► motion score of the clip                scripts/motion_score.py
```

- Every script checks the Wan queue is idle before touching the GPU.
- Work files go to `data/pipeline/` (git-ignored).
- Not in git: `models/` (Wan GGUF, `models/vlm/ToriiGate-0.5-Q8_0*.gguf`), `tools/llama.cpp` (llama.cpp b12898 CUDA 13.5 build), `tools/pylibs` (pulp 2.9 and shapely for Magi).
- qwen_v3 rules: at least one whole-body motion sentence per panel; no static or restraint verbs (箍/夹紧/绑/按住…); no character names; no Latin letters. Up to 2 rewrites, then a mechanical strip.
- Measured on 5 pages: v3 raised the motion score on 4 of 5 pages in both runs (e.g. 3.10 → 6.24 / 7.65). A dense full-page splash stays around 2.5 whatever the prompt.
