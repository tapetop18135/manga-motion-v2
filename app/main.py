"""FastAPI app: serves the web UI, stores jobs, and hands them to ComfyUI one at a time.

Run (normally via process-compose, see scripts\\stack.ps1):
    .venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8020
"""
import asyncio
import json
import logging
import random
import re
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import db
from .config import MOTION_LORAS, DEFAULT_NEGATIVE, FFMPEG, INPUTS, MODEL_LABEL, OUTPUTS, WEB
from .worker import hub, worker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
LENGTHS = (17, 33, 49, 65, 81, 97, 113)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.mark_interrupted_on_startup()
    tasks = [asyncio.create_task(worker.run()), asyncio.create_task(worker.stats_loop())]
    yield
    for t in tasks:
        t.cancel()


app = FastAPI(title="manga-animate", lifespan=lifespan)
app.mount("/files/inputs", StaticFiles(directory=INPUTS), name="inputs")
app.mount("/files/outputs", StaticFiles(directory=OUTPUTS), name="outputs")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/status")
def status():
    return {**worker.snapshot(), "model": MODEL_LABEL, "default_negative": DEFAULT_NEGATIVE}


@app.get("/api/jobs")
def jobs(limit: int = 200):
    return db.list_jobs(limit)


@app.get("/api/jobs/{job_id}")
def job(job_id: int):
    j = db.get(job_id)
    if not j:
        raise HTTPException(404, "ไม่มีงานนี้")
    return j


def _save_upload(f: UploadFile, slot: str) -> str:
    ext = Path(f.filename or "").suffix.lower()
    if ext not in IMAGE_EXT:
        raise HTTPException(400, f"ไฟล์ {f.filename} ไม่ใช่ภาพที่รองรับ ({', '.join(sorted(IMAGE_EXT))})")
    stem = re.sub(r"[^\w\-]+", "_", Path(f.filename).stem)[:40] or "image"
    name = f"{int(time.time() * 1000)}_{slot}_{stem}{ext}"
    (INPUTS / name).write_bytes(f.file.read())
    return name


def _existing(name: str | None) -> str | None:
    if not name:
        return None
    if "/" in name or "\\" in name or not (INPUTS / name).is_file():
        raise HTTPException(400, f"ไม่พบภาพ {name} ใน inputs")
    return name


def _clean_params(raw: dict) -> dict:
    def mult16(v, lo=128, hi=1280):
        return max(lo, min(hi, int(round(float(v) / 16)) * 16))

    length = int(raw.get("length", 49))
    length = min(LENGTHS, key=lambda x: abs(x - length))
    steps = max(2, min(12, int(raw.get("steps", 4)) // 2 * 2))
    seed = int(raw.get("seed", -1))
    if seed < 0:
        seed = random.randrange(2**48)
    prompt = str(raw.get("prompt", "")).strip()
    if not prompt:
        raise HTTPException(400, "ใส่ prompt ก่อน")
    return {
        "prompt": prompt,
        "negative": str(raw.get("negative") or DEFAULT_NEGATIVE),
        "width": mult16(raw.get("width", 480)),
        "height": mult16(raw.get("height", 832)),
        "length": length,
        "steps": steps,
        "seed": seed,
        "shift": float(raw.get("shift", 5.0)),
        "lora": float(raw.get("lora", 1.0)),
        "fps": int(raw.get("fps", 16)),
        "nag": max(0.0, min(30.0, float(raw.get("nag", 0) or 0))),
        "motion_amp": max(1.0, min(2.0, float(raw.get("motion_amp", 1.2) or 1.0))),
        "auto_retry": bool(raw.get("auto_retry", True)),
        "loras": {k: max(0.0, min(1.5, float(v))) for k, v in (raw.get("loras") or {}).items() if k in MOTION_LORAS and float(v or 0) > 0},
        "lora_reason": str(raw.get("lora_reason") or "")[:300],   # why the auto pipeline turned motion LoRAs on/off (shown in the UI)
        "pipeline": str(raw.get("pipeline") or "")[:40],
    }


@app.post("/api/jobs")
async def create_job(
    mode: str = Form(...),
    params: str = Form(...),
    image_a: UploadFile | None = File(None),
    image_b: UploadFile | None = File(None),
    image_a_name: str | None = Form(None),
    image_b_name: str | None = Form(None),
    refs: str | None = Form(None),
):
    if mode not in ("i2v", "flf"):
        raise HTTPException(400, "mode ต้องเป็น i2v หรือ flf")
    try:
        p = _clean_params(json.loads(params))
    except (ValueError, TypeError) as e:
        raise HTTPException(400, f"params ไม่ถูกต้อง: {e}")
    a = _save_upload(image_a, "a") if image_a else _existing(image_a_name)
    if not a:
        raise HTTPException(400, "ใส่ภาพก่อน")
    inputs = {"a": a}
    if mode == "flf":
        b = _save_upload(image_b, "b") if image_b else _existing(image_b_name)
        if not b:
            raise HTTPException(400, "FLF ต้องมีภาพสุดท้าย")
        inputs["b"] = b
    j = db.create(mode, p, inputs, _clean_refs(refs))
    worker.wake.set()
    await hub.send({"type": "job", "job": j})
    return j


REF_ROLES = {"first", "last", "prompt", "settings", "seed"}


def _clean_refs(raw: str | None) -> list:
    """Where the new job's values came from: [{role, from: job id, note?}] — copied values, links only."""
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        raise HTTPException(400, "refs ไม่ถูกต้อง")
    out = []
    for r in items if isinstance(items, list) else []:
        if isinstance(r, dict) and r.get("role") in REF_ROLES and str(r.get("from", "")).isdigit():
            out.append({"role": r["role"], "from": int(r["from"]), **({"note": str(r["note"])[:40]} if r.get("note") else {})})
    return out


@app.post("/api/uploads")
async def upload(image: UploadFile = File(...), slot: str = Form("a")):
    """Store a picked image right away so the draft survives a page reload."""
    return {"name": _save_upload(image, "b" if slot == "b" else "a")}


@app.get("/api/draft")
def get_draft():
    return db.kv_get("draft") or {}


@app.put("/api/draft")
async def put_draft(draft: dict):
    db.kv_set("draft", draft or None)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/cancel")
async def cancel(job_id: int):
    j = await worker.cancel(job_id)
    if not j:
        raise HTTPException(404, "ไม่มีงานนี้")
    return j


@app.delete("/api/jobs/{job_id}")
async def remove(job_id: int):
    j = db.get(job_id)
    if not j:
        raise HTTPException(404, "ไม่มีงานนี้")
    if j["status"] == "running":
        raise HTTPException(409, "งานกำลังรัน — กด Stop ก่อน")
    # remove the clip too: everything ComfyUI saved under this job's prefix (inputs stay — other jobs may share them)
    removed = []
    folder = OUTPUTS / j["mode"]
    if folder.is_dir():
        for f in folder.glob(f"job{job_id:05d}*"):
            try:
                f.unlink(); removed.append(f.name)
            except OSError:
                pass
    if j.get("output") and (OUTPUTS / j["output"]).is_file():
        try:
            (OUTPUTS / j["output"]).unlink(); removed.append(j["output"])
        except OSError:
            pass
    db.delete(job_id)
    await hub.send({"type": "deleted", "id": job_id})
    return {"ok": True, "removed": removed}


@app.post("/api/jobs/{job_id}/last-frame")
def last_frame(job_id: int):
    """Grab the final frame of a finished clip as a new input image (to chain clips)."""
    j = db.get(job_id)
    if not j or j["status"] != "done":
        raise HTTPException(400, "งานยังไม่เสร็จ")
    name = f"{int(time.time() * 1000)}_a_job{job_id}_last.png"
    r = subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-sseof", "-0.25", "-i", str(OUTPUTS / j["output"]), "-update", "1", "-frames:v", "1", str(INPUTS / name)],
        capture_output=True, text=True, timeout=60,
    )
    if r.returncode != 0 or not (INPUTS / name).exists():
        raise HTTPException(500, f"ffmpeg ดึงเฟรมสุดท้ายไม่ได้: {r.stderr[-300:]}")
    return {"name": name, "url": f"/files/inputs/{name}"}


@app.post("/api/free")
async def free():
    try:
        await worker.free_memory()
    except Exception as e:
        raise HTTPException(503, f"ComfyUI ไม่ตอบ: {e}")
    return {"ok": True}


@app.websocket("/api/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    hub.clients.add(socket)
    try:
        await socket.send_json({"type": "stats", **worker.snapshot()})
        if worker.progress:
            await socket.send_json({"type": "progress", "progress": worker.progress})
        while True:
            await socket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        hub.clients.discard(socket)
