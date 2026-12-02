"""Runs queued jobs on ComfyUI one at a time and streams progress to the browser.

ComfyUI does the GPU work; this process only builds graphs, relays WebSocket events and keeps the
job store. It never loads a model, so it costs ~50 MB of RAM on a machine where RAM is the bottleneck.
"""
import asyncio
import base64
import json
import logging
import time
import uuid

import httpx
import websockets

from . import db, motion
from .config import COMFY_URL, COMFY_WS, OUTPUTS
from .workflows import NODE_STAGE, STAGE_ORDER, build

log = logging.getLogger("worker")
GiB = 2**30


class Cancelled(Exception):
    pass


class JobError(Exception):
    pass


class Hub:
    """Browser WebSocket fan-out."""

    def __init__(self):
        self.clients = set()

    async def send(self, msg: dict):
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


hub = Hub()


def _preview(data: bytes) -> str | None:
    """ComfyUI binary frame → data URI. 1 = PREVIEW_IMAGE, 4 = PREVIEW_IMAGE_WITH_METADATA."""
    if len(data) < 8:
        return None
    ev = int.from_bytes(data[:4], "big")
    if ev == 1:
        mime = "image/png" if int.from_bytes(data[4:8], "big") == 2 else "image/jpeg"
        img = data[8:]
    elif ev == 4:
        n = int.from_bytes(data[4:8], "big")
        try:
            mime = json.loads(data[8:8 + n]).get("image_type", "image/jpeg")
        except Exception:
            mime = "image/jpeg"
        img = data[8 + n:]
    else:
        return None
    return f"data:{mime};base64,{base64.b64encode(img).decode()}"


def _find_video(outputs: dict) -> str | None:
    for node_out in outputs.values():
        for items in node_out.values():
            if not isinstance(items, list):
                continue
            for f in items:
                if isinstance(f, dict) and str(f.get("filename", "")).lower().endswith((".mp4", ".webm", ".mov", ".gif")):
                    sub = f.get("subfolder") or ""
                    return f"{sub}/{f['filename']}" if sub else f["filename"]
    return None


class Worker:
    def __init__(self):
        self.http = httpx.AsyncClient(base_url=COMFY_URL, timeout=httpx.Timeout(30, connect=3))
        self.online = False
        self.stats: dict | None = None
        self.current: int | None = None
        self.progress: dict | None = None
        self.peak = {"vram": 0.0, "ram": 0.0}
        self.wake = asyncio.Event()

    # ---- machine stats -------------------------------------------------------------------------
    async def poll_stats(self):
        try:
            s = (await self.http.get("/system_stats")).json()
            dev = (s.get("devices") or [{}])[0]
            sysi = s.get("system", {})
            self.stats = {
                "comfyui": sysi.get("comfyui_version"),
                "vram_used": (dev.get("vram_total", 0) - dev.get("vram_free", 0)) / GiB,
                "vram_total": dev.get("vram_total", 0) / GiB,
                "ram_used": (sysi.get("ram_total", 0) - sysi.get("ram_free", 0)) / GiB,
                "ram_total": sysi.get("ram_total", 0) / GiB,
            }
            self.online = True
            if self.current is not None:
                self.peak["vram"] = max(self.peak["vram"], self.stats["vram_used"])
                self.peak["ram"] = max(self.peak["ram"], self.stats["ram_used"])
        except Exception:
            self.online = False
            self.stats = None

    async def stats_loop(self):
        while True:
            await self.poll_stats()
            await hub.send({"type": "stats", **self.snapshot()})
            await asyncio.sleep(2)

    def snapshot(self) -> dict:
        return {
            "comfy_online": self.online,
            "stats": self.stats,
            "running": self.current,
            "progress": self.progress,
            "queued": db.count("queued"),
        }

    # ---- queue ---------------------------------------------------------------------------------
    async def run(self):
        while True:
            job = db.next_queued()
            if job is None:
                try:
                    await asyncio.wait_for(self.wake.wait(), timeout=5)
                except asyncio.TimeoutError:
                    pass
                self.wake.clear()
                continue
            if not self.online:
                await self.poll_stats()
                if not self.online:
                    await asyncio.sleep(3)   # ComfyUI still starting / restarting — job waits in queue
                    continue
            try:
                await self.process(job)
            except Exception:
                log.exception("job %s crashed the worker loop", job["id"])

    async def cancel(self, job_id: int):
        job = db.get(job_id)
        if job is None:
            return None
        if job["status"] == "queued":
            job = db.update(job_id, status="cancelled", finished_at=time.time(), error="ยกเลิกก่อนเริ่ม")
            await hub.send({"type": "job", "job": job})
        elif job["status"] == "running":
            try:
                await self.http.post("/interrupt", json={"prompt_id": job.get("prompt_id")})
            except Exception:
                pass
        return job

    async def free_memory(self):
        await self.http.post("/free", json={"unload_models": True, "free_memory": True})

    # ---- one job -------------------------------------------------------------------------------
    async def process(self, job: dict):
        jid = job["id"]
        started = time.time()
        job = db.update(jid, status="running", started_at=started, error=None)
        self.current = jid
        self.peak = {"vram": 0.0, "ram": 0.0}
        p = self.progress = {
            "job_id": jid, "pct": 0.0, "stage": "ส่งงานเข้า ComfyUI", "step": None, "steps": None, "sit": None,
            "started_at": started, "eta_total": db.eta_seconds(job["params"]), "stages": [], "preview": None,
            "order": STAGE_ORDER,
        }
        await hub.send({"type": "job", "job": job})
        await self._push(force=True)
        client_id = f"ma-{uuid.uuid4().hex}"
        try:
            async with websockets.connect(f"{COMFY_WS}/ws?clientId={client_id}", max_size=None, ping_interval=None) as ws:
                graph = build(job["mode"], job["params"], job["inputs"], jid)
                r = await self.http.post("/prompt", json={"prompt": graph, "client_id": client_id})
                data = r.json()
                if r.status_code != 200 or data.get("error"):
                    raise JobError(self._format_prompt_error(data))
                pid = data["prompt_id"]
                db.update(jid, prompt_id=pid)
                await self._listen(ws, pid)
            hist = (await self.http.get(f"/history/{pid}")).json().get(pid, {})
            out = _find_video(hist.get("outputs", {}))
            if not out or not (OUTPUTS / out).exists():
                raise JobError("ComfyUI ทำงานจบแต่ไม่เจอไฟล์วิดีโอ")
            await self.poll_stats()
            job = db.update(jid, status="done", output=out, finished_at=time.time(),
                            peak_vram=round(self.peak["vram"], 2), peak_ram=round(self.peak["ram"], 2), stages=p["stages"])
            job = await self._score_and_retry(job)
        except Cancelled:
            job = db.update(jid, status="cancelled", error="หยุดระหว่างทำงาน", finished_at=time.time(), stages=p["stages"])
        except JobError as e:
            job = db.update(jid, status="error", error=str(e), finished_at=time.time(),
                            peak_vram=round(self.peak["vram"], 2), peak_ram=round(self.peak["ram"], 2), stages=p["stages"])
        except (websockets.ConnectionClosed, httpx.HTTPError, OSError) as e:
            log.warning("job %s lost ComfyUI: %r", jid, e)
            job = db.update(jid, status="error", finished_at=time.time(), stages=p["stages"],
                            peak_vram=round(self.peak["vram"], 2), peak_ram=round(self.peak["ram"], 2),
                            error="ComfyUI หยุดทำงานระหว่างงาน — RAM อาจเต็ม (ดู stack.ps1 logs comfyui) · process-compose จะเปิดให้ใหม่เอง")
            self.online = False
        finally:
            self.current = None
            self.progress = None
            await hub.send({"type": "job", "job": job})
            await hub.send({"type": "stats", **self.snapshot()})

    async def _score_and_retry(self, job: dict) -> dict:
        """Measure motion; if too still or warped, queue one adjusted re-run (I2V only, max motion.MAX_ATTEMPTS)."""
        P = job["params"]
        try:
            m = await asyncio.to_thread(motion.score, job["output"], P["width"], P["height"])
        except Exception as e:
            log.warning("motion score failed for job %s: %r", job["id"], e)
            return job
        nxt = motion.next_params(P, m["verdict"]) if job["mode"] == "i2v" else None
        if nxt:
            what = (f"แรงขยับ {P.get('motion_amp', 1.0)}→{nxt['motion_amp']}" if nxt.get("motion_amp") != P.get("motion_amp")
                    else f"seed ใหม่ {nxt['seed']}")
            note = ("นิ่งเกิน" if m["verdict"] == "low" else "ภาพเพี้ยน") + f" → รันใหม่อัตโนมัติ ({what})"
            new = db.create(job["mode"], nxt, job["inputs"], [{"role": "settings", "from": job["id"], "note": note}])
            m["retry"] = new["id"]
            await hub.send({"type": "job", "job": new})
            self.wake.set()
        elif m["verdict"] != "ok" and job["mode"] == "i2v":
            m["gave_up"] = True        # out of attempts — keep the clip, flag it in the UI
        return db.update(job["id"], metrics=m)

    @staticmethod
    def _format_prompt_error(data: dict) -> str:
        err = data.get("error") or {}
        msg = err.get("message", "ComfyUI ไม่รับงาน") if isinstance(err, dict) else str(err)
        details = []
        for nid, ne in (data.get("node_errors") or {}).items():
            for e in ne.get("errors", []):
                details.append(f"node {nid} ({ne.get('class_type')}): {e.get('message')} {e.get('details', '')}".strip())
        return msg + (" · " + " · ".join(details) if details else "")

    async def _listen(self, ws, pid: str):
        p = self.progress
        cur_stage = None
        stage_t0 = time.time()
        last_step_t = None
        last_push = 0.0

        def close_stage(now):
            # ComfyUI may come back to a stage (LoadImage runs before the text encoder, the latent
            # prep after it) — add to the existing entry instead of listing the stage twice.
            if cur_stage is None:
                return
            secs = now - stage_t0
            for s in p["stages"]:
                if s["name"] == cur_stage:
                    s["secs"] = round(s["secs"] + secs, 1)
                    return
            p["stages"].append({"name": cur_stage, "secs": round(secs, 1)})

        async for msg in ws:
            now = time.time()
            if isinstance(msg, bytes):
                img = _preview(msg)
                if img and now - last_push > 1.0:
                    p["preview"] = img
                    await self._push()
                    last_push = now
                continue
            m = json.loads(msg)
            t, d = m.get("type"), m.get("data") or {}
            if d.get("prompt_id") not in (None, pid):
                continue
            if t == "executing":
                node = d.get("node")
                if node is None:
                    close_stage(now)
                    return
                label, lo, _hi = NODE_STAGE.get(str(node), (cur_stage or "กำลังทำงาน", p["pct"], p["pct"]))
                if label != cur_stage:
                    close_stage(now)
                    cur_stage, stage_t0, last_step_t = label, now, None
                    p.update(stage=label, step=None, steps=None, sit=None)
                    p["pct"] = max(p["pct"], lo)
                    await self._push(force=True)
            elif t == "progress":
                v, mx = d.get("value", 0), d.get("max", 1) or 1
                label, lo, hi = NODE_STAGE.get(str(d.get("node")), (cur_stage, p["pct"], p["pct"]))
                if last_step_t is not None:
                    p["sit"] = round(now - last_step_t, 1)
                last_step_t = now
                p.update(step=v, steps=mx, pct=max(p["pct"], lo + (hi - lo) * v / mx))
                await self._push(force=True)
            elif t == "execution_success":
                close_stage(now)
                return
            elif t == "execution_error":
                close_stage(now)
                raise JobError(f"{d.get('node_type', '')}: {d.get('exception_message', '')}".strip(": ").strip())
            elif t == "execution_interrupted":
                close_stage(now)
                raise Cancelled()
        raise websockets.ConnectionClosed(None, None)

    async def _push(self, force: bool = False):
        if self.progress is not None:
            await hub.send({"type": "progress", "progress": self.progress})


worker = Worker()
