"""Motion metrics for a finished clip + the auto-retry rule.

top5  — per-pixel mean |frame diff| over time, averaged over the 5% most-moving pixels (VBench-like; a static
        background or a small subject doesn't dilute it).  Low → clip barely moves.
drift — mean |last frame − first frame|.  High → the image wandered away from the source (warp / colour shift);
        user confirmed visually that drift≈80 clips were broken.
Thresholds come from 25 test clips (2026-12-02); adjust as more data arrives."""
import subprocess
import numpy as np
from .config import FFMPEG, OUTPUTS

LOW_TOP5 = 25.0      # below → "low" (too still)
WARP_DRIFT = 30.0    # above → "warped"
AMP_MIN, AMP_MAX, AMP_STEP = 1.0, 1.3, 0.05
MAX_ATTEMPTS = 2     # automatic re-runs per original job


def score(output: str, width: int, height: int) -> dict:
    w = 160
    h = round(height * w / width / 2) * 2
    r = subprocess.run([FFMPEG, "-v", "error", "-i", str(OUTPUTS / output), "-vf", f"scale={w}:{h},format=gray",
                        "-f", "rawvideo", "-"], capture_output=True, timeout=120)
    a = np.frombuffer(r.stdout, np.uint8)
    n = a.size // (w * h)
    a = a[: n * w * h].reshape(n, h, w).astype(np.float32)
    d = np.abs(np.diff(a, axis=0))
    per_px = d.mean(axis=0).ravel()
    k = max(1, int(per_px.size * 0.05))
    m = {"mean": round(float(d.mean()), 2), "top5": round(float(np.sort(per_px)[-k:].mean()), 2),
         "drift": round(float(np.abs(a[-1] - a[0]).mean()), 2)}
    m["verdict"] = "warped" if m["drift"] > WARP_DRIFT else "low" if m["top5"] < LOW_TOP5 else "ok"
    return m


def next_params(params: dict, verdict: str) -> dict | None:
    """Params for an automatic re-run, or None when there's nothing sensible left to try."""
    attempt = int(params.get("attempt", 0))
    if verdict == "ok" or attempt >= MAX_ATTEMPTS or not params.get("auto_retry", True):
        return None
    amp = float(params.get("motion_amp", 1.0) or 1.0)
    p = dict(params, attempt=attempt + 1)
    if verdict == "low":
        if amp < AMP_MAX:
            p["motion_amp"] = round(min(AMP_MAX, max(amp + AMP_STEP, 1.2)), 2)   # jump to the tested default first
        else:
            p["seed"] = (int(params["seed"]) + 7919) % 2**32          # already at the cap → try another seed
    else:  # warped
        p["motion_amp"] = round(max(AMP_MIN, amp - 2 * AMP_STEP), 2)
        if p["motion_amp"] == amp:
            p["seed"] = (int(params["seed"]) + 7919) % 2**32
    return p
