"""Motion metrics for finished jobs (gray, 160px wide).
  mean  : mean |frame diff| over whole frame (old score; diluted by static background)
  top5  : per-pixel mean |frame diff| over time, averaged over the top 5% most-moving pixels (VBench-like: ignores static bg)
  drift : mean |frame_t - frame_0| at the last frame (high = image wandered/morphed away from the start image)
Usage: python motion_score.py ID [ID...]   (--json for machine output)"""
import json, subprocess, sys, httpx, numpy as np
def score(job):
    p = job["params"]
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", "outputs/" + job["output"], "-vf", "scale=160:-2,format=gray", "-f", "rawvideo", "-"], capture_output=True)
    w = 160; h = round(p["height"] * 160 / p["width"] / 2) * 2
    a = np.frombuffer(r.stdout, np.uint8); n = a.size // (w * h); a = a[: n * w * h].reshape(n, h, w).astype(float)
    d = np.abs(np.diff(a, axis=0)); per_px = d.mean(axis=0).ravel()
    k = max(1, int(per_px.size * 0.05))
    return {"mean": round(float(d.mean()), 2), "top5": round(float(np.sort(per_px)[-k:].mean()), 2), "drift": round(float(np.abs(a[-1] - a[0]).mean()), 2)}
if __name__ == "__main__":
    ids = [x for x in sys.argv[1:] if x != "--json"]
    for i in ids:
        j = httpx.get(f"http://127.0.0.1:8020/api/jobs/{i}").json()
        if j["status"] != "done": print(f"#{i} {j['status']}"); continue
        s = score(j)
        print(json.dumps({"id": int(i), **s}) if "--json" in sys.argv else f"#{i}: mean {s['mean']:5.2f}  top5 {s['top5']:6.2f}  drift {s['drift']:5.2f}")
