"""Motion score of finished jobs: mean abs pixel change between consecutive frames (gray, 160px wide). Usage: python motion_score.py ID [ID...]"""
import json, subprocess, sys, httpx, numpy as np
for i in sys.argv[1:]:
    j = httpx.get(f"http://127.0.0.1:8020/api/jobs/{i}").json(); p = j["params"]
    if j["status"] != "done": print(i, j["status"]); continue
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", "outputs/" + j["output"], "-vf", "scale=160:-2,format=gray", "-f", "rawvideo", "-"], capture_output=True)
    w = 160; h = round(p["height"] * 160 / p["width"] / 2) * 2
    a = np.frombuffer(r.stdout, np.uint8); n = a.size // (w * h); a = a[: n * w * h].reshape(n, h, w).astype(float)
    print(f"#{i}: motion/frame {np.abs(np.diff(a, axis=0)).mean():.2f}")
