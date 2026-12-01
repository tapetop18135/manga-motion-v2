"""Full auto: for each source job id → Magi panels → cfg → page2 (ToriiGate+Qwen) → queue B with same settings/seed + refs."""
import json, subprocess, sys, time, os, httpx
HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data", "pipeline")  # work files (configs, captions, prompts, logs)
os.makedirs(SP, exist_ok=True); MA = r"C:\work\manga-animate"
API = "http://127.0.0.1:8020"
srcs = [int(x) for x in sys.argv[1:]]
while True:
    st = httpx.get(API + "/api/status").json()
    if not st.get("running") and not st.get("queued"): break
    time.sleep(10)
jobs = {s: httpx.get(f"{API}/api/jobs/{s}").json() for s in srcs}
imgs = [MA + "\inputs\\" + j["inputs"]["a"] for j in jobs.values()]
env = dict(os.environ, PYTHONIOENCODING="utf-8")
subprocess.run([r"C:\ComfyUI_windows_portable\python_embeded\python.exe", "-u", MA + r"\scripts\magi_panels.py", MA + r"\data\magi_0.2", *imgs], cwd=MA, env=env, check=True)
def name(b, W, H):
    x0, y0, x1, y1 = b; fw, fh = (x1 - x0) / W, (y1 - y0) / H
    if fw > 0.8 and fh > 0.8: return "整页大格", "Full-page panel"
    cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
    v = ("上", "top") if cy < 0.4 else ("下", "bottom") if cy > 0.6 else ("中", "middle")
    h = None if fw > 0.7 else ("右", "right") if cx > 0.6 else ("左", "left") if cx < 0.4 else ("中", "center")
    return (v[0] + h[0] if h else v[0] + "方") + "格", (v[1] + ("-" + h[1] if h else "") + " panel").capitalize()
NEG = "彩色，上色，3D渲染，照片写实，分格融合，边框位移，跨格渗色，版式改变，镜头平移，镜头缩放，线条模糊，线稿融化，手部畸形，多余手指，脸部扭曲，静止不动，新增对话框，水印"
for s, j in jobs.items():
    stem = os.path.splitext(j["inputs"]["a"])[0]
    d = json.load(open(f"{MA}\data\magi_0.2\{stem}.json")); W, H = d["size"]
    panels = []
    for b in d["panels"]:
        b = [max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H)]; zh, en = name(b, W, H); panels.append([zh, en, b])
    n = len(panels)
    cfg = {"image": f"{MA}\inputs\{j['inputs']['a']}", "layout_zh": "单格整页" if n == 1 else f"白底黑框{n}格分镜",
           "layout_en": "Single full-page panel" if n == 1 else f"{n}-panel layout with black frames", "panels": panels}
    cp = f"{SP}\j{s}.json"; json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"#{s}: {n} panels {[(p[0], p[2]) for p in panels]}", flush=True)
    subprocess.run([sys.executable, HERE + "\page2.py", cp], env=env, check=True, capture_output=True)
    o = json.load(open(f"{SP}\j{s}_out.json", encoding="utf-8"))
    p = dict(j["params"], prompt=o["B"], negative=NEG, nag=0)
    r = httpx.post(API + "/api/jobs", data={"mode": "i2v", "image_a_name": j["inputs"]["a"], "params": json.dumps(p, ensure_ascii=False),
        "refs": json.dumps([{"role": "first", "from": s}, {"role": "settings", "from": s}, {"role": "seed", "from": s}])}, timeout=30).json()
    print(f"queued #{r['id']} <- #{s}\n{o['B']}\n", flush=True)
