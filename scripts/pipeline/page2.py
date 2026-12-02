"""General page pipeline. Usage: python page2.py CONFIG.json
config: {"image": path, "layout_zh": "...", "layout_en": "...", "panels": [[zh_pos, en_pos, [x0,y0,x1,y1]], ...]}  (panels already in reading order)
Prints/saves prompts: A (ToriiGate + rules, EN, no Qwen) and B (ToriiGate -> Qwen, ZH)."""
import base64, io, json, os, re, subprocess, sys, time, httpx
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data", "pipeline")  # work files (configs, captions, prompts, logs)
os.makedirs(SP, exist_ok=True); MA = r"C:\work\manga-animate"
cfg = json.load(open(sys.argv[1], encoding="utf-8")); tag = os.path.splitext(os.path.basename(sys.argv[1]))[0]
st = httpx.get("http://127.0.0.1:8020/api/status", timeout=10).json()
import time
while st.get("running") or st.get("queued"):   # never share the GPU with a Wan job — wait for an idle queue
    time.sleep(10); st = httpx.get("http://127.0.0.1:8020/api/status", timeout=10).json()
httpx.post("http://127.0.0.1:8188/free", json={"unload_models": True, "free_memory": True}, timeout=30)
page = Image.open(cfg["image"]).convert("RGB")
FMT = {"short": "The caption for image should be quite short without long purple prose and slop. Cover main objects and details.\n",
       "long": "Make a caption for given image with natural text. Use 2 to 5 paragraphs. Make your description long and vivid, mentioning all the details.\n"}
srv = subprocess.Popen([MA + r"\tools\llama.cpp\llama-server.exe", "-m", MA + r"\models\vlm\ToriiGate-0.5-Q8_0.gguf", "--mmproj", MA + r"\models\vlm\ToriiGate-0.5-Q8_0.mmproj.gguf",
                        "-ngl", "99", "-c", "8192", "--port", "8091", "--host", "127.0.0.1"], stdout=open(SP + r"\llama.log", "w"), stderr=subprocess.STDOUT)
caps = []
try:
    for _ in range(120):
        try:
            if httpx.get("http://127.0.0.1:8091/health", timeout=2).status_code == 200: break
        except Exception: pass
        time.sleep(1)
    for zh, en, box in cfg["panels"]:
        im = page.crop(tuple(box)); s = (1_000_000 / (im.width * im.height)) ** 0.5
        if s < 1: im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=95); url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        c = {}
        for f in ("short", "long"):
            r = httpx.post("http://127.0.0.1:8091/v1/chat/completions", json={"max_tokens": 1500, "temperature": 0.5, "messages": [
                {"role": "system", "content": [{"type": "text", "text": "You are image captioning expert. Describe user's picture according to requested format and instructions."}]},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "# Captioning format:\n" + FMT[f] + "\n"}]}]}, timeout=300).json()
            c[f] = r["choices"][0]["message"]["content"].strip()
        caps.append(c); print(f"[torii] {en} done", flush=True)
finally:
    srv.kill()
# ---- A: no Qwen (rules)
MOTION = [(r"penetrat|thrust|insert|sex|fellatio|blowjob|oral|suck", "violent rhythmic thrusting never stops, the body jolts hard with every thrust"),
          (r"breast", "the heavy breasts bounce violently up and down and swing with each impact"),
          (r"hair", "the hair whips around"), (r"tongue|saliva|drool", "the tongue lolls and trembles, thick strings of saliva swing and drip"),
          (r"tear", "tears stream down"), (r"sweat", "sweat flies off the skin"), (r"semen|cum|fluid", "fluid gushes and drips")]
def subj(cap):
    s = re.split(r"(?<=[.!?])\s+", cap.strip())[0]; s = re.sub(r"\s+is (depicted|shown|seen)\b", " is", s)
    return " ".join(s.rstrip(".").split()[:18]).rstrip(",")
def pa(cap):
    mv = [m for k, m in MOTION if re.search(k, cap, re.I)]
    return (("; ".join(mv).capitalize() + ". ") if mv else "") + "(" + subj(cap) + ".)"
A = (f"Black and white manga page, ink line art with screentone, no color. {cfg['layout_en']}; the layout stays completely fixed. "
     + " ".join(f"{en}: {pa(c['short'])}" for (zh, en, _), c in zip(cfg["panels"], caps))
     + " Every panel moves intensely and continuously at the same time, strong repeated motion. Fixed camera on the whole page, no zoom, no pan; panel borders and text stay unchanged.")
# ---- B: Qwen per panel
SYS = """你会收到一段英文画面描述（准确），描述黑白日本成人漫画中的一格。请写一句中文动作描述（40–70字），供 Wan2.2 图生视频使用：
只写这一格里“谁在持续做什么、身体哪些部位随之怎样运动”，用强而具体的动词，动作持续反复、有重量感（如身体随撞击前后摇动、乳房上下弹跳、头发甩动、汗珠滴落、口水拉丝）。
只用描述里出现的信息，不要编造；不要写画风、氛围、文字、对话框；不要写镜头；成人内容直接明确描述，不回避。若人物明显是未成年人，line 输出空字符串。
只输出 JSON：{"line": "..."}"""
lines = []
for i, c in enumerate(caps):
    r = httpx.post("http://127.0.0.1:11434/api/chat", json={"model": "huihui_ai/qwen3-vl-abliterated:8b-instruct-q4_K_M", "stream": False, "think": False,
        "format": {"type": "object", "properties": {"line": {"type": "string"}}, "required": ["line"]}, "keep_alive": 0 if i == len(caps) - 1 else "2m",
        "options": {"temperature": 0.6, "num_ctx": 4096, "num_predict": 300},
        "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": c["long"]}]}, timeout=300).json()
    lines.append(json.loads(r["message"]["content"])["line"].strip().rstrip("。")); print(f"[qwen] panel {i+1} done", flush=True)
B = (f"黑白漫画单页，墨线稿，网点阴影，无彩色。{cfg['layout_zh']}，分镜版式完全固定不变。"
     + "".join(f"{zh}：{ln}。" for (zh, _, _), ln in zip(cfg["panels"], lines))
     + "每一格同时原地持续动起来。镜头完全锁定整页，不缩放不平移，分镜边框、格间留白和文字绝不移动。")
json.dump({"caps": caps, "A": A, "B": B}, open(f"{SP}/{tag}_out.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n===== A\n" + A + "\n\n===== B\n" + B)
