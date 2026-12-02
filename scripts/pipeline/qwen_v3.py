"""Rule-level prompt writer v3 (general, not per-image).
Layer 1: stricter Qwen system prompt. Layer 2: code validation + retry.
Reuses ToriiGate captions saved by page2 (<tag>_out.json) and panel names from <tag>.json.
Usage: python qwen_v3.py TAG:SRC_JOB [TAG:SRC_JOB ...]   → queues one job per page, same settings/seed as SRC_JOB."""
import json, re, sys, httpx, os
HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data", "pipeline")  # work files (configs, captions, prompts, logs)
os.makedirs(SP, exist_ok=True); API = "http://127.0.0.1:8020"
MODEL = "huihui_ai/qwen3-vl-abliterated:8b-instruct-q4_K_M"
SYS = """你会收到一段英文画面描述（准确），描述黑白日本成人漫画中的一格。请写一句中文动作描述（50–80字），供 Wan2.2 图生视频使用。
必须遵守：
1. 必须有一句写“整个身体”的持续运动：例如“整个身体随每次撞击前后剧烈摇晃”“全身随节奏上下起伏”。只写局部（如只写手、只写脸）不合格，除非这一格只是脸部特写——此时写头部随节奏前后晃动。
2. 只写持续、反复的动作，用强动词：抽送、撞击、摇晃、弹跳、甩动、起伏、颤抖、滴落、拉丝。
3. 禁止写静止或束缚类动词：箍、夹紧、绑、捆、按住、压住、固定、僵住、不动。若画面里有抓握或束缚，改写成动作，例如“双手抓着她的腰有节奏地往回拉”。
4. 禁止写人物名字（即使描述里有名字），一律用“男子”“女子”“左侧的女子”等。
5. 只用简体中文，禁止出现任何英文字母或英文单词。
6. 只用描述里出现的信息，不编造；不写画风、氛围、文字、对话框、镜头。成人内容直接明确描述。若人物明显是未成年人，line 输出空字符串。
只输出 JSON：{"line": "..."}"""
STATIC = ["箍", "夹紧", "绑", "捆", "按住", "压住", "固定", "僵", "不动", "静止"]
BODY = ["身体", "全身", "整个", "上身", "腰", "臀", "头部"]
MOVE = ["摇晃", "摇动", "晃动", "前后", "上下", "起伏", "颤抖", "抽送", "弹跳", "甩动", "撞击", "抽插", "扭动"]
def problems(line):
    p = []
    if re.search(r"[A-Za-z]", line): p.append("出现了英文字母，请全部改成中文")
    bad = [w for w in STATIC if w in line]
    if bad: p.append("出现了静止/束缚类词：" + "、".join(bad) + "，请改写成持续动作")
    if not (any(b in line for b in BODY) and any(m in line for m in MOVE)): p.append("缺少“整个身体随…前后/上下摇晃”这样的全身运动句")
    return p
def scrub_names(cap):
    # replace capitalised words that are not sentence-initial (character names) with neutral nouns
    return re.sub(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)\b", lambda m: m.group(1) if m.group(1) in ("I", "Thai", "Japanese") else "the character", cap)
def write_line(cap, log):
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": scrub_names(cap)}]
    for attempt in range(3):
        r = httpx.post("http://127.0.0.1:11434/api/chat", json={"model": MODEL, "stream": False, "think": False, "keep_alive": "2m",
            "format": {"type": "object", "properties": {"line": {"type": "string"}}, "required": ["line"]},
            "options": {"temperature": 0.6, "num_ctx": 4096, "num_predict": 300}, "messages": msgs}, timeout=300).json()
        line = json.loads(r["message"]["content"])["line"].strip().rstrip("。")
        pr = problems(line); log.append((attempt, line, pr))
        if not pr: return line
        msgs += [{"role": "assistant", "content": json.dumps({"line": line}, ensure_ascii=False)},
                 {"role": "user", "content": "不合格：" + "；".join(pr) + "。请重写，只输出 JSON。"}]
    # last resort: strip latin + static words mechanically
    line = re.sub(r"[A-Za-z]+", "", line)
    for w in STATIC: line = line.replace(w, "")
    return line
# ---- auto motion-LoRA gate (simple v1: ToriiGate caption keywords; a WD tagger gate can replace this later) ----
BREAST = re.compile(r"\b(breasts?|boobs?|nipples?|bust|topless|cleavage|areolae?)\b", re.I)
FEMALE = re.compile(r"\b(she|her|woman|women|girl|girls|female|futanari)\b", re.I)
MALE_ONLY = re.compile(r"\b(male chest|pectorals?|his chest)\b", re.I)
def decide_loras(caps):
    """Return ({lora: strength}, reason). Bounce on if any panel shows a female with visible breasts."""
    male_only = None
    for i, c in enumerate(caps, 1):
        text = c.get("short", "") + " " + c.get("long", "")
        b, f, m = BREAST.search(text), FEMALE.search(text), MALE_ONLY.search(text)
        if b and f:
            return {"bounce": 0.9}, f'ช่อง {i}: คำบรรยายมี "{b.group(0)}" + ตัวละครหญิง ("{f.group(0)}")'
        if m and not f:
            male_only = f'ช่อง {i}: เจอแต่ "{m.group(0)}" (ผู้ชาย)'
    return {}, (male_only + " → ไม่ใส่") if male_only else "ไม่พบคำว่าหน้าอกในคำบรรยายของทุกช่อง"

NEG = "彩色，上色，3D渲染，照片写实，分格融合，边框位移，跨格渗色，版式改变，镜头平移，镜头缩放，线条模糊，线稿融化，手部畸形，多余手指，脸部扭曲，静止不动，新增对话框，水印"
st = httpx.get(API + "/api/status").json()
import time
while st.get("running") or st.get("queued"):   # never share the GPU with a Wan job — wait for an idle queue
    time.sleep(10); st = httpx.get("http://127.0.0.1:8020/api/status", timeout=10).json()
for arg in sys.argv[1:]:
    tag, src = arg.split(":"); src = int(src)
    cfg = json.load(open(f"{SP}/{tag}.json", encoding="utf-8")); caps = json.load(open(f"{SP}/{tag}_out.json", encoding="utf-8"))["caps"]
    lines = []
    for (zh, _, _), c in zip(cfg["panels"], caps):
        log = []; ln = write_line(c["long"], log); lines.append((zh, ln))
        for a, l, pr in log: print(f"  [{tag} {zh} try{a}] {'OK' if not pr else 'RETRY: ' + '; '.join(pr)}", flush=True)
    B = (f"黑白漫画单页，墨线稿，网点阴影，无彩色。{cfg['layout_zh']}，分镜版式完全固定不变。" + "".join(f"{zh}：{ln}。" for zh, ln in lines)
         + "每一格同时原地持续动起来。镜头完全锁定整页，不缩放不平移，分镜边框、格间留白和文字绝不移动。")
    json.dump({"B3": B}, open(f"{SP}/{tag}_v3.json", "w", encoding="utf-8"), ensure_ascii=False)
    j = httpx.get(f"{API}/api/jobs/{src}").json()
    loras, why = decide_loras(caps)
    print(f"  [{tag}] motion LoRA: {loras or 'off'} ({why})", flush=True)
    p = dict(j["params"], prompt=B, negative=NEG, nag=0, loras=loras, lora_reason=why, pipeline="auto v3")
    p.setdefault("motion_amp", 1.2); p["auto_retry"] = True
    if float(p.get("motion_amp") or 1.0) <= 1.0: p["motion_amp"] = 1.2
    p.pop("attempt", None)
    r = httpx.post(API + "/api/jobs", data={"mode": "i2v", "image_a_name": j["inputs"]["a"], "params": json.dumps(p, ensure_ascii=False),
        "refs": json.dumps([{"role": "first", "from": src}, {"role": "settings", "from": src}, {"role": "seed", "from": src}])}, timeout=30).json()
    print(f"queued #{r['id']} (v3) vs #{src}\n{B}\n", flush=True)
httpx.post("http://127.0.0.1:11434/api/generate", json={"model": MODEL, "keep_alive": 0}, timeout=60)
