"""Quafu Baihua 全片真机数据 4K 渲染（含片头说明页与 HUD）。
用法:
  python render_full.py out.mp4 [--range r0:r1] [--audio] [--stills DIR] [--intro-sec SEC] [--data-root DIR]
数据目录结构（--data-root 默认取脚本上级目录）：
  work/qf_full/{meta.json,res.npz,chipinfo_<day>.json}
  work/frames_32x24.npy
  fonts/{NotoSansSC-Regular.ttf,NotoSansMono-Regular.ttf}
  pv_audio.m4a（--audio 时）
"""
import os, sys, json, subprocess, datetime, argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--range", default=None, help="原片帧范围 r0:r1（默认全片）")
ap.add_argument("--audio", action="store_true")
ap.add_argument("--stills", default=None, help="只把片头与若干正片帧存为 PNG 到该目录")
ap.add_argument("--stills-frames", default="1200,3300,4800", help="--stills 模式下额外导出的原片帧号，逗号分隔")
ap.add_argument("--intro-sec", default=None, help="覆盖片头每页秒数（测试用）")
ap.add_argument("--data-root", default=None)
ap.add_argument("--fonts-dir", default=None, help="字体目录（默认 <data-root>/fonts）")
ap.add_argument("--audio-file", default=None, help="音轨文件路径（默认 <data-root>/pv_audio.m4a）")
ap.add_argument("--allow-incomplete", action="store_true", help="允许渲染尚未取齐的采样帧（仅测试用）")
ap.add_argument("--audio-only-test", default=None, help="只输出音轨到指定文件，用于独立核对音轨链路")
ap.add_argument("--intro-only", action="store_true", help="只渲染片头（用于片头样段测试）")
ap.add_argument("--audit", action="store_true", help="只检查文字边界与重叠并退出")
ap.add_argument("--dump-text", default=None, help="把所有页面实际绘制的文字导出为 JSON（供审校）")
a = ap.parse_args()

ROOT = a.data_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/work/qf_full"
m = json.load(open(f"{D}/meta.json"))
W, H = m["res"]; f0, f1 = m["frames"]; st = m["step"]; S = m["shots"]
NQ = m["nq"]; P = W * H; K = m["K"]; F = m["sel_frames"]
assert P == 768 and NQ == 128 and P % NQ == 0
TPF = P // NQ  # 每帧任务数 = 6

if a.range:
    r0, r1 = map(int, a.range.split(":"))
else:
    r0, r1 = f0, f1

R = np.load(f"{D}/res.npz")
ones, samp, phys, have = R["ones"], R["sample"], R["phys"], R["have"]
theory = np.load(f"{ROOT}/work/frames_{W}x{H}.npy")
assert theory.shape[0] >= f1

# ---------- 元数据与校准统计 ----------
def bj(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone(datetime.timedelta(hours=8)))

sessions = m["sessions"]
cal_days = sorted(sessions.keys())
p10s = [sessions[d]["median_p1_given0_chosen"] * 100 for d in cal_days if "median_p1_given0_chosen" in sessions[d]]
p01s = [sessions[d]["median_p0_given1_chosen"] * 100 for d in cal_days if "median_p0_given1_chosen" in sessions[d]]

sub_days = sorted(bj(v["t_submit"]).strftime("%Y-%m-%d") for v in m["tasks"].values() if "t_submit" in v)
done_days = sorted(bj(v["t_done"]).strftime("%Y-%m-%d") for v in m["tasks"].values() if "t_done" in v)
first_sub, last_sub = sub_days[0], sub_days[-1]
first_done, last_done = done_days[0], done_days[-1]
n_sub_days = len(set(sub_days))
n_span_days = (datetime.date.fromisoformat(last_done) - datetime.date.fromisoformat(first_sub)).days + 1
done_cnt = sum(1 for v in m["tasks"].values() if v.get("status") == "done")

# 逐帧 6 个任务的 tid、批次、读出误差（本帧比特在所属批次校准中的实测中位数）
frame_tids = []
frame_sess = []
cal_cache = {}
for s in range(F):
    ks = [6 * s + j for j in range(TPF)]
    ts = [m["tasks"][str(k)]["tid"] for k in ks if str(k) in m["tasks"]]
    ds = []
    for k in ks:
        v = m["tasks"].get(str(k))
        ds.append(v["session"] if v and "session" in v else None)
    frame_tids.append(ts)
    frame_sess.append(sorted({d for d in ds if d is not None}))

def frame_err(s):
    if s in cal_cache:
        return cal_cache[s]
    e10, e01 = [], []
    ph = phys[s].reshape(-1)
    for i, q in enumerate(ph):
        k = 6 * s + i // NQ
        t = m["tasks"].get(str(k))
        if not t:
            continue
        sd = sessions.get(t.get("session"), {})
        p10 = sd.get("p1_given0", {}).get(str(int(q)))
        p01 = sd.get("p0_given1", {}).get(str(int(q)))
        if p10 is not None and p01 is not None:
            e10.append(p10); e01.append(p01)
    res = (float(np.median(e10)) if e10 else 0.0, float(np.median(e01)) if e01 else 0.0, len(e10))
    cal_cache[s] = res
    return res

# 芯片信息（按批次日期取 chipinfo_<day>.json）
ci_cache = {}
def chipinfo(day):
    if day not in ci_cache:
        p = f"{D}/chipinfo_{day}.json"
        if not os.path.exists(p):
            files = sorted(x for x in os.listdir(D) if x.startswith("chipinfo_"))
            p = f"{D}/{files[0]}"
        ci_cache[day] = json.load(open(p))
    return ci_cache[day]

# ---------- 字体与颜色 ----------
FDIR = a.fonts_dir or f"{ROOT}/fonts"
FS = f"{FDIR}/NotoSansSC-Regular.ttf"
FM = f"{FDIR}/NotoSansMono-Regular.ttf"
AUDIO_FILE = a.audio_file or f"{ROOT}/pv_audio.m4a"
_fc = {}
def f(sz, mono=False):
    key = (sz, mono)
    if key not in _fc:
        _fc[key] = ImageFont.truetype(FM if mono else FS, sz)
    return _fc[key]

BG = (8, 8, 10); FG = (235, 235, 235); ACC = (255, 170, 60); CY = (120, 200, 255); GR = (160, 160, 160); DG = (105, 105, 115)

def wrap(d, text, font, max_w):
    if not text:
        return [""]
    out, cur = [], ""
    for ch in text:
        t = cur + ch
        if d.textlength(t, font=font) <= max_w:
            cur = t
        else:
            if cur:
                out.append(cur)
            cur = ch
    if cur:
        out.append(cur)
    return out

# ---------- 片头说明页 ----------
PAGES = []
def page_spec():
    pages = []
    # 第 1 页：标题
    pages.append(("title", 6.0, None))
    # 第 2 页：像素 → 比特
    pages.append(("bullets", 8.0, {
        "no": "一", "title": "像素如何编码为量子比特",
        "items": [
            "每个像素对应 1 个量子比特；像素亮度记为 p（0 为黑，1 为白）。",
            "对该比特施加单比特旋转门 Ry(θ)，其中 θ = 2·arcsin(√p)。",
            "制备后测量，测得 1 的概率为 sin²(θ/2) = p，即像素亮度。",
            "黑（p = 0）：不旋转，保持 |0⟩；白（p = 1）：旋转 π，翻转到 |1⟩。",
            "灰（0 < p < 1）：制备在 |0⟩ 与 |1⟩ 的叠加态，测得 1 的概率等于 p。",
        ],
        "swatches": True,
        "note": "全程仅使用单比特门，不使用纠缠（双比特）门。",
    }))
    # 第 3 页：1024 次测量
    pages.append(("bullets", 8.0, {
        "no": "二", "title": "1024 次真机测量得到像素灰度",
        "items": [
            "每个任务包含 128 个量子比特，各编码 1 个像素。",
            f"在 Baihua 真机上将同一电路重复执行 {S} 次，每次在末尾测量 1 次。",
            f"取测得 1 的次数占 {S} 次的比例作为该像素的灰度。",
            f"32×24 = {P} 像素 = 128 比特 × {TPF} 个任务，组成 1 帧画面。",
            f"全片 {K} 个任务；每个采样帧在屏幕上保持显示 {st} 帧（{30/st:g} 帧/秒）。",
        ],
        "bands": True,
        "note": f"{S} 次测量的统计涨落标准差最大为 0.5/√{S} ≈ {100*0.5/np.sqrt(S):.1f}%（p = 0.5 时），未做任何后处理平滑。",
    }))
    # 第 4 页：读出误差
    pages.append(("bullets", 8.0, {
        "no": "三", "title": "画面噪点来自真实硬件误差",
        "items": [
            "噪点主要来自读出误差：量子比特的状态与读出结果不一致。",
            f"白读成黑（制备 |1⟩ 测得 0）：约 8–9%（各批次校准中位数 {min(p01s):.1f}%–{max(p01s):.1f}%，均值 {np.mean(p01s):.1f}%）。",
            f"黑读成白（制备 |0⟩ 测得 1）：约 2%（各批次校准中位数 {min(p10s):.1f}%–{max(p10s):.1f}%，均值 {np.mean(p10s):.1f}%）。",
            "画面为未经校正的原始统计结果：未做读出误差校正，也未使用其他误差缓解方法。",
            f"平台报告的单比特门保真度中位数为 {chipinfo(cal_days[0])['global_info']['single_qubit_gate_fidelity_median']*100:.1f}%（对应门误差约 0.1%，画面噪声以读出误差为主）。",
        ],
        "note": "本片为真机测量数据的可视化，不是量子加速算法，也不表示量子计算在该任务上更快。",
    }))
    # 第 5 页：采样与采集
    pages.append(("bullets", 8.0, {
        "no": "四", "title": "采样方式与真机采集过程",
        "items": [
            f"原片 {f1} 帧（30 帧/秒），每 {st} 帧取 1 帧，共 {F} 个采样帧（{30/st:g} 帧/秒）。",
            f"全片 {K} 个任务，按平台每日 1000 个任务的配额分批提交，另执行每日读出校准任务。",
            f"{first_sub} 首次提交，{last_sub} 提交最后一批，共 {n_sub_days} 个提交日（北京时间）。",
            f"测量结果于 {first_done} 至 {last_done} 返回；从首次提交到最后一批结果返回共跨越 {n_span_days} 个自然日（含首尾日）。",
            "每日先做读出校准，从单比特门保真度 ≥0.99 的比特中按实测读出误差选出 128 个比特使用。",
            "若当日校准未及时返回，先沿用最近一次已完成校准选定的比特；误差数值在该日校准任务返回后补记。",
            "全部原始计数数据、任务编号与代码随 GitHub 仓库公开。",
        ],
        "note": "画面右上方的圆点图为 Baihua 芯片物理比特布局，圆点灰度为该比特本帧测得 1 的比例。",
    }))
    return pages

def draw_header(d, tag):
    d.text((120, 70), tag, font=f(44), fill=ACC)
    d.line([(120, 150), (3720, 150)], fill=(50, 50, 60), width=2)

def draw_footer(d, idx, n):
    d.text((120, 2050), "Quafu 量子计算云平台 · Baihua 超导量子芯片 · 全部画面数据来自真机测量", font=f(34), fill=GR)
    d.text((3540, 2050), f"{idx} / {n}", font=f(34), fill=GR)

def render_title_page(idx, n):
    im = Image.new("RGB", (3840, 2160), BG); d = ImageDraw.Draw(im)
    draw_header(d, "Quafu 量子计算云平台 · Baihua 超导量子芯片")
    d.text((120, 470), "Bad Apple!!", font=f(220), fill=ACC)
    d.text((120, 780), "超导量子芯片真机采样", font=f(116), fill=FG)
    d.line([(120, 980), (3720, 980)], fill=(50, 50, 60), width=3)
    lines = [
        "每个像素对应 1 个量子比特；用单比特旋转门制备到对应概率的叠加态。",
        f"在真机上重复测量 {S} 次，以测得 1 的比例作为像素灰度。",
        "画面噪点来自芯片真实的读出误差，未做读出误差校正。",
    ]
    y = 1060
    for t in lines:
        d.text((120, y), t, font=f(64), fill=FG); y += 110
    d.text((120, 1560), f"全片 {K} 个任务 · 32×24 像素 · {F} 个采样帧 · 仅单比特门、无纠缠门", font=f(48), fill=CY)
    draw_footer(d, idx, n)
    return im

def render_bullets_page(idx, n, spec):
    im = Image.new("RGB", (3840, 2160), BG); d = ImageDraw.Draw(im)
    draw_header(d, f"{spec['no']}、{spec['title']}")
    has_side = spec.get("swatches") or spec.get("bands")
    x0, maxw = 120, (2380 if has_side else 3600)
    y = 230
    fb = f(54); ln = 80
    for it in spec["items"]:
        # 悬挂缩进：首行“· ”，后续行与正文对齐
        bullet = "· "
        bw = d.textlength(bullet, font=fb)
        lines_out = []
        cur = bullet
        for ch in it:
            if d.textlength(cur + ch, font=fb) <= maxw:
                cur += ch
            else:
                lines_out.append(cur)
                cur = ch
        lines_out.append(cur)
        for l in lines_out:
            d.text((x0 + (0 if l.startswith(bullet) else int(round(bw))), y), l, font=fb, fill=FG)
            y += ln
        y += 34
    # 右侧示意图
    if spec.get("swatches"):
        sx, sy, sw, sh, gap = 2560, 260, 340, 220, 30
        cases = [("p = 0（黑）", "|0⟩", 0), ("p = 0.5（灰）", "叠加态", 127), ("p = 1（白）", "|1⟩", 255)]
        yy = 260
        for lab, stt, g in cases:
            d.text((sx, yy), lab, font=f(40), fill=FG)
            d.rectangle([sx, yy + 60, sx + sw, yy + 60 + sh], fill=(g, g, g), outline=GR, width=3)
            d.text((sx + sw + gap + 60, yy + 20), f"→ {stt}", font=f(44), fill=CY)
            if g == 0:
                pass
            yy += 400
        d.text((sx, 1480), "Ry(θ) 作用于 |0⟩，", font=f(38), fill=GR)
        d.text((sx, 1540), "θ = 2·arcsin(√p)", font=f(38, True), fill=GR)
    if spec.get("bands"):
        bx, by, cs = 2500, 300, 28  # 32×24 网格 → 896×672
        cols = [(70, 130, 200), (255, 170, 60), (120, 200, 255), (180, 220, 120), (220, 120, 170), (230, 220, 90)]
        for r in range(24):
            for c in range(32):
                d.rectangle([bx + c * cs + 6, by + r * cs + 6, bx + (c + 1) * cs - 6, by + (r + 1) * cs - 6], fill=(110, 110, 120))
        for t in range(6):
            d.rectangle([bx - 4, by + t * 4 * cs, bx + 32 * cs + 4, by + (t * 4 + 4) * cs - 1], outline=cols[t], width=4)
        for t in range(6):
            yc = by + t * 4 * cs + 2 * cs
            d.text((bx + 32 * cs + 24, yc - 30), f"任务 {t+1}", font=f(32), fill=cols[t])
            d.text((bx + 32 * cs + 24, yc + 6), "128 比特", font=f(30), fill=cols[t])
        d.text((bx, by + 24 * cs + 40), "1 帧 = 32×24 像素", font=f(38), fill=FG)
        d.text((bx, by + 24 * cs + 100), "= 128 比特 × 6 任务", font=f(38), fill=FG)
    # 底部说明
    nb = wrap(d, "说明：" + spec["note"], f(42), 3600)
    yy = 1900
    for l in nb:
        d.text((120, yy), l, font=f(42), fill=CY); yy += 62
    draw_footer(d, idx, n)
    return im

PAGES = page_spec()
PAGE_TIMES = []
if a.intro_sec:
    for _, sec, _ in PAGES:
        PAGE_TIMES.append(float(a.intro_sec))
else:
    for _, sec, _ in PAGES:
        PAGE_TIMES.append(sec)

def page_frame_counts():
    return [int(round(t * 30)) for t in PAGE_TIMES]

INTRO_FRAMES = page_frame_counts()
INTRO_TOTAL = sum(INTRO_FRAMES)
INTRO_SEC = INTRO_TOTAL / 30.0

# ---------- 正片底版 ----------
PW, PH = 1260, 945
AX, BX, PY = 640, 1960, 150

ci0 = chipinfo(cal_days[0])
coords = {v["index"]: v["coordinate"] for v in ci0["qubits_info"].values()}
edges = [v["qubits_index"] for v in ci0["couplers_info"].values()]
TX, TY, TW, TH = 3260, 200, 500, 420
xs = np.array([v[1] for v in coords.values()]); ys = np.array([v[0] for v in coords.values()])
def tp(q):
    r, c = coords[q]
    return TX + 20 + (c - xs.min()) / np.ptp(xs) * (TW - 40), TY + 20 + (r - ys.min()) / np.ptp(ys) * (TH - 40)

base = Image.new("RGB", (3840, 2160), BG); d = ImageDraw.Draw(base)
d.text((40, 60), "Bad Apple!!", font=f(78), fill=ACC)
d.text((40, 165), "超导量子芯片", font=f(48), fill=FG)
d.text((40, 225), "真机测量采样", font=f(48), fill=FG)
d.line([(40, 300), (590, 300)], fill=(50, 50, 60), width=2)
left_lines = [
    ("理论灰度", CY), ("= 像素亮度 p", CY), ("", FG),
    ("真机灰度", ACC), ("= 测得 1 的比例", FG), ("（1024 次测量）", FG), ("", FG),
    ("下方小图：", GR), ("1024 次中抽 1 次", GR), ("的单次测量值", GR), ("", FG),
    ("1 像素 = 1 比特", FG), ("黑→|0⟩  白→|1⟩", FG), ("灰→叠加态", FG), ("θ=2arcsin√p", CY), ("", FG),
    ("仅单比特门", FG), ("无纠缠门", FG), ("无误差校正", FG), ("非量子加速算法", FG),
]
yy = 325
for t, c in left_lines:
    if t:
        d.text((40, yy), t, font=f(38), fill=c)
    yy += 52

d.text((AX, 70), "理论概率  P(1) = sin²(θ/2) = 亮度 p", font=f(44), fill=CY)
d.text((BX, 70), f"真机实测  Quafu Baihua · 每像素 {S} 次测量均值", font=f(44), fill=ACC)
d.text((TX, 70), "物理比特布局", font=f(40), fill=FG)
d.text((TX, 122), "灰度 = 本帧该比特测 1 比例", font=f(28), fill=GR)
for a_, b_ in edges:
    if a_ in coords and b_ in coords:
        d.line([tp(a_), tp(b_)], fill=(70, 70, 80), width=3)
for q in coords:
    x, y_ = tp(q)
    d.ellipse([x - 7, y_ - 7, x + 7, y_ + 7], outline=(90, 90, 100), width=2)

# 底部栏静态文字
SW, SH = 320, 240; SX, SY = 640, 1180
d.text((SX, 1125), "单次测量样本（1024 次中均匀抽取 1 次，取值 0 或 1）", font=f(32), fill=ACC)
bx_lines = [
    "每个任务：128 个比特各编码 1 个像素，同一电路重复测量 1024 次",
    "|0⟩ → Ry(θ) → 测量；测得 1 的比例即该像素的灰度",
    "θ = 2·arcsin(√p)，P(1) = sin²(θ/2) = p",
    "未做读出误差校正；画面为 32×24 像素最近邻放大",
]
yy = 1470
for t in bx_lines:
    d.text((SX, yy), t, font=f(34), fill=FG); yy += 50
d.text((SX, yy + 6), "仅使用单比特门，无纠缠（双比特）门；不是量子加速算法", font=f(34), fill=FG)

d.text((2050, 1125), "Quafu 任务编号（本帧 6 个任务，全部编号见仓库）", font=f(32), fill=ACC)

# 右栏静态标题
d.text((TX, 700), "读出误差（校准中位数）", font=f(32), fill=ACC)

footer_txt = ("数据：北京量子信息科学研究院 Quafu 平台 Baihua 超导量子芯片真机测量；"
              f"全片 {K} 个任务（{first_sub} 至 {last_sub} 分批提交），原始计数与代码随仓库公开")
d.text((40, 2065), footer_txt, font=f(34), fill=GR)

# 布局图中未使用比特点绘制一次；真机帧每次在其上叠画用色点
def render_body_frame(fr):
    s = (fr - f0) // st; sf = f0 + s * st
    im = base.copy(); dd = ImageDraw.Draw(im)
    th = (theory[sf].astype(np.float32) * 255.0).clip(0, 255).astype(np.uint8)
    im.paste(Image.fromarray(th).resize((PW, PH), Image.NEAREST).convert("RGB"), (AX, PY))
    if have[s]:
        qm = (ones[s].astype(np.float32) / S * 255).clip(0, 255).astype(np.uint8)
        sh = (samp[s] * 255).astype(np.uint8)
        im.paste(Image.fromarray(qm).resize((PW, PH), Image.NEAREST).convert("RGB"), (BX, PY))
        im.paste(Image.fromarray(sh).resize((SW, SH), Image.NEAREST).convert("RGB"), (SX, SY))
        ph = phys[s].reshape(-1); fr1 = ones[s].reshape(-1) / S
        acc = {}
        for q, v in zip(ph, fr1):
            acc.setdefault(int(q), []).append(v)
        for q, v in acc.items():
            if q in coords:
                x, yy = tp(q); g = int(30 + 225 * np.mean(v))
                dd.ellipse([x - 10, yy - 10, x + 10, yy + 10], fill=(g, g, g), outline=ACC, width=2)
    p10, p01, _ = frame_err(s)
    day = frame_sess[s][0] if frame_sess[s] else cal_days[0]
    ci = chipinfo(day); gi = ci["global_info"]
    dd.text((TX, 745), f"黑→白 {p10*100:.2f}%", font=f(30), fill=FG)
    dd.text((TX + 305, 748), "P(1|0)", font=f(24, True), fill=GR)
    dd.text((TX, 790), f"白→黑 {p01*100:.2f}%", font=f(30), fill=FG)
    dd.text((TX + 305, 793), "P(0|1)", font=f(24, True), fill=GR)
    dd.text((TX, 860), "状态：", font=f(30), fill=GR)
    dd.text((TX + 95, 860), "已测量" if have[s] else "待取回", font=f(30), fill=(120, 220, 120) if have[s] else (255, 90, 90))
    sds = frame_sess[s] or [cal_days[0]]
    if len(sds) == 1:
        dd.text((TX, 940), "平台校准时间（北京时）", font=f(30), fill=GR)
        dd.text((TX, 982), f"{ci['calibration_time']}", font=f(26, True), fill=FG)
        dd.text((TX, 1035), "校准批次（北京日期）", font=f(30), fill=GR)
        dd.text((TX, 1080), sds[0], font=f(32), fill=FG)
    else:
        dd.text((TX, 940), "校准批次与平台校准时间（北京时）", font=f(28), fill=GR)
        yy = 990
        for sd in sds:
            dd.text((TX, yy), f"批次 {sd}", font=f(28), fill=FG)
            dd.text((TX, yy + 38), f"{chipinfo(sd)['calibration_time']}", font=f(24, True), fill=FG)
            yy += 96
    # 帧号与任务编号
    dd.text((SX, 1810), f"原片第 {fr} 帧（0–{f1-1}）    本画面采样自原片第 {sf} 帧    每 {st} 帧取 1 帧" + ("" if len(frame_tids[s]) == TPF else "（本采样帧任务尚未取齐）"), font=f(32), fill=CY)
    ts = frame_tids[s]
    for j, t in enumerate(ts[:6]):
        dd.text((2050 + (j % 3) * 390, 1185 + (j // 3) * 46), f"{t}", font=f(28, True), fill=FG)
    bnote = "本帧属于同一校准批次" if len(frame_sess[s]) <= 1 else "本帧跨两个校准批次"
    dd.text((2050, 1360), bnote, font=f(28), fill=GR)
    dd.text((2050, 1410), "误差值：各比特所属批次", font=f(26), fill=GR)
    dd.text((2050, 1445), "校准实测值的中位数", font=f(26), fill=GR)
    dd.text((2050, 1520), "平台报告参数", font=f(24), fill=ACC)
    dd.text((2050, 1570), f"T1 中位 {gi['T1_median']:.1f} µs", font=f(28), fill=GR)
    dd.text((2050, 1610), f"T2 中位 {gi['T2_median']:.1f} µs", font=f(28), fill=GR)
    dd.text((2050, 1650), f"单比特门保真度中位 {gi['single_qubit_gate_fidelity_median']*100:.1f}%", font=f(28), fill=GR)
    return im



def dump_text(path):
    orig = ImageDraw.Draw
    out = {}
    def make_tracked(im):
        d = orig(im); rec = []
        class W:
            def __init__(self, d): self.d = d
            def text(self, xy, text, font=None, **kw):
                if text: rec.append({"x": xy[0], "y": xy[1], "size": font.size, "text": text})
                return self.d.text(xy, text, font=font, **kw)
            def __getattr__(self, k): return getattr(self.d, k)
        cur.append(rec); return W(d)
    items = [("intro_%d" % (i + 1), (lambda i=i, k=k, sp=sp: render_title_page(i + 1, len(PAGES)) if k == "title" else render_bullets_page(i + 1, len(PAGES), sp))) for i, (k, _, sp) in enumerate(PAGES)]
    items += [("body_sample_frame_%d" % fr, (lambda fr=fr: render_body_frame(fr))) for fr in (1200, 1588)]
    for name, fn in items:
        cur = []
        ImageDraw.Draw = make_tracked
        try:
            fn()
        finally:
            ImageDraw.Draw = orig
        out[name] = cur[0]
    json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)

# ---------- 版式审计：文字出界与重叠 ----------
def _rects_overlap(a, b, tol=2):
    return (min(a[2], b[2]) - max(a[0], b[0]) > tol) and (min(a[3], b[3]) - max(a[1], b[1]) > tol)

def run_audit():
    orig = ImageDraw.Draw
    problems = []
    def make_tracked(im):
        d = orig(im)
        rec = []
        class W:
            def __init__(self, d): self.d = d
            def text(self, xy, text, font=None, **kw):
                if text:
                    rec.append((text, self.d.textbbox(xy, text, font=font)))
                return self.d.text(xy, text, font=font, **kw)
            def __getattr__(self, k): return getattr(self.d, k)
        W._rec = rec
        cur.append(rec)
        return W(d)
    for name, fn in [("intro_%d" % (i + 1), (lambda i=i, k=k, sp=sp: render_title_page(i + 1, len(PAGES)) if k == "title" else render_bullets_page(i + 1, len(PAGES), sp))) for i, (k, _, sp) in enumerate(PAGES)]:
        cur = []
        ImageDraw.Draw = make_tracked
        try:
            fn()
        finally:
            ImageDraw.Draw = orig
        rec = cur[0]
        for t, b in rec:
            if b[0] < 0 or b[1] < 0 or b[2] > 3840 or b[3] > 2160:
                problems.append((name, "out_of_canvas", t, b))
            if b[2] > 3740:
                problems.append((name, "right_margin", t, b))
            if b[3] > 2100:
                problems.append((name, "bottom_margin", t, b))
        for i in range(len(rec)):
            for j in range(i + 1, len(rec)):
                if _rects_overlap(rec[i][1], rec[j][1]):
                    problems.append((name, "overlap", rec[i][0], rec[i][1], rec[j][0], rec[j][1]))
    for fr in [0, 256, 1588, 2252, 3684, 1200, 3300, 6568]:
        name = "body_%d" % fr
        cur = []
        ImageDraw.Draw = make_tracked
        try:
            render_body_frame(fr)
        finally:
            ImageDraw.Draw = orig
        rec = cur[0]
        for t, b in rec:
            if b[0] < 0 or b[1] < 0 or b[2] > 3840 or b[3] > 2160:
                problems.append((name, "out_of_canvas", t, b))
            if b[2] > 3800:
                problems.append((name, "right_margin", t, b))
            if b[3] > 2120:
                problems.append((name, "bottom_margin", t, b))
        for i in range(len(rec)):
            for j in range(i + 1, len(rec)):
                if _rects_overlap(rec[i][1], rec[j][1]):
                    problems.append((name, "overlap", rec[i][0], rec[i][1], rec[j][0], rec[j][1]))
    print("AUDIT problems:", len(problems))
    for p in problems[:80]:
        print(p)
    return len(problems)

# ---------- 输出 ----------
if a.dump_text:
    dump_text(a.dump_text); sys.exit(0)
if a.audit:
    sys.exit(1 if run_audit() else 0)
if a.stills:
    os.makedirs(a.stills, exist_ok=True)
    for i, ((kind, _, spec), nf) in enumerate(zip(PAGES, INTRO_FRAMES)):
        im = render_title_page(i + 1, len(PAGES)) if kind == "title" else render_bullets_page(i + 1, len(PAGES), spec)
        p = f"{a.stills}/intro_{i+1}.png"; im.save(p); print("saved", p, "frames", nf, flush=True)
    for fr in [int(x) for x in a.stills_frames.split(",") if x]:
        p = f"{a.stills}/body_{fr:04d}.png"
        render_body_frame(fr).save(p); print("saved", p, flush=True)
    sys.exit(0)

if not a.stills and not a.audit and not a.dump_text and not a.intro_only and not a.allow_incomplete:
    s_lo = max(0, (r0 - f0) // st); s_hi = min(F, (r1 - f0 + st - 1) // st)
    miss = int(np.sum(~have[s_lo:s_hi]))
    if miss:
        raise SystemExit(f"范围内有 {miss} 个采样帧尚未取齐（{s_lo}..{s_hi - 1}），拒绝渲染正式片；测试请加 --allow-incomplete")

ffmpeg = "/opt/homebrew/bin/ffmpeg" if os.path.exists("/opt/homebrew/bin/ffmpeg") else "ffmpeg"
cmd = [ffmpeg, "-y", "-loglevel", "error",
       "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "3840x2160", "-r", "30", "-i", "-"]
body_dur = (r1 - r0) / 30.0 if not a.intro_only else 0.0
total_dur = INTRO_SEC + body_dur
has_audio = bool(a.audio and body_dur > 0)
if has_audio:
    cmd += ["-ss", f"{r0/30:.6f}", "-i", AUDIO_FILE]
cmd += ["-map", "0:v:0"]
if has_audio:
    cmd += ["-map", "1:a:0"]
cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-r", "30"]
if has_audio:
    # 两遍 loudnorm：先测原始片段（不含片头静音），再线性归一到 -14 LUFS
    mp = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-ss", f"{r0/30:.6f}", "-t", f"{body_dur:.6f}",
                         "-i", AUDIO_FILE, "-vn", "-af", "loudnorm=I=-14:TP=-1:LRA=11:print_format=json",
                         "-f", "null", "-"], capture_output=True, text=True).stderr
    import re as _re
    js = json.loads(_re.search(r"\{\s*\"input_i\".*?\}", mp, _re.S).group(0))
    ln = (f"loudnorm=I=-14:TP=-1:LRA=11:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
          f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
    cmd += ["-af", f"{ln},adelay={int(round(INTRO_SEC*1000))}:all=1", "-c:a", "aac", "-b:a", "320k", "-ar", "48000"]
cmd += ["-t", f"{total_dur:.6f}", a.out]
if a.audio_only_test:
    acmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{r0/30:.6f}", "-i", AUDIO_FILE, "-map", "0:a:0"]
    for i, c in enumerate(cmd):
        if c == "-af":
            acmd += ["-af", cmd[i + 1]]; break
    subprocess.run(acmd + ["-t", f"{total_dur:.6f}", a.audio_only_test], check=True)
    print("wrote audio-only test", a.audio_only_test, "dur", total_dur)
    sys.exit(0)
pp = subprocess.Popen(cmd, stdin=subprocess.PIPE)
try:
    for i, ((kind, _, spec), nf) in enumerate(zip(PAGES, INTRO_FRAMES)):
        im = render_title_page(i + 1, len(PAGES)) if kind == "title" else render_bullets_page(i + 1, len(PAGES), spec)
        b = im.tobytes()
        for _ in range(nf):
            pp.stdin.write(b)
    if not a.intro_only:
        for fr in range(r0, r1):
            pp.stdin.write(render_body_frame(fr).tobytes())
finally:
    pp.stdin.close(); rc = pp.wait()
print("rendered", a.out, "intro_frames", INTRO_TOTAL, "body_frames", 0 if a.intro_only else (r1 - r0), "rc", rc, flush=True)
