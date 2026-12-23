"""全片真机采样（Quafu Baihua，可续跑，按北京时间每日配额）。
每个北京自然日首次运行：跑 2 个读出校准任务（全 |0>、全 |1>，覆盖所有单比特门保真度 ≥0.99 的比特），
按实测读出误差选出 NQ 个比特（P(1|0)+P(0|1) 最小者）作为当日目标比特。
像素流：帧 0..6569 每 step 帧取 1 帧，行优先展开，每 NQ 个像素一个任务。
用法: qf_full.py [--quota 1000] [--batch 25]   输出 work/qf_full/"""
import sys, os, json, gzip, time, re, argparse, random, datetime, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qf
ap = argparse.ArgumentParser(); ap.add_argument("--quota", type=int, default=1000); ap.add_argument("--batch", type=int, default=25)
ap.add_argument("--nq", type=int, default=128); ap.add_argument("--res", default="32x24"); ap.add_argument("--step", type=int, default=4)
ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), help="项目根目录")
a = ap.parse_args()
W, H = map(int, a.res.split("x")); D = f"{a.root}/work/qf_full"; os.makedirs(D, exist_ok=True); mf = f"{D}/meta.json"
def bj(ts=None): return datetime.datetime.fromtimestamp(ts or time.time(), datetime.timezone(datetime.timedelta(hours=8)))
def save(): json.dump(meta, open(mf + ".tmp", "w")); os.replace(mf + ".tmp", mf)
meta = json.load(open(mf)) if os.path.exists(mf) else {"chip": "Baihua", "res": [W, H], "step": a.step, "frames": [0, 6570], "shots": 1024,
                                                       "nq": a.nq, "sessions": {}, "tasks": {}}
NQ = meta["nq"]; P = W*H; sel = list(range(0, 6570, meta["step"]))
fr = np.load(f"{a.root}/work/frames_{W}x{H}.npy")[sel].astype(np.float64).reshape(-1)
K = -(-fr.size // NQ); pad = np.zeros(K*NQ); pad[:fr.size] = fr
TH = (2*np.arcsin(np.sqrt(np.clip(pad, 0, 1)))).reshape(K, NQ); meta["K"] = K; meta["sel_frames"] = len(sel)
t = qf.task(); today = bj().strftime("%Y-%m-%d")
def used_today():
    n = sum(1 for v in meta["tasks"].values() if bj(v["t_submit"]).strftime("%Y-%m-%d") == today)
    return n + (2 if today in meta["sessions"] else 0)
def poll(tids, deadline):
    """轮询一组 tid 直到全部有结果或到期；返回 {tid: result}，单个超时不抛异常。"""
    got = {}; left = list(tids)
    while left:
        nerr = 0
        for tid in list(left):
            try: r = t.request(f"{t.URL}/task/result/{tid}")
            except Exception as e: nerr += 1; continue
            if isinstance(r, dict) and r: got[tid] = r; left.remove(tid)
        if nerr: print(f"取结果异常 {nerr} 个，稍后重试", flush=True)
        if not left or time.time() > deadline: break
        time.sleep(15)
    return got
def qlen():
    try: return t.status(0).get("Baihua")
    except Exception: return None
def parse(r, n):
    mp = dict((int(c), int(q)) for q, c in re.findall(r"measure q\[(\d+)\] -> c\[(\d+)\]", r["transpiled"]))
    ones = np.zeros(n, np.int32)
    for s, v in r["count"].items(): ones += (np.frombuffer(s[::-1].encode(), np.uint8)[:n] == 49).astype(np.int32) * v
    return ones, np.array([mp.get(i, -1) for i in range(n)])
def finish_cal(day, ids, got, cand):
    res = {}
    for nm in ("cal0", "cal1"):
        r = got[ids[nm]]
        with gzip.open(f"{D}/cal_{day}_{nm}.json.gz", "wt") as g: json.dump(r, g, default=str)
        ones, phys = parse(r, len(cand)); res[nm] = {int(q): o/1024 for q, o in zip(phys, ones)}
    err = {q: res["cal0"][q] + (1 - res["cal1"][q]) for q in res["cal0"] if q in res["cal1"]}
    s0 = meta["sessions"].get(day, {})
    chosen = s0["qubits"] if s0.get("cal_pending") else sorted(sorted(err, key=err.get)[:NQ])
    s0.update({"cal_tids": {nm: ids[nm] for nm in ("cal0", "cal1")}, "qubits": chosen,
               "p1_given0": {str(q): res["cal0"][q] for q in err}, "p0_given1": {str(q): 1-res["cal1"][q] for q in err},
               "median_p1_given0_chosen": float(np.median([res["cal0"][q] for q in chosen if q in res["cal0"]])),
               "median_p0_given1_chosen": float(np.median([1-res["cal1"][q] for q in chosen if q in res["cal1"]]))})
    s0.pop("cal_pending", None); meta["sessions"][day] = s0; meta.get("cal_pending", {}).pop(day, None); save()
    print(f"{day} 校准完成：候选 {len(cand)}，选用 {len(chosen)}；选用比特 P(1|0) 中位 {s0['median_p1_given0_chosen']:.3f}，P(0|1) 中位 {s0['median_p0_given1_chosen']:.3f}", flush=True)
if today not in meta["sessions"]:
    cf = f"{D}/chipinfo_{today}.json"
    if os.path.exists(cf): ci = json.load(open(cf))
    else: ci = qf.chip(); json.dump(ci, open(cf, "w"), default=str)
    cand = sorted(v["index"] for v in ci["qubits_info"].values() if v["fidelity"] >= 0.99)
    res = {}; ids = meta.setdefault("cal_pending", {}).get(today)
    if ids: cand = ids["cand"]
    else:
        ids = {nm: qf.submit(t, f"ba_full_{nm}_{today}", [th]*len(cand), cand) for nm, th in [("cal0", 0.0), ("cal1", np.pi)]}
        ids["cand"] = cand; meta["cal_pending"][today] = ids; save()
    print("校准任务", ids["cal0"], ids["cal1"], "平台队列", qlen(), flush=True)
    got = poll([ids["cal0"], ids["cal1"]], time.time() + 600)
    if len(got) == 2: finish_cal(today, ids, got, cand)
    else:
        prev = max(d for d, v in meta["sessions"].items() if "p1_given0" in v)
        meta["sessions"][today] = {"cal_tids": {nm: ids[nm] for nm in ("cal0", "cal1")}, "calibration_time": ci["calibration_time"],
                                   "global_info": ci["global_info"], "qubits": meta["sessions"][prev]["qubits"], "qubits_from": prev, "cal_pending": True}
        save(); print(f"{today} 校准 10 分钟内未返回（平台排队），先沿用 {prev} 校准所选比特提交；当日校准返回后补记", flush=True)
Q = meta["sessions"][today]["qubits"]; rng = random.Random(today)
pending = [k for k in range(K) if meta["tasks"].get(str(k), {}).get("status") == "submitted"]
fresh = [k for k in range(K) if str(k) not in meta["tasks"] or meta["tasks"][str(k)]["status"] == "failed"]
room = max(0, a.quota - used_today()); todo = pending + fresh[:room]
print(f"K={K} 已完成 {sum(1 for v in meta['tasks'].values() if v['status']=='done')}，待取回 {len(pending)}，今日余额 {room}，本次 {len(todo)}", flush=True)
def handle(k, tid, r):
    if "count" not in r:
        meta["tasks"][str(k)].update(status="failed", info=str(r)[:300]); print("失败", k, str(r)[:200], flush=True); return
    ones, phys = parse(r, NQ); cnt = r["count"]; keys = list(cnt)
    samp = keys[rng.choices(range(len(keys)), weights=[cnt[x] for x in keys])[0]]
    sample = (np.frombuffer(samp[::-1].encode(), np.uint8)[:NQ] == 49).astype(np.uint8)
    np.savez(f"{D}/t_{k:05d}.npz", ones=ones.astype(np.int16), sample=sample, phys=phys.astype(np.int16))
    with gzip.open(f"{D}/raw_{k:05d}.json.gz", "wt") as g: json.dump({"tid": tid, "count": cnt, "transpiled": r.get("transpiled"), "chip": r.get("chip")}, g)
    meta["tasks"][str(k)].update(status="done", t_done=time.time())
# 阶段一：先把当日配额全部提交（平台排队时，配额按提交日计，先占住）
nsub = 0
for k in fresh[:room]:
    tid = None
    for att in range(5):
        try:
            tid = qf.submit(t, f"ba_full_{k}", [float(x) for x in TH[k]], Q)
            if isinstance(tid, int): break
            print("submit 返回", str(tid)[:200], flush=True); tid = None; time.sleep(30)
        except Exception as e: print("submit err", str(e)[:120], flush=True); time.sleep(30)
    if tid is None: print("提交连续失败，暂停提交，转入取结果", flush=True); break
    meta["tasks"][str(k)] = {"tid": tid, "status": "submitted", "t_submit": time.time(), "session": today}; nsub += 1
    if nsub % 25 == 0: save(); print(f"已提交 {nsub}  {time.strftime('%H:%M:%S')}  平台队列 {qlen()}", flush=True)
save(); print(f"本次提交 {nsub}", flush=True)
# 阶段二：轮询全部待取回任务，直到取完或到北京时间次日 0 点前 20 分钟（下一次定时会接着取）
end = bj().replace(hour=23, minute=40, second=0, microsecond=0).timestamp()
while True:
    for day, cp in list(meta.get("cal_pending", {}).items()):
        if not meta["sessions"].get(day, {}).get("cal_pending"): continue
        g = poll([cp["cal0"], cp["cal1"]], 0)
        if len(g) == 2: finish_cal(day, cp, g, cp["cand"])
    pend = {int(k): v["tid"] for k, v in meta["tasks"].items() if v["status"] == "submitted"}
    calp = any(v.get("cal_pending") for v in meta["sessions"].values())
    if (not pend and not calp) or time.time() > end: break
    got = poll(list(pend.values()), min(end, time.time() + 600))
    inv = {v: k for k, v in pend.items()}
    for tid, r in got.items(): handle(inv[tid], tid, r)
    save(); print(f"取回 {len(got)}，待取回 {len(pend)-len(got)}，全片完成 {sum(1 for v in meta['tasks'].values() if v['status']=='done')}  {time.strftime('%H:%M:%S')}  平台队列 {qlen()}", flush=True)
print("本次结束；全片完成", sum(1 for v in meta["tasks"].values() if v["status"] == "done"), "/", K, flush=True)
