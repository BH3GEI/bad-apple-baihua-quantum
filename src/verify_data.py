"""独立核对开源数据：任务表、映射、原始计数与成片用灰度（res.npz）是否一致，并计算与理论亮度的相关性。
用法:
  python verify_data.py --data-dir <含 meta.json 与 res.npz 的目录> \
                        [--raw-dir <含 raw_*.json.gz 与 t_*.npz 的目录>] \
                        [--theory frames_32x24.npy] [--limit N]
--limit N 只核对前 N 个任务（快速抽查），默认核对全部。
"""
import argparse, csv, glob, gzip, json, os, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--raw-dir", default=None)
ap.add_argument("--theory", default=None)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

D = a.data_dir
m = json.load(open(os.path.join(D, "meta.json")))
W, H = m["res"]; P = W * H; NQ = m["nq"]; S = m["shots"]; F = m["sel_frames"]; st = m["step"]; f0 = m["frames"][0]

def parse_ones(r, n):
    mp = dict((int(c), int(q)) for q, c in re.findall(r"measure q\[(\d+)\] -> c\[(\d+)\]", r["transpiled"]))
    ones = np.zeros(n, np.int64)
    for s_, v in r["count"].items():
        ones += (np.frombuffer(s_[::-1].encode(), np.uint8)[:n] == 49).astype(np.int64) * v
    return ones, np.array([mp.get(i, -1) for i in range(n)])

errors = []

# 1. res.npz 与 meta 一致性
res_path = os.path.join(D, "res.npz")
if os.path.exists(res_path):
    R = np.load(res_path)
    ones_res, have, tids, sess = R["ones"], R["have"], R["tid"], R["session"]
    if ones_res.shape != (F, H, W):
        errors.append(f"res.npz shape {ones_res.shape} 应为 {(F, H, W)}")
    for s in range(F):
        if have[s] and not np.all(ones_res[s] >= 0):
            errors.append(f"res.npz 第 {s} 个采样帧标记为完整但含未取回像素")
    # 每帧第一个任务的 tid 与 meta 核对
    mismatch_tid = 0
    for s in range(F):
        t = m["tasks"].get(str(6 * s))
        if t and have[s] and tids[s] != t["tid"]:
            mismatch_tid += 1
    if mismatch_tid:
        errors.append(f"res.npz 记录的帧任务编号有 {mismatch_tid} 处与 meta.json 不一致")
else:
    ones_res = None

# 2. task_table.csv 与 meta 核对
tt = os.path.join(D, "task_table.csv")
if os.path.exists(tt):
    rows = list(csv.DictReader(open(tt, encoding="utf-8")))
    for row in rows:
        k = int(row["task_index"]); t = m["tasks"].get(str(k))
        if t and (str(t["tid"]) != row["quafu_tid"] or t["session"] != row["session_date_bj"]):
            errors.append(f"task_table 第 {k} 行与 meta 不一致")
            break
    print(f"task_table.csv 行数 {len(rows)}，已核对与 meta 一致性")
pm_path = os.path.join(D, "phys_map.npz")
if os.path.exists(pm_path) and a.raw_dir:
    pm = np.load(pm_path)
    bad_pm = 0
    for k in range(m["K"]):
        tp = os.path.join(a.raw_dir, f"t_{k:05d}.npz")
        if os.path.exists(tp) and not np.array_equal(pm[k], np.load(tp)["phys"]):
            bad_pm += 1
    if bad_pm:
        errors.append(f"phys_map.npz 有 {bad_pm} 行与逐任务 phys 不一致")

# 3. 原始计数与逐任务 npz 核对
n_check = 0
if a.raw_dir:
    ks = sorted(int(k) for k in m["tasks"])
    if a.limit:
        ks = ks[:a.limit]
    rebuilt = np.full((len(ks), NQ), -1, np.int64)
    pos_of = {k: i for i, k in enumerate(ks)}
    for k in ks:
        rp = os.path.join(a.raw_dir, f"raw_{k:05d}.json.gz")
        tp = os.path.join(a.raw_dir, f"t_{k:05d}.npz")
        if not os.path.exists(rp):
            continue
        r = json.load(gzip.open(rp, "rt"))
        if str(r.get("tid")) != str(m["tasks"][str(k)]["tid"]):
            errors.append(f"任务 {k} 原始文件 tid 与 meta 不一致")
        ones, phys = parse_ones(r, NQ)
        if os.path.exists(tp):
            z = np.load(tp)
            if not np.array_equal(ones, z["ones"]) or not np.array_equal(phys, z["phys"]):
                errors.append(f"任务 {k} 的原始计数重算与 t_{k:05d}.npz 不一致")
        rebuilt[pos_of[k]] = ones
        n_check += 1
    if ones_res is not None and n_check:
        # 与 res.npz 对齐（只比较全部像素都已在本次核对范围内的采样帧）
        max_k = max(pos_of.keys())
        s_ok = [s for s in range(F) if (6 * s + 5) <= max_k and all(k in pos_of and rebuilt[pos_of[k], 0] >= 0 for k in range(6 * s, 6 * s + 6))]
        bad = 0
        for s in s_ok:
            arr = rebuilt[[pos_of[6 * s + j] for j in range(6)]].reshape(H, W)
            if not np.array_equal(arr, ones_res[s]):
                bad += 1
        if bad:
            errors.append(f"有 {bad} 个采样帧的原始计数重算与 res.npz 不一致")
        print(f"已核对原始计数任务 {n_check} 个（其中可与 res.npz 完整对齐的采样帧 {len(s_ok)} 个）")

# 4. 与理论亮度相关性
if a.theory and ones_res is not None:
    th = np.load(a.theory)
    sel = (np.arange(F) * st + f0)
    ths = th[sel].astype(np.float64)
    idx = np.where(have)[0]
    gray = ones_res[idx].astype(np.float64) / S
    r_all = float(np.corrcoef(gray.ravel(), ths[idx].ravel())[0, 1])
    rs = [float(np.corrcoef(ones_res[i].astype(float).ravel(), ths[i].ravel())[0, 1]) for i in idx]
    print(f"完整采样帧 {len(idx)}/{F}；整体 Pearson r = {r_all:.5f}；逐帧 r 中位数 = {np.median(rs):.4f}，10% 分位 = {np.percentile(rs, 10):.4f}")

print("ERRORS:", len(errors))
for e in errors[:20]:
    print(" -", e)
sys.exit(1 if errors else 0)
