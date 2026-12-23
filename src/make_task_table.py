"""生成任务表与物理比特映射表（供开源数据核对）。
输出：task_table.csv（每任务一行）、phys_map.npz（shape = (K, 128) int16，第 k 行第 j 列为该任务第 j 个逻辑比特映射到的物理比特编号）。
用法: python make_task_table.py --root . --out-dir data
"""
import argparse, csv, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap.add_argument("--out-dir", default=None)
a = ap.parse_args()
D = os.path.join(a.root, "work", "qf_full")
out_dir = a.out_dir or os.path.join(a.root, "data")
os.makedirs(out_dir, exist_ok=True)
m = json.load(open(os.path.join(D, "meta.json")))
W, H = m["res"]; P = W * H; NQ = m["nq"]; F = m["sel_frames"]; st = m["step"]; f0, _ = m["frames"]

with open(os.path.join(out_dir, "task_table.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["task_index", "quafu_tid", "session_date_bj", "pixel_start_global", "sample_idx_first", "status"])
    for k in range(m["K"]):
        t = m["tasks"].get(str(k), {})
        w.writerow([k, t.get("tid", ""), t.get("session", ""), k * NQ, (k * NQ) // P, t.get("status", "")])

phys_map = np.full((m["K"], NQ), -1, np.int16)
for k_s, t in m["tasks"].items():
    if t.get("status") != "done":
        continue
    k = int(k_s)
    phys_map[k] = np.load(os.path.join(D, f"t_{k:05d}.npz"))["phys"].astype(np.int16)
with open(os.path.join(out_dir, "phys_map.npz"), "wb") as f:
    np.save(f, phys_map)
print("wrote task_table.csv and phys_map.npz to", out_dir)
