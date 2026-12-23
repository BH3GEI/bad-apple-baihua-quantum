"""把 qf_<tag>/t_*.npz 组装成 work/qf_<tag>/res.npz：ones[F,H,W]、sample[F,H,W]、phys[F,H,W]、tid_first[F]、have[F]"""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag = sys.argv[1]; root_dir = sys.argv[2] if len(sys.argv) > 2 else ROOT; D = f"{root_dir}/work/qf_{tag}"; m = json.load(open(f"{D}/meta.json"))
W, H = m["res"]; P = W*H; N = m["nq"] if "nq" in m else len(m["qubits_target"]); F = m["sel_frames"]
ones = np.full(F*P + N, -1, np.int16); samp = np.zeros(F*P + N, np.uint8); phys = np.full(F*P + N, -1, np.int16)
tid = np.zeros(F, np.int64); have = np.zeros(F, bool); sess = np.array([""]*F, dtype=object)
for k_s, t in m["tasks"].items():
    if t.get("status") != "done": continue
    k = int(k_s); d = np.load(f"{D}/t_{k:05d}.npz")
    ones[k*N:(k+1)*N] = d["ones"]; samp[k*N:(k+1)*N] = d["sample"]; phys[k*N:(k+1)*N] = d["phys"]
for f in range(F):
    k0 = (f*P)//N
    if str(k0) in m["tasks"]: tid[f] = m["tasks"][str(k0)]["tid"]; sess[f] = m["tasks"][str(k0)].get("session", "")
    have[f] = (ones[f*P:(f+1)*P] >= 0).all()
np.savez_compressed(f"{D}/res.npz", ones=ones[:F*P].reshape(F, H, W), sample=samp[:F*P].reshape(F, H, W), phys=phys[:F*P].reshape(F, H, W), tid=tid, have=have, session=sess.astype(str))
print("assembled", tag, "frames complete", int(have.sum()), "/", F)
