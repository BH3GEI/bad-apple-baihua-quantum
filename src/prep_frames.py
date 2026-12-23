"""把原作 6570 帧剪影图降采样为亮度矩阵 p（1 为白），保存为 float16 numpy 文件。
用法: python prep_frames.py --src-dir <含 s_0000.png..s_6569.png 的目录> --out-dir work [--res 32x24]
"""
import argparse, os, numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--src-dir", required=True)
ap.add_argument("--out-dir", default="work")
ap.add_argument("--res", default="32x24,64x48")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
for r in a.res.split(","):
    W, H = map(int, r.split("x"))
    arr = np.zeros((6570, H, W), np.float16)
    for i in range(6570):
        im = Image.open(os.path.join(a.src_dir, "s_%04d.png" % i)).convert("L").resize((W, H), Image.BOX)
        arr[i] = np.asarray(im, np.float32) / 255.0
    np.save(os.path.join(a.out_dir, f"frames_{W}x{H}.npy"), arr)
    print(W, H, "mean p = %.4f" % float(arr.astype(np.float32).mean()), flush=True)
