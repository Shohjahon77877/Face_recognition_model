import glob, cv2, numpy as np, collections
d = collections.defaultdict(list)
for f in glob.glob("data/train/*/*.jpg"):
    typ = f.replace("\\", "/").split("__")[1] if "__" in f else "?"
    d[typ].append(cv2.imread(f, 0).mean())
for k, v in sorted(d.items()): print(f"{k:8s} n={len(v):4d} brightness={np.mean(v):.0f}")