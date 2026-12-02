import os, sys, glob, random, cv2
from common import detect_face, crop_face
random.seed(0)

root = sys.argv[1]
N_REAL = int(sys.argv[2]) if len(sys.argv) > 2 else 600
N_FAKE = int(sys.argv[3]) if len(sys.argv) > 3 else 900

files = [f for f in glob.glob(os.path.join(root, "**", "*.*"), recursive=True)
         if f.lower().endswith((".jpg", ".jpeg", ".png"))]
train = [f for f in files if "train" in f.lower()]
if train: files = train                     # prefer the dataset's own training part

def label_of(path):
    parts = path.lower().replace("\\", "/").split("/")
    if any("spoof" in p or "fake" in p or "attack" in p for p in parts): return "fake"
    if any(p in ("real", "live") or p.startswith("real") or p.startswith("live") for p in parts): return "real"
    return None

by = {"real": [], "fake": []}
for f in files:
    l = label_of(f)
    if l: by[l].append(f)
print({k: len(v) for k, v in by.items()}, "found")

for label, n in (("real", N_REAL), ("fake", N_FAKE)):
    random.shuffle(by[label]); os.makedirs(f"data/train/{label}", exist_ok=True); k = 0
    for f in by[label]:
        if k >= n: break
        im = cv2.imread(f)
        if im is None: continue
        box = detect_face(im)
        crop = crop_face(im, box) if box is not None else cv2.resize(im, (224, 224))
        cv2.imwrite(f"data/train/{label}/pub__{label}__{k}.jpg", crop); k += 1
    print(label, "added", k)