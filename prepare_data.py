import os, sys, glob, argparse, random, cv2
from common import detect_face, crop_face

IMG = (".jpg", ".jpeg", ".png", ".webp")
VID = (".mp4", ".mov", ".avi", ".mkv")

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="raw")
ap.add_argument("--out", default="data")
ap.add_argument("--val", default="")
ap.add_argument("--test", default="")
ap.add_argument("--every", type=float, default=0.25, help="seconds between frames from videos")
a = ap.parse_args()

people = sorted(d for d in os.listdir(a.raw) if os.path.isdir(os.path.join(a.raw, d)))
val = set(filter(None, a.val.split(",")))
test = set(filter(None, a.test.split(",")))
if not val and not test:
    random.seed(0); p = people[:]; random.shuffle(p)
    n = len(p); nt = max(1, round(n * 0.2)); nv = max(1, round(n * 0.2))
    test, val = set(p[:nt]), set(p[nt:nt + nv])
split_of = lambda p: "test" if p in test else "val" if p in val else "train"
print("val people:", sorted(val), "test people:", sorted(test))

def frames(path):
    if path.lower().endswith(IMG):
        im = cv2.imread(path)
        if im is not None: yield im
        return
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(fps * a.every)); i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % step == 0: yield f
        i += 1
    cap.release()

counts = {}
for p in people:
    for t in ("real", "print", "screen", "replay"):
        files = sorted(glob.glob(os.path.join(a.raw, p, t, "*")))
        label = "real" if t == "real" else "fake"
        sp = split_of(p)
        os.makedirs(os.path.join(a.out, sp, label), exist_ok=True)
        n = 0
        for fi, f in enumerate(files):
            if not f.lower().endswith(IMG + VID): continue
            for k, fr in enumerate(frames(f)):
                box = detect_face(fr)
                if box is None: continue
                c = crop_face(fr, box)
                cv2.imwrite(os.path.join(a.out, sp, label, f"{p}__{t}__{fi}_{k}.jpg"), c)
                n += 1
        counts[(sp, label)] = counts.get((sp, label), 0) + n
        print(f"{p:12s} {t:7s} -> {sp:5s} {n} crops")
print("\nTotals:")
for k in sorted(counts): print(k, counts[k])
