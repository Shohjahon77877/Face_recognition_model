import glob, os, shutil, collections

files = glob.glob("data/*/*/*.jpg")
groups = collections.defaultdict(list)      # (type, video) -> files
for f in files:
    name = os.path.basename(f)[:-4]         # person__type__video_frame
    person, typ, rest = name.split("__")
    vid, frame = rest.split("_")
    groups[(typ, int(vid))].append((int(frame), f, person, typ, vid, frame))

by_type = collections.defaultdict(list)
for (typ, vid) in groups: by_type[typ].append(vid)

assign = {}
for typ, vids in by_type.items():
    vids = sorted(vids); n = len(vids)
    for i, v in enumerate(vids):
        if n >= 3:   sp = "test" if i == n - 1 else "val" if i == n - 2 else "train"
        elif n == 2: sp = "train" if i == 0 else "val"
        else:        sp = None              # one video: split by time below
        assign[(typ, v)] = sp

moves = []
for (typ, vid), items in groups.items():
    items.sort()
    sp = assign[(typ, vid)]
    for k, (frame, f, person, t, v, fr) in enumerate(items):
        s = sp or ("train" if k < 0.7 * len(items) else "val" if k < 0.85 * len(items) else "test")
        lab = "real" if t == "real" else "fake"
        moves.append((f, f"data/{s}/{lab}/{person}__{t}__{v}_{fr}.jpg"))

for src, dst in moves:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.abspath(src) != os.path.abspath(dst): shutil.move(src, dst)

for s in ("train", "val", "test"):
    for lab in ("real", "fake"):
        print(s, lab, len(glob.glob(f"data/{s}/{lab}/*.jpg")))