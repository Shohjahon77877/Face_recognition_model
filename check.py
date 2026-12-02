import glob, random, cv2, numpy as np, collections
g = collections.defaultdict(list)
for f in glob.glob("data/*/fake/*.jpg"):
    g[f.replace("\\", "/").split("__")[1]].append(f)
for t, fs in g.items():
    pick = random.sample(fs, min(12, len(fs)))
    tiles = [cv2.resize(cv2.imread(f), (160, 160)) for f in pick]
    while len(tiles) % 4: tiles.append(np.zeros((160, 160, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(f"types_{t}.jpg", np.vstack(rows)); print(t, len(fs))