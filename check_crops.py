import glob, random, cv2, numpy as np
for split in ("train", "val", "test"):
    for lab in ("real", "fake"):
        fs = glob.glob(f"data/{split}/{lab}/*.jpg")
        print(split, lab, len(fs))
        if len(fs) >= 8:
            tiles = []
            for f in random.sample(fs, 8):
                image = cv2.imread(f)
                if image is not None:
                    tiles.append(cv2.resize(image, (112, 112)))
            cv2.imwrite(f"check_{split}_{lab}.jpg", np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))