"""
Transfer learning: ImageNet MobileNetV3-Large, new 2-class head.
Frozen: all of `features` except the last 3 blocks. Trained: last 3 blocks + new final layer.
Run: python train.py
"""
import os, json, glob, random, cv2, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.metrics import confusion_matrix
from common import to_tensor

torch.manual_seed(0); random.seed(0); np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = {"fake": 0, "real": 1}   # index 1 = REAL
EPOCHS, BS, LR_HEAD, LR_BODY = 12, 32, 1e-3, 1e-4

def files(split):
    out = []
    for lab, idx in LABELS.items():
        pattern = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", split, lab, "*.jpg")
        for f in glob.glob(pattern): out.append((f, idx))
    return out

def augment(img):
    if random.random() < 0.5: img = cv2.flip(img, 1)
    a, b = random.uniform(0.7, 1.3), random.uniform(-30, 30)       # contrast / brightness
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if random.random() < 0.3: img = cv2.GaussianBlur(img, (5, 5), 0)
    M = cv2.getRotationMatrix2D((112, 112), random.uniform(-10, 10), 1.0)
    return cv2.warpAffine(img, M, (224, 224), borderMode=cv2.BORDER_REPLICATE)

class DS(Dataset):
    def __init__(self, items, aug): self.items, self.aug = items, aug
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        f, y = self.items[i]; img = cv2.imread(f)
        if self.aug: img = augment(img)
        return to_tensor(img)[0], y

tr, va, te = files("train"), files("val"), files("test")
print(f"train {len(tr)}  val {len(va)}  test {len(te)}")
if not tr or not va:
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    missing = [split for split, items in (("train", tr), ("val", va)) if not items]
    raise RuntimeError(
        f"No crops found for {', '.join(missing)} under {data_dir}. "
        "Expected JPGs in data/<split>/fake/ and data/<split>/real/. "
        "Run prepare_data.py to create the train and validation splits before training."
    )

m = models.mobilenet_v3_large(weights="IMAGENET1K_V2")        # pretrained on ImageNet
for p in m.features.parameters(): p.requires_grad = False     # freeze backbone
for p in m.features[-3:].parameters(): p.requires_grad = True # unfreeze last 3 blocks
last_classifier = m.classifier[-1]
if not isinstance(last_classifier, nn.Linear):
    raise TypeError("MobileNetV3 classifier's final layer must be nn.Linear")
m.classifier[-1] = nn.Linear(last_classifier.in_features, 2) # new REAL/FAKE layer
m.to(dev)

n_fake = sum(1 for _, y in tr if y == 0); n_real = len(tr) - n_fake
w = torch.tensor([len(tr) / (2 * max(n_fake, 1)), len(tr) / (2 * max(n_real, 1))], dtype=torch.float32).to(dev)
crit = nn.CrossEntropyLoss(weight=w)
opt = torch.optim.Adam([
    {"params": m.features[-3:].parameters(), "lr": LR_BODY},
    {"params": m.classifier.parameters(), "lr": LR_HEAD}])

def probs(items):
    m.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in DataLoader(DS(items, False), batch_size=64):
            P += torch.softmax(m(x.to(dev)), 1)[:, 1].cpu().tolist(); Y += y.tolist()
    return np.array(P), np.array(Y)

best = 1e9
for ep in range(EPOCHS):
    m.train()
    # keep frozen BatchNorm layers in eval mode
    for mod in m.features[:-3].modules(): mod.eval()
    tot = 0
    for x, y in DataLoader(DS(tr, True), batch_size=BS, shuffle=True):
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(); loss = crit(m(x), y); loss.backward(); opt.step(); tot += loss.item() * len(y)
    P, Y = probs(va)
    vloss = float(-np.mean(np.where(Y == 1, np.log(P + 1e-7), np.log(1 - P + 1e-7))))
    acc = ((P > 0.5) == Y).mean()
    print(f"epoch {ep+1:2d} train_loss {tot/len(tr):.3f} val_loss {vloss:.3f} val_acc {acc:.3f}")
    if vloss < best:
        best = vloss; torch.save(m.state_dict(), "liveness.pt")

m.load_state_dict(torch.load("liveness.pt", map_location=dev))

# Threshold from VALIDATION people: smallest threshold with fakes-accepted <= 5%
P, Y = probs(va)
thr = 0.5
for t in np.linspace(0.05, 0.99, 95):
    fa = ((P[Y == 0] >= t).mean()) if (Y == 0).any() else 0
    if fa <= 0.05: thr = float(t); break
print(f"\nChosen threshold (REAL if p(real) >= thr): {thr:.2f}")
json.dump({"threshold": thr}, open("threshold.json", "w"))

if te:
    P, Y = probs(te); pred = (P >= thr).astype(int)
    cm = confusion_matrix(Y, pred, labels=[0, 1])
    print("\nTEST (held-out people)  rows=true [fake, real], cols=pred [fake, real]\n", cm)
    print(f"Fakes accepted as real : {cm[0,1]}/{cm[0].sum()} = {cm[0,1]/max(cm[0].sum(),1):.1%}")
    print(f"Real rejected as fake  : {cm[1,0]}/{cm[1].sum()} = {cm[1,0]/max(cm[1].sum(),1):.1%}")
    print("\nPer fake type (fakes accepted as real):")
    for t in ("print", "screen", "replay"):
        idx = [i for i, (f, y) in enumerate(te) if y == 0 and f"__{t}__" in f]
        if idx: print(f"  {t:7s}: {(P[idx] >= thr).mean():.1%} of {len(idx)}")
else:
    print("No test crops found - add --test people in prepare_data.py")
