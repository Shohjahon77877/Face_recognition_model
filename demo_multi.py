import sys, time, json, threading, collections, numpy as np, cv2, torch, torch.nn as nn
from torchvision import models
from common import detect_faces, crop_face, to_tensor

torch.set_num_threads(4)
url = sys.argv[1] if len(sys.argv) > 1 else "http://PHONE_IP:8080/video"
thr = json.load(open("threshold.json"))["threshold"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = models.mobilenet_v3_large(weights=None)
m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
m.load_state_dict(torch.load("liveness.pt", map_location=dev)); m.to(dev).eval()

class Latest:
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        threading.Thread(target=self.loop, daemon=True).start()
    def loop(self):
        while True:
            ok, f = self.cap.read()
            if ok: self.frame = f
            else: time.sleep(0.05)

src = Latest(url)
tracks, next_id = {}, 0
WAIT, N_MIN, EVERY = 1.0, 5, 2
GREEN, RED, GREY = (0, 200, 0), (0, 0, 255), (220, 220, 220)
n = 0

def center(b): return b[0] + b[2] / 2, b[1] + b[3] / 2
def match(box, used):
    cx, cy = center(box); best, bd = None, 1e9
    for i, t in tracks.items():
        if i in used: continue
        tx, ty = center(t["box"]); d = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
        if d < bd and d < max(box[2], box[3]): best, bd = i, d
    return best

cv2.namedWindow("Liveness", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Liveness", 800, 600)
while True:
    frame = src.frame
    if frame is None:
        frame = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(frame, "CONNECTING", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.0, GREY, 5)
    else:
        frame = frame.copy(); n += 1; now = time.time()
        if n % EVERY == 0:
            used = set()
            for box in detect_faces(frame):
                i = match(box, used)
                if i is None:
                    i = next_id; next_id += 1
                    tracks[i] = {"buf": collections.deque(maxlen=8), "since": now, "shown": None, "avg": None}
                used.add(i); t = tracks[i]; t["box"] = box; t["seen"] = now
                with torch.no_grad():
                    p = torch.softmax(m(to_tensor(crop_face(frame, box)).to(dev)), 1)[0, 1].item()
                t["buf"].append(p); t["avg"] = sum(t["buf"]) / len(t["buf"])
                if now - t["since"] >= WAIT and len(t["buf"]) >= N_MIN:
                    t["shown"] = "REAL" if t["avg"] >= thr else "FAKE"
            for i in [i for i, t in tracks.items() if now - t["seen"] > 1.0]:
                del tracks[i]
        visible = [t for t in tracks.values() if now - t["seen"] < 0.5]
        if not visible:
            cv2.putText(frame, "NO FACE", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.0, GREY, 5)
        for t in visible:
            x, y, w, h = t["box"]; x, y = max(x, 0), max(y, 0)
            c = GREEN if t["shown"] == "REAL" else RED if t["shown"] == "FAKE" else GREY
            cv2.rectangle(frame, (x, y), (x + w, y + h), c, 3)
            cv2.putText(frame, t["shown"] or "...", (x, max(y - 12, 40)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, c, 4)
            if t["avg"] is not None:
                cv2.putText(frame, f"{t['avg']:.2f}", (x, y + h + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        if frame.shape[1] > 960:
            frame = cv2.resize(frame, (960, int(frame.shape[0] * 960 / frame.shape[1])))
    cv2.imshow("Liveness", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break