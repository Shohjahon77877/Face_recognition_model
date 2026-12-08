import sys, time, json, threading, collections, numpy as np, cv2, torch, torch.nn as nn
from torchvision import models
from common import detect_face, crop_face, to_tensor

url = sys.argv[1] if len(sys.argv) > 1 else "http://PHONE_IP:8080/video"
thr = json.load(open("threshold.json"))["threshold"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = models.mobilenet_v3_large(weights=None)
m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
m.load_state_dict(torch.load("liveness.pt", map_location=dev)); m.to(dev).eval()

class Latest:
    """Keeps only the newest phone frame so the video never lags behind."""
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url); self.frame = None
        threading.Thread(target=self.loop, daemon=True).start()
    def loop(self):
        while True:
            ok, f = self.cap.read()
            if ok: self.frame = f
            else: time.sleep(0.05)

src = Latest(url)
buf = collections.deque(maxlen=8)
face_since, shown, avg = None, None, None
WAIT, N_MIN = 1.0, 5
GREEN, RED, GREY = (0, 200, 0), (0, 0, 255), (220, 220, 220)
last, fps = time.time(), 0.0
cv2.namedWindow("Liveness", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Liveness", 640, 480)

while True:
    frame = src.frame
    if frame is None:
        frame = np.zeros((480, 640, 3), np.uint8); status = "CONNECTING"; box = None
    else:
        frame = frame.copy(); status = "NO FACE"
        box = detect_face(frame)
    if box is None:
        face_since, shown, avg = None, None, None; buf.clear()
    else:
        if face_since is None: face_since = time.time()
        with torch.no_grad():
            p = torch.softmax(m(to_tensor(crop_face(frame, box)).to(dev)), 1)[0, 1].item()
        buf.append(p); avg = sum(buf) / len(buf); status = "ANALYSING"
        if time.time() - face_since >= WAIT and len(buf) >= N_MIN:
            shown = "REAL" if avg >= thr else "FAKE"
        x, y, w, h = box
        c = GREEN if shown == "REAL" else RED if shown == "FAKE" else GREY
        cv2.rectangle(frame, (x, y), (x + w, y + h), c, 3)
    c = GREEN if shown == "REAL" else RED if shown == "FAKE" else GREY
    cv2.putText(frame, shown or status, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.0, c, 5)
    if avg is not None:
        cv2.putText(frame, f"p(real)={avg:.2f} thr={thr:.2f}", (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
    now = time.time(); fps = 0.9 * fps + 0.1 / max(now - last, 1e-3); last = now
    cv2.putText(frame, f"{fps:.0f} fps", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)
    cv2.imshow("Liveness", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break