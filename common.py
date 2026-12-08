import os, urllib.request, cv2, numpy as np

MODEL = "yunet.onnx"
URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
if not os.path.exists(MODEL):
    print("Downloading face detector...")
    urllib.request.urlretrieve(URL, MODEL)
_yn = cv2.FaceDetectorYN.create(MODEL, "", (320, 320), 0.6, 0.3, 5000)

MARGIN = 1.4   # keep border around the face (paper edge / screen bezel are clues)
SIZE = 224

def detect_face(bgr):
    """Return (x, y, w, h) of the biggest face or None. Only used to find/crop the face."""
    h, w = bgr.shape[:2]
    s = 640 / w if w > 640 else 1.0
    small = cv2.resize(bgr, (int(w * s), int(h * s))) if s < 1 else bgr
    _yn.setInputSize((small.shape[1], small.shape[0]))
    _, faces = _yn.detect(small)
    if faces is None:
        return None
    f = max(faces, key=lambda r: r[2] * r[3])
    return tuple(int(v / s) for v in f[:4])

def detect_faces(bgr, max_faces=4):
    """Return a list of (x, y, w, h), biggest faces first."""
    h, w = bgr.shape[:2]
    s = 640 / w if w > 640 else 1.0
    small = cv2.resize(bgr, (int(w * s), int(h * s))) if s < 1 else bgr
    _yn.setInputSize((small.shape[1], small.shape[0]))
    _, faces = _yn.detect(small)
    if faces is None:
        return []
    faces = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)[:max_faces]
    return [tuple(int(v / s) for v in f[:4]) for f in faces]

def crop_face(bgr, box):
    x, y, bw, bh = box
    cx, cy = x + bw / 2, y + bh / 2
    s = max(bw, bh) * MARGIN
    x0, y0 = int(cx - s / 2), int(cy - s / 2)
    x1, y1 = int(cx + s / 2), int(cy + s / 2)
    h, w = bgr.shape[:2]
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0 += pad; x1 += pad; y0 += pad; y1 += pad
    return cv2.resize(bgr[y0:y1, x0:x1], (SIZE, SIZE))

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def to_tensor(crop_bgr):
    import torch
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)