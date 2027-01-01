import threading

import cv2
import numpy as np

from app.services.image_processing import ImageProcessingError

WORK_SIZE = 256

_model = None
_model_failed = False
_model_error = None
_model_lock = threading.Lock()

COLOR_NAMES = [
    ("red", 0), ("orange", 15), ("yellow", 30), ("green", 60),
    ("cyan", 90), ("blue", 115), ("purple", 140), ("pink", 165), ("red", 180),
]


def _load_model():
    global _model, _model_failed, _model_error
    if _model is not None or _model_failed:
        return _model
    with _model_lock:
        if _model is not None or _model_failed:
            return _model
        try:
            import paddleocr
            from paddlex import create_model

            _model = create_model(model_name="PP-ShiTuV2_rec", device="cpu")
        except Exception as e:
            print(f"[compare] WARNING: embedding model unavailable, lab matching runs on OpenCV only: {e!r}")
            _model_error = repr(e)
            _model_failed = True
    return _model


def start_preload() -> None:
    def run():
        if _load_model() is not None:
            print("[compare] embedding model ready: PP-ShiTuV2_rec")

    threading.Thread(target=run, name="compare-preload", daemon=True).start()


def model_status() -> dict:
    if _model is not None and not _model_failed:
        state = "ready"
    elif _model_failed:
        state = "unavailable"
    else:
        state = "loading"
    return {
        "name": "PP-ShiTuV2_rec",
        "state": state,
        "matching": "AI + OpenCV" if state == "ready" else "OpenCV only" if state == "unavailable" else "pending",
        "error": _model_error,
    }


def _find_vector(obj):
    if isinstance(obj, dict):
        for key in ("feature", "features", "embedding"):
            if key in obj:
                return obj[key]
        for value in obj.values():
            found = _find_vector(value)
            if found is not None:
                return found
    return None


def _embedding(img: np.ndarray):
    global _model_failed, _model_error
    model = _load_model()
    if model is None:
        return None
    try:
        with _model_lock:
            results = list(model.predict(input=np.ascontiguousarray(img), batch_size=1))
        if not results:
            return None
        res = results[0]
        data = getattr(res, "json", None)
        data = data.get("res", data) if isinstance(data, dict) else dict(res)
        vec = _find_vector(data)
        if vec is None:
            raise ValueError(f"no feature in result keys {list(data.keys()) if isinstance(data, dict) else type(data)}")
        vec = np.asarray(vec, dtype="float64").reshape(-1)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else None
    except Exception as e:
        print(f"[compare] WARNING: embedding failed, lab matching now runs on OpenCV only: {e!r}")
        _model_error = repr(e)
        _model_failed = True
        return None


def _cosine(a, b):
    if a is None or b is None:
        return None
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def _fit(img: np.ndarray, size: int = WORK_SIZE) -> np.ndarray:
    h, w = img.shape[:2]
    scale = size / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return img


def _color_hist(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 35), (180, 255, 255))
    if cv2.countNonZero(mask) < 0.1 * mask.size:
        mask = None
    hist = cv2.calcHist([hsv], [0, 1], mask, [18, 8], [0, 180, 0, 256])
    hist = cv2.GaussianBlur(hist, (3, 3), 0)
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def _color_similarity(a: np.ndarray, b: np.ndarray) -> float:
    d = cv2.compareHist(_color_hist(a), _color_hist(b), cv2.HISTCMP_BHATTACHARYYA)
    return float(np.clip(1.0 - d, 0.0, 1.0))


def _dominant_color(img: np.ndarray) -> str:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype("float32")
    s = hsv[:, 1]
    v = hsv[:, 2]
    mean_v = float(v.mean())
    colorful = hsv[(s > 60) & (v > 50)]
    if len(colorful) < 0.25 * len(hsv):
        if mean_v < 70:
            return "black"
        if mean_v > 190:
            return "white"
        return "grey"
    hue = float(np.median(colorful[:, 0]))
    name = min(COLOR_NAMES, key=lambda c: abs(c[1] - hue))[0]
    shade = "dark " if float(np.median(colorful[:, 2])) < 110 else ""
    return shade + name


def _edge_descriptor(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = np.mod(ang, 180.0)
    cells = []
    for gy_i in range(4):
        for gx_i in range(4):
            sl = (slice(gy_i * 32, (gy_i + 1) * 32), slice(gx_i * 32, (gx_i + 1) * 32))
            hist, _ = np.histogram(ang[sl], bins=9, range=(0, 180), weights=mag[sl])
            cells.append(hist)
    vec = np.concatenate(cells).astype("float64")
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def _shape_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(np.dot(_edge_descriptor(a), _edge_descriptor(b)), 0.0, 1.0))


def _keypoint_similarity(a: np.ndarray, b: np.ndarray):
    orb = cv2.ORB_create(nfeatures=800, fastThreshold=10, edgeThreshold=15)

    def scale_of(img):
        side = max(img.shape[:2])
        return 400 / side if side < 400 else 1.0

    def gray(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        f = scale_of(img)
        if f != 1.0:
            g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)

    ga = gray(a)
    gb = gray(b)
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    empty = {"a": [], "b": [], "fa": scale_of(a), "fb": scale_of(b)}
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0.0, 0, empty
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    pts = dict(empty)
    if len(good) >= 8:
        src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        inliers = int(mask.sum()) if mask is not None else 0
        if mask is not None:
            keep = [i for i, ok in enumerate(mask.ravel()) if ok]
            keep.sort(key=lambda i: good[i].distance)
            pts["a"] = [ka[good[i].queryIdx].pt for i in keep]
            pts["b"] = [kb[good[i].trainIdx].pt for i in keep]
    else:
        inliers = 0
    score = min(1.0, inliers / max(12.0, 0.08 * min(len(ka), len(kb))))
    return float(score), inliers, pts


LINE_COLORS = [(84, 157, 200), (248, 189, 56), (94, 197, 34), (230, 120, 200), (60, 200, 230)]


def _match_lines(a: np.ndarray, b: np.ndarray, pts: dict, limit: int = 40):
    height = 320
    gap = 16

    def place(img):
        f = height / img.shape[0]
        return cv2.resize(img, (max(1, round(img.shape[1] * f)), height), interpolation=cv2.INTER_AREA), f

    ia, sa = place(a)
    ib, sb = place(b)
    canvas = np.full((height, ia.shape[1] + gap + ib.shape[1], 3), (24, 20, 17), np.uint8)
    canvas[:, : ia.shape[1]] = ia
    canvas[:, ia.shape[1] + gap :] = ib
    off = ia.shape[1] + gap
    for i, (pa, pb) in enumerate(list(zip(pts["a"], pts["b"]))[:limit]):
        xa, ya = int(pa[0] / pts["fa"] * sa), int(pa[1] / pts["fa"] * sa)
        xb, yb = int(pb[0] / pts["fb"] * sb) + off, int(pb[1] / pts["fb"] * sb)
        color = LINE_COLORS[i % len(LINE_COLORS)]
        cv2.line(canvas, (xa, ya), (xb, yb), color, 1, cv2.LINE_AA)
        cv2.circle(canvas, (xa, ya), 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (xb, yb), 3, color, -1, cv2.LINE_AA)
    return canvas


def _brightness(img: np.ndarray) -> float:
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())


def _verdict(score: float) -> str:
    if score >= 0.75:
        return "Strong potential visual correspondence"
    if score >= 0.55:
        return "Possible visual correspondence"
    if score >= 0.4:
        return "Weak visual correspondence"
    return "No clear visual correspondence"


def compare_match(img_a: np.ndarray, img_b: np.ndarray) -> dict:
    if img_a is None or img_b is None or img_a.size == 0 or img_b.size == 0:
        raise ImageProcessingError("Both images are required")

    a = _fit(img_a)
    b = _fit(img_b)

    emb = _cosine(_embedding(a), _embedding(b))
    emb01 = None if emb is None else float(np.clip((emb - 0.3) / 0.65, 0.0, 1.0))
    color = _color_similarity(a, b)
    shape = _shape_similarity(a, b)
    keypoints, inliers, pts = _keypoint_similarity(a, b)

    parts = {"appearance": (emb01, 0.5), "color": (color, 0.2), "shape": (shape, 0.15), "details": (keypoints, 0.15)}
    used = {k: v for k, v in parts.items() if v[0] is not None}
    total = sum(w for _, w in used.values())
    score = sum(s * w for s, w in used.values()) / total

    ca, cb = _dominant_color(a), _dominant_color(b)
    ha, wa = img_a.shape[:2]
    hb, wb = img_b.shape[:2]
    ar_a, ar_b = wa / ha, wb / hb
    res_ratio = max(wa * ha, wb * hb) / max(1, min(wa * ha, wb * hb))
    bright_gap = abs(_brightness(a) - _brightness(b))

    similarities = []
    differences = []
    if emb01 is not None:
        (similarities if emb01 >= 0.6 else differences).append(
            "Overall appearance" if emb01 >= 0.6 else "Overall appearance is different"
        )
    if color >= 0.55:
        similarities.append(f"Color ({ca})" if ca == cb else "Color distribution")
    else:
        differences.append(f"Color: {ca} vs {cb}" if ca != cb else "Color tone")
    if shape >= 0.7:
        similarities.append("Shape and outline")
    elif shape < 0.5:
        differences.append("Shape and outline")
    if inliers >= 12:
        similarities.append(f"Matching local details ({inliers} points)")
    elif emb01 is not None and emb01 >= 0.6:
        differences.append("Viewing angle or distance")
    if abs(ar_a - ar_b) / max(ar_a, ar_b) > 0.35:
        differences.append("Proportions of the selected areas")
    if res_ratio > 3:
        differences.append("Image quality / resolution")
    if bright_gap > 45:
        differences.append("Lighting")

    return {
        "mode": "match",
        "similarity": round(float(score), 3),
        "verdict": _verdict(score),
        "scores": {
            "appearance": None if emb01 is None else round(emb01, 3),
            "color": round(color, 3),
            "shape": round(shape, 3),
            "details": round(keypoints, 3),
        },
        "embedding_model": "PP-ShiTuV2_rec" if emb is not None else None,
        "similarities": similarities,
        "differences": differences,
        "changes": [],
        "matched_points": inliers,
        "_overlay": _match_lines(a, b, pts) if pts["a"] else None,
    }


def _align(a_gray: np.ndarray, b_gray: np.ndarray):
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
        _, warp = cv2.findTransformECC(a_gray, b_gray, warp, cv2.MOTION_TRANSLATION, criteria, None, 5)
        h, w = a_gray.shape
        return cv2.warpAffine(b_gray, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP), warp
    except cv2.error:
        return b_gray, None


def _object_presence(img: np.ndarray, edges: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    H, W = img.shape[:2]
    pad = max(6, int(0.25 * max(w, h)))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype("float32")
    inside = lab[y:y + h, x:x + w].reshape(-1, 3)
    ring_mask = np.ones((y1 - y0, x1 - x0), bool)
    ring_mask[y - y0:y - y0 + h, x - x0:x - x0 + w] = False
    ring = lab[y0:y1, x0:x1][ring_mask]
    if len(inside) == 0 or len(ring) == 0:
        return 0.0
    contrast = float(np.linalg.norm(inside.mean(axis=0) - ring.mean(axis=0)))
    texture = float(edges[y:y + h, x:x + w].mean()) / 10.0
    return contrast + texture


def compare_change(img_a: np.ndarray, img_b: np.ndarray) -> dict:
    if img_a is None or img_b is None or img_a.size == 0 or img_b.size == 0:
        raise ImageProcessingError("Both images are required")

    a = _fit(img_a, 512)
    b = cv2.resize(img_b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gb, warp = _align(ga, gb)
    b_aligned = cv2.warpAffine(b, warp, (b.shape[1], b.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP) if warp is not None else b

    shift = float(np.median(ga.astype("float32") - gb.astype("float32")))
    gb_n = np.clip(gb.astype("float32") + shift, 0, 255).astype(np.uint8)
    diff = cv2.absdiff(ga, gb_n)
    a_blur = cv2.GaussianBlur(a, (5, 5), 0).astype("float32")
    b_blur = cv2.GaussianBlur(b_aligned, (5, 5), 0).astype("float32")
    tone = np.median((a_blur - b_blur).reshape(-1, 3), axis=0)
    b_blur = np.clip(b_blur + tone, 0, 255)
    color_diff = np.abs(a_blur - b_blur).max(axis=2).astype(np.uint8)
    diff = np.maximum(diff, (color_diff * 0.8).astype(np.uint8))
    _, mask = cv2.threshold(diff, 24, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    h, w = mask.shape
    min_area = 0.004 * h * w
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edges_a = cv2.Canny(ga, 60, 150)
    edges_b = cv2.Canny(gb, 60, 150)

    changes = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < min_area:
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        ca_ = _object_presence(a, edges_a, x, y, cw, ch)
        cb_ = _object_presence(b_aligned, edges_b, x, y, cw, ch)
        if cb_ > ca_ * 1.35 + 3:
            kind = "appeared"
        elif ca_ > cb_ * 1.35 + 3:
            kind = "disappeared"
        else:
            kind = "changed"
        changes.append({
            "x": round(x / w, 4), "y": round(y / h, 4), "w": round(cw / w, 4), "h": round(ch / h, 4),
            "kind": kind,
        })
        if len(changes) >= 6:
            break

    kept = np.zeros_like(mask)
    for ch_ in changes:
        x0, y0 = int(ch_["x"] * w), int(ch_["y"] * h)
        x1, y1 = int((ch_["x"] + ch_["w"]) * w), int((ch_["y"] + ch_["h"]) * h)
        kept[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    mask = kept
    changed_ratio = float((mask > 0).mean())
    similarity = float(np.clip(1.0 - changed_ratio, 0.0, 1.0))

    overlay = b_aligned.copy()
    tint = np.zeros_like(overlay)
    tint[mask > 0] = (40, 40, 230)
    overlay = cv2.addWeighted(overlay, 1.0, tint, 0.45, 0)
    for ch_ in changes:
        x0, y0 = int(ch_["x"] * w), int(ch_["y"] * h)
        x1, y1 = int((ch_["x"] + ch_["w"]) * w), int((ch_["y"] + ch_["h"]) * h)
        color = (60, 200, 60) if ch_["kind"] == "appeared" else (60, 60, 230) if ch_["kind"] == "disappeared" else (0, 200, 230)
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 2)

    words = {"appeared": "Something appears in B that is not in A",
             "disappeared": "Something that is in A is missing in B",
             "changed": "An area looks different between A and B"}
    differences = []
    for kind in ("disappeared", "appeared", "changed"):
        n = sum(1 for c in changes if c["kind"] == kind)
        if n:
            differences.append(words[kind] + (f" ({n} areas)" if n > 1 else ""))
    similarities = ["Same view (rest of the area unchanged)"] if changed_ratio < 0.25 else []

    return {
        "mode": "change",
        "similarity": round(similarity, 3),
        "verdict": "Changes detected between the two moments" if changes else "No clear change between the two moments",
        "scores": {"changed_area": round(changed_ratio, 3)},
        "aligned": warp is not None,
        "embedding_model": None,
        "similarities": similarities,
        "differences": differences,
        "changes": changes,
        "_overlay": overlay,
    }