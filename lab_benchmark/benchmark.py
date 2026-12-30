import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from app.services import compare

IMAGES = ROOT / "images"
RESULTS = ROOT / "results"


def load(name):
    img = cv2.imread(str(IMAGES / name))
    if img is None:
        raise SystemExit(f"Missing image: {IMAGES / name}")
    return img


def frame_at(video, sec):
    cap = cv2.VideoCapture(str(IMAGES / video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read {video} at {sec}s")
    return img


def object_box(img, hue, area=None, pad=0.06):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = area or (0, 0, w, h)
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    if hue == "red":
        mask = cv2.inRange(hsv, (0, 120, 60), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 60), (180, 255, 255))
    else:
        mask = cv2.inRange(hsv, (95, 120, 60), (130, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise SystemExit("Could not find the object to crop")
    bx, by, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
    p = int(pad * max(bw, bh))
    return max(0, x0 + bx - p), max(0, y0 + by - p), min(w, x0 + bx + bw + p), min(h, y0 + by + bh + p)


def crop(img, box):
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1].copy()


def scaled(img, f):
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


def rotated(img, deg):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def lit(img, delta):
    return np.clip(img.astype("int16") + delta, 0, 255).astype(np.uint8)


def blurred(img):
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def shifted(img, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def other_red_bag(like):
    h, w = like.shape[:2]
    img = np.full((h, w, 3), (128, 132, 136), np.uint8)
    cv2.rectangle(img, (int(w * 0.18), int(h * 0.35)), (int(w * 0.82), int(h * 0.92)), (40, 40, 190), -1)
    cv2.line(img, (int(w * 0.3), int(h * 0.35)), (int(w * 0.42), int(h * 0.1)), (30, 30, 150), max(2, w // 40))
    cv2.line(img, (int(w * 0.7), int(h * 0.35)), (int(w * 0.58), int(h * 0.1)), (30, 30, 150), max(2, w // 40))
    cv2.rectangle(img, (int(w * 0.18), int(h * 0.55)), (int(w * 0.82), int(h * 0.6)), (25, 25, 120), -1)
    return img


def bag_in_frame(frame):
    h, w = frame.shape[:2]
    return crop(frame, object_box(frame, "red", (int(w * 0.6), int(h * 0.6), w, h), pad=0.2))


def match_tests(e03, e04, post, frame11):
    bag = crop(e03, object_box(e03, "red"))
    blue = crop(e04, object_box(e04, "blue"))
    post_bag = crop(post, object_box(post, "red"))
    cam_bag = bag_in_frame(frame11)
    return [
        ("M1", "Same bag, same photo", bag, bag.copy(), "high"),
        ("M2", "Same bag, zoomed out (50%)", bag, scaled(bag, 0.5), "match"),
        ("M3", "Same bag, zoomed in (150%)", bag, scaled(bag, 1.5), "match"),
        ("M4", "Same bag, rotated 10 degrees", bag, rotated(bag, 10), "match"),
        ("M5", "Same bag, darker lighting", bag, lit(bag, -50), "match"),
        ("M6", "Same bag, brighter lighting", bag, lit(bag, 50), "match"),
        ("M7", "Same bag, blurry / low quality", bag, blurred(bag), "match"),
        ("M8", "Evidence photo vs social media photo (E-03 vs POST-01)", bag, post_bag, "match"),
        ("M9", "Evidence photo vs CCTV frame (E-03 vs E-02 @ 11s)", bag, cam_bag, "match"),
        ("M10", "Different bag, same red color", bag, other_red_bag(bag), "no_match"),
        ("M11", "Different bag, different color (E-03 vs E-04)", bag, blue, "no_match"),
        ("M12", "Bag vs empty background area", bag, crop(e03, (0, int(e03.shape[0] * 0.55), int(e03.shape[1] * 0.25), e03.shape[0])), "no_match"),
    ]


def change_tests(f5, f11, f12):
    return [
        ("C1", "Bag placed between 5s and 11s (E-02)", f5, f11, "appeared"),
        ("C2", "Bag removed (11s then 5s, reversed)", f11, f5, "disappeared"),
        ("C3", "Same moment, lighting changed only", f11, lit(f11, 35), "no_object"),
        ("C4", "Same moment, small camera shake (4 px)", f11, shifted(f11, 4, 3), "no_object"),
        ("C5", "Nothing happens (11s vs 11.8s)", f11, f12, "no_object"),
    ]


def judge_match(expect, score):
    if expect == "high":
        return score >= 0.75
    if expect == "match":
        return score >= 0.5
    return score < 0.5


def judge_change(expect, kinds, changed):
    if expect == "no_object":
        return "appeared" not in kinds and "disappeared" not in kinds and changed < 0.05
    return expect in kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-model", action="store_true", help="Run with OpenCV only")
    args = ap.parse_args()
    if args.no_model:
        compare._model_failed = True

    e03, e04, post = load("e03.jpg"), load("e04.jpg"), load("post01.jpg")
    f5, f11, f12 = frame_at("e02.mp4", 5), frame_at("e02.mp4", 11), frame_at("e02.mp4", 11.8)

    RESULTS.mkdir(exist_ok=True)
    crops = RESULTS / "crops"
    crops.mkdir(exist_ok=True)
    rows = []

    for tid, name, a, b, expect in match_tests(e03, e04, post, f11):
        cv2.imwrite(str(crops / f"{tid}_a.png"), a)
        cv2.imwrite(str(crops / f"{tid}_b.png"), b)
        t = time.perf_counter()
        r = compare.compare_match(a, b)
        ms = (time.perf_counter() - t) * 1000
        r.pop("_overlay", None)
        s = r["scores"]
        rows.append({
            "id": tid, "mode": "match", "test": name, "expected": expect,
            "score": r["similarity"], "verdict": r["verdict"],
            "appearance": s.get("appearance"), "color": s["color"], "shape": s["shape"], "details": s["details"],
            "points": r.get("matched_points"), "changes": "", "model": r.get("embedding_model") or "OpenCV only",
            "ms": round(ms), "pass": judge_match(expect, r["similarity"]),
        })
        print(f"{tid:4} {r['similarity']:.2f}  {'PASS' if rows[-1]['pass'] else 'FAIL'}  {name}")

    for tid, name, a, b, expect in change_tests(f5, f11, f12):
        t = time.perf_counter()
        r = compare.compare_change(a, b)
        ms = (time.perf_counter() - t) * 1000
        overlay = r.pop("_overlay", None)
        if overlay is not None:
            cv2.imwrite(str(crops / f"{tid}_overlay.png"), overlay)
        kinds = [c["kind"] for c in r["changes"]]
        rows.append({
            "id": tid, "mode": "change", "test": name, "expected": expect,
            "score": r["scores"]["changed_area"], "verdict": r["verdict"],
            "appearance": None, "color": None, "shape": None, "details": None,
            "points": None, "changes": ", ".join(kinds) or "none", "model": "OpenCV (ECC + diff)",
            "ms": round(ms), "pass": judge_change(expect, kinds, r["scores"]["changed_area"]),
        })
        print(f"{tid:4} {r['scores']['changed_area']:.3f} changed  {'PASS' if rows[-1]['pass'] else 'FAIL'}  {name}  [{', '.join(kinds) or 'none'}]")

    with open(RESULTS / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    pct = lambda v: "—" if v is None else f"{round(v * 100)}%"
    passed = sum(r["pass"] for r in rows)
    model = next((r["model"] for r in rows if r["mode"] == "match"), "")
    lines = [
        "# QADIYA Forensic Lab — accuracy tests",
        "",
        f"Run: {datetime.now():%Y-%m-%d %H:%M} · Python {platform.python_version()} · OpenCV {cv2.__version__} · Embedding: {model}",
        "",
        f"**Result: {passed} / {len(rows)} tests passed.**",
        "",
        "Pass rule (match): same object must score ≥ 50% (identical ≥ 75%); a different object must score < 50%.",
        "Pass rule (before/after): the expected kind of change must be found; lighting, camera shake or no event must not be reported as an object appearing or disappearing, and must change less than 5% of the image.",
        "",
        "## Object matching",
        "",
        "| # | Test | Expected | Score | Look | Color | Shape | Details | Points | Result |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["mode"] != "match":
            continue
        lines.append(
            f"| {r['id']} | {r['test']} | {r['expected'].replace('_', ' ')} | **{pct(r['score'])}** | {pct(r['appearance'])} | "
            f"{pct(r['color'])} | {pct(r['shape'])} | {pct(r['details'])} | {r['points']} | {'✅ pass' if r['pass'] else '❌ fail'} |"
        )
    lines += [
        "",
        "## Before / after (change detection)",
        "",
        "| # | Test | Expected | Changed area | Changes found | Result |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["mode"] != "change":
            continue
        lines.append(
            f"| {r['id']} | {r['test']} | {r['expected'].replace('_', ' ')} | {r['score'] * 100:.1f}% | {r['changes']} | {'✅ pass' if r['pass'] else '❌ fail'} |"
        )
    avg = lambda mode: round(sum(r["ms"] for r in rows if r["mode"] == mode) / max(1, sum(r["mode"] == mode for r in rows)))
    lines += ["", f"Average time per comparison: match {avg('match')} ms, before/after {avg('change')} ms.", ""]
    (RESULTS / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (RESULTS / "env.json").write_text(json.dumps({"python": platform.python_version(), "opencv": cv2.__version__, "embedding": model}, indent=2))
    print(f"\n{passed}/{len(rows)} passed. Report: {RESULTS / 'report.md'}")


if __name__ == "__main__":
    main()
