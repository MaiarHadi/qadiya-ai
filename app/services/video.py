import os
import tempfile

import cv2
import numpy as np


class VideoError(ValueError):
 pass

def _open(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise VideoError("Could not open the video")
    return cap


def _info(cap: cv2.VideoCapture):
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or count <= 0:
        raise VideoError("Could not read the video length")
    return fps, count


def extract_frame(data: bytes, time_sec: float):
    
   
    fd, path = tempfile.mkstemp(suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)

        cap = _open(path)
        try:
            fps, count = _info(cap)
            duration = count / fps
            if time_sec > duration + 1e-3:
                raise VideoError(f"Time is after the end of the video ({duration:.2f}s)")

            index = min(int(round(time_sec * fps)), count - 1)

            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()

           
            if not ok or frame is None:
                cap.release()
                cap = _open(path)
                frame = None
                for _ in range(index + 1):
                    ok, frame = cap.read()
                    if not ok:
                        break
                if frame is None:
                    raise VideoError("Could not read this frame")

            return frame, index, index / fps, fps, count
        finally:
            cap.release()
    finally:
        os.remove(path)


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise VideoError("Could not encode the frame")
    return buf.tobytes()
