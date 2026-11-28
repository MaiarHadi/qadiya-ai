from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile

from app.services import video

router = APIRouter(prefix="/api/video", tags=["CCTV"])

MAX_VIDEO_SIZE = 200 * 1024 * 1024


@router.post("/frame")
def get_frame(
    video_file: UploadFile = File(..., alias="video"),
    time: float = Form(..., ge=0),
):
    data = video_file.file.read()
    if len(data) > MAX_VIDEO_SIZE:
        raise HTTPException(status_code=413, detail="Video is larger than 200 MB")

    try:
        frame, index, actual, fps, count = video.extract_frame(data, time)
        png = video.encode_png(frame)
    except video.VideoError as e:
        raise HTTPException(status_code=400, detail=str(e))

    h, w = frame.shape[:2]
    return Response(
        content=png,
        media_type="image/png",
        headers={
            "X-Frame-Width": str(w),
            "X-Frame-Height": str(h),
            "X-Frame-Index": str(index),
            "X-Frame-Time": f"{actual:.3f}",
            "X-Video-Fps": f"{fps:.3f}",
            "X-Video-Frames": str(count),
        },
    )