import base64
import traceback

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.services import compare
from app.services import image_processing as ip

router = APIRouter(prefix="/api/lab", tags=["Forensic Lab"])

MAX_FILE_SIZE = 10 * 1024 * 1024


async def _read(upload: UploadFile):
    data = await upload.read()
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB")
    return ip.decode_image(data)


@router.post("/compare")
async def compare_images(
    image_a: UploadFile = File(...),
    image_b: UploadFile = File(...),
    mode: str = Form("match", pattern="^(match|change)$"),
):
    try:
        a = await _read(image_a)
        b = await _read(image_b)
        result = compare.compare_change(a, b) if mode == "change" else compare.compare_match(a, b)
    except ip.ImageProcessingError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Comparison failed: {e!r}")

    overlay = result.pop("_overlay", None)
    result["overlay_png"] = base64.b64encode(ip.encode_png(overlay)).decode() if overlay is not None else None
    return result
