from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.routes import crime_scene, image
from app.routes import lab as lab_routes
from app.routes import ocr as ocr_routes
from app.routes import video as video_routes
from app.services import compare
from app.services.ocr import start_preload

app = FastAPI(
    title="Qadiya AI Service",
    description="AI and Computer Vision services for Qadiya",
    version="1.0.0",
)

app.include_router(crime_scene.router)
app.include_router(image.router)
app.include_router(video_routes.router)
app.include_router(ocr_routes.router)
app.include_router(lab_routes.router)

start_preload()
compare.start_preload()


@app.get("/health")
def health():
    model = compare.model_status()
    degraded = model["state"] == "unavailable"
    body = {"status": "degraded" if degraded else "ok", "lab_model": model}
    return JSONResponse(body, status_code=200)