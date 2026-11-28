
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.hybrid_inference import inspect_image, make_decision


# =====================================
# FASTAPI CONFIGURATION
# =====================================

app = FastAPI(
    title="IntelliInspect API",
    description="AI-powered Steel Surface Defect Inspection",
    version="1.0.0"
)


# =====================================
# HOME / HEALTH CHECK
# =====================================

@app.get("/")
def home():
    return {
        "message": "Welcome to IntelliInspect API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "IntelliInspect API"
    }


# =====================================
# IMAGE INSPECTION ENDPOINT
# =====================================

@app.post("/inspect")
async def inspect_steel_image(file: UploadFile = File(...)):

    allowed_extensions = {".jpg", ".jpeg", ".png"}

    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported."
        )

    temp_path = None

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        with NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temp_file:

            temp_file.write(image_bytes)
            temp_path = temp_file.name

        result = inspect_image(temp_path)

        decision = make_decision(
            result["yolo_detections"],
            result["anomaly_score"]
        )

        return {
            "filename": file.filename,
            "inspection_status": "Completed",
            "decision": decision,

            "yolo": {
                "detections": result["yolo_detections"],
                "total_detections": len(
                    result["yolo_detections"]
                )
            },

            "patchcore": {
                "anomaly_score": result["anomaly_score"],
                "anomaly_map": result["anomaly_map"].tolist(),
                "experimental": True
            }
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Inspection failed: {str(error)}"
        )

    finally:
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink()

        await file.close()


# =====================================
# RENDER SERVER CONFIGURATION
# =====================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000))
    )
