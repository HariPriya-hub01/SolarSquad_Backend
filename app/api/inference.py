import io
from fastapi import APIRouter, File, UploadFile, Query, HTTPException
from PIL import Image
from app.ml.detector import SafetyDetector
from app.services.sms import send_critical_alert_sms

router = APIRouter()

# Instantiate the ML model wrapper
detector = SafetyDetector(model_path="app/ml/model.onnx")

@router.post("/inference")
async def run_frame_inference(
    zone: str = Query("assembly", description="The factory zone code (e.g. welding, paint, assembly)"),
    file: UploadFile = File(..., description="The camera JPEG/PNG frame payload to process")
):
    """
    Accepts raw camera frame image uploads, runs object detection inference (ONNX model or simulation),
    and returns detected workers, bounding boxes, and safety equipment classifications.
    """
    # Verify image contents
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file payload must be a valid image format.")
        
    try:
        # Read raw file bytes into PIL Image
        img_bytes = await file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        
        # Run detection pipeline
        detections = detector.detect(image, zone=zone)
        
        # Dispatch SMS for any critical infractions identified
        for det in detections:
            if det.get("verdict") == "Critical":
                send_critical_alert_sms(
                    worker_name=det.get("label", "Unknown Worker"),
                    zone=zone.upper(),
                    violation=det.get("reason", "Critical safety infraction identified"),
                    severity="Critical",
                    phone_number="+91 8825472995"
                )
        
        return {
            "status": "success",
            "zone": zone,
            "detections": detections,
            "inference_mode": "ONNX Model" if not detector.is_mock_mode else "Safety Simulator"
        }
    except Exception as e:
        print(f"[INFERENCE API] Exception running frame parse: {e}")
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {str(e)}")

