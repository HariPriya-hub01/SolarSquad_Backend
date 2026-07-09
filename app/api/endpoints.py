from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional
import datetime
import random
import time
import cv2
import numpy as np
from app.services.sms import send_critical_alert_sms

router = APIRouter()

# --- Pydantic Data Schemas ---

class AlertAcknowledgeRequest(BaseModel):
    status: str  # "Acknowledged" or "Resolved"
    resolved_by: Optional[str] = "EHS Manager"

class CreateAlertRequest(BaseModel):
    severity: str  # "Critical" | "Warning" | "Info"
    camera: str
    zone: str
    worker_id: str
    worker_name: str
    type: str
    details: str

class CameraConfigureRequest(BaseModel):
    name: str
    location: str
    resolution: str
    fps: int
    status: str

class ZoneConfigureRequest(BaseModel):
    required_ppe: List[str]
    risk_level: str
    supervisor: str
    ai_status: str

# --- Mock In-Memory Databases ---

mock_kpis = {
    "workers_on_floor": 142,
    "ppe_compliance_rate": 98.4,
    "active_alerts_count": 3,
    "high_risk_zones_count": 2,
    "predicted_violations": 5,
    "overall_safety_score": 94
}

mock_alerts = [
    {
        "id": "ALT-1049",
        "severity": "Critical",
        "timestamp": "16:24:02",
        "timeAgo": "10m ago",
        "camera": "CAM-02 (Welding West)",
        "zone": "Welding Area",
        "workerId": "WRK-084",
        "workerName": "Praveen",
        "duration": "4m 12s",
        "status": "Pending",
        "type": "Missing Leather Gloves",
        "details": "Worker entered the welding zone and initiated a weld arc without flame-resistant gloves."
    },
    {
        "id": "ALT-1048",
        "severity": "Warning",
        "timestamp": "16:18:15",
        "timeAgo": "16m ago",
        "camera": "CAM-03 (Paint Spray Booth)",
        "zone": "Paint Shop",
        "workerId": "WRK-112",
        "workerName": "Hari Priya",
        "duration": "12s",
        "status": "Acknowledged",
        "type": "Respirator Mask Not Sealed",
        "details": "Respirator mask loose or improperly secured in high-fume environment."
    },
    {
        "id": "ALT-1047",
        "severity": "Critical",
        "timestamp": "15:45:22",
        "timeAgo": "49m ago",
        "camera": "CAM-01 (Assembly East)",
        "zone": "Assembly Line",
        "workerId": "WRK-029",
        "workerName": "Joshua",
        "duration": "1m 30s",
        "status": "Resolved",
        "type": "Restricted Area Intrusion",
        "details": "Unauthorized entry into robotic cell during operation cycle."
    }
]

mock_cameras = [
    {"id": "CAM-01", "name": "CAM-01 (Assembly Main)", "location": "Assembly Line", "resolution": "1920x1080", "fps": 30, "status": "Active", "confidence": 98, "connectionStatus": "Excellent", "detectedCount": 2},
    {"id": "CAM-02", "name": "CAM-02 (Welding West)", "location": "Welding Area", "resolution": "1920x1080", "fps": 28, "status": "Active", "confidence": 94, "connectionStatus": "Good", "detectedCount": 10},
    {"id": "CAM-03", "name": "CAM-03 (Paint Spray Booth)", "location": "Paint Shop", "resolution": "1920x1080", "fps": 25, "status": "Active", "confidence": 97, "connectionStatus": "Excellent", "detectedCount": 3},
    {"id": "CAM-04", "name": "CAM-04 (Warehouse Dock B)", "location": "Warehouse", "resolution": "1280x720", "fps": 30, "status": "Active", "confidence": 99, "connectionStatus": "Excellent", "detectedCount": 16}
]

mock_zones = {
    "assembly": {"name": "Assembly Line", "required_ppe": ["Helmet", "Safety Vest", "Steel Toe Shoes", "Safety Glasses"], "risk_level": "Low", "supervisor": "Sarah Jenkins", "workers_count": 45, "ai_status": "Active"},
    "paint": {"name": "Paint Shop", "required_ppe": ["Helmet", "Respirator Mask", "Safety Vest", "Chemical Gloves"], "risk_level": "Medium", "supervisor": "Marcus Vance", "workers_count": 28, "ai_status": "Active"},
    "welding": {"name": "Welding Area", "required_ppe": ["Helmet", "Welding Shield", "Fire-Resistant Vest", "Leather Gloves"], "risk_level": "High", "supervisor": "David Kovalenko", "workers_count": 18, "ai_status": "Active"}
}

# --- Endpoints ---

@router.get("/kpis")
def get_kpis():
    """Retrieve safety compliance KPIs."""
    return mock_kpis

@router.get("/alerts")
def get_alerts(status: Optional[str] = None):
    """Retrieve recent safety alerts, optionally filtered by status."""
    if status:
        return [a for a in mock_alerts if a["status"].lower() == status.lower()]
    return mock_alerts

@router.put("/alerts/{alert_id}")
def update_alert_status(alert_id: str, payload: AlertAcknowledgeRequest):
    """Acknowledge or mark an alert as resolved."""
    for alert in mock_alerts:
        if alert["id"] == alert_id:
            alert["status"] = payload.status
            print(f"[ALERT API] Alert {alert_id} updated to: {payload.status}")
            return {"status": "success", "alert": alert}
    raise HTTPException(status_code=404, detail="Alert record not found")

@router.get("/cameras")
def get_cameras():
    """Retrieve camera statuses and telemetry statistics."""
    return mock_cameras

@router.post("/cameras/{camera_id}/reboot")
def reboot_camera_node(camera_id: str):
    """Trigger a hardware reboot signal for camera edge computer vision processors."""
    for cam in mock_cameras:
        if cam["id"] == camera_id:
            print(f"[EDGE SERVICE] Dispatching reboot signal to node: {camera_id}")
            return {"status": "success", "message": f"Reboot signal sent to camera node {camera_id}"}
    raise HTTPException(status_code=404, detail="Camera device not found")

@router.get("/zones")
def get_zones():
    """Retrieve production zone configurations and hazard risks."""
    return mock_zones

@router.put("/zones/{zone_id}")
def configure_zone_rules(zone_id: str, payload: ZoneConfigureRequest):
    """Modify safety guidelines and active PPE requirements for a zone."""
    if zone_id in mock_zones:
        mock_zones[zone_id]["required_ppe"] = payload.required_ppe
        mock_zones[zone_id]["risk_level"] = payload.risk_level
        mock_zones[zone_id]["supervisor"] = payload.supervisor
        mock_zones[zone_id]["ai_status"] = payload.ai_status
        return {"status": "success", "zone": mock_zones[zone_id]}
    raise HTTPException(status_code=404, detail="Zone ID not found")

@router.post("/alerts")
def create_new_alert(payload: CreateAlertRequest):
    """Log a new safety infraction and dispatch SMS notifications if Critical."""
    new_alert_id = f"ALT-{len(mock_alerts) + 1050}"
    alert_record = {
        "id": new_alert_id,
        "severity": payload.severity,
        "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
        "timeAgo": "Just now",
        "camera": payload.camera,
        "zone": payload.zone,
        "workerId": payload.worker_id,
        "workerName": payload.worker_name,
        "duration": "0s",
        "status": "Pending",
        "type": payload.type,
        "details": payload.details
    }
    mock_alerts.insert(0, alert_record)
    
    # Send SMS alert if severity is Critical
    if payload.severity.lower() == "critical":
        send_critical_alert_sms(
            worker_name=payload.worker_name,
            zone=payload.zone,
            violation=payload.type,
            severity=payload.severity,
            phone_number="+91 8825472995"
        )
        
    return {"status": "success", "alert": alert_record}

@router.post("/test-sms")
def send_test_sms():
    """Trigger a sample critical alert SMS for testing page reloads."""
    send_critical_alert_sms(
        worker_name="Praveen (Test Trigger)",
        zone="Welding Area (CAM-02)",
        violation="Initial Page Reload Heartbeat",
        severity="Critical",
        phone_number="+91 8825472995"
    )
    return {"status": "success", "message": "Test SMS dispatched."}

def generate_camera_stream(camera_id: str):
    """
    Looks for a video file (e.g. videos/CAM-01.mp4 or videos/camera1.mp4) in the videos directory.
    If present, decodes it frame-by-frame, runs real-time YOLO/simulated inference, overlays
    bounding boxes, and yields the stream. Otherwise, falls back to the graphics simulator.
    """
    import os
    from app.api.inference import detector

    videos_dir = "videos"
    video_path = None
    
    # Check possible video file names
    filenames = []
    if camera_id.upper() == "CAM-01":
        filenames.append("realtime_video.mp4")
    filenames.extend([
        f"{camera_id.upper()}.mp4",
        f"{camera_id.lower()}.mp4",
        f"camera{camera_id[-1]}.mp4",
        f"camera_0{camera_id[-1]}.mp4",
        f"Video{camera_id[-1]}.mp4",
        f"video{camera_id[-1]}.mp4"
    ])
    
    if os.path.exists(videos_dir):
        for fn in filenames:
            check_path = os.path.join(videos_dir, fn)
            if os.path.exists(check_path):
                video_path = check_path
                break

    cap = None
    if video_path:
        cap = cv2.VideoCapture(video_path)
        print(f"[CCTV ENGINE] Successfully opened video file stream: {video_path}")

    frame_count = 0
    while True:
        frame = None
        
        # Read from video file if available
        if cap is not None and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                # Video ended, loop back to the beginning
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
            if ret and frame is not None:
                # Resize frame to standard size for faster streaming/inference
                frame = cv2.resize(frame, (640, 480))

        # Fallback to high-fidelity factory floor graphics simulator if no video frame was read
        if frame is None:
            # Create base canvas (640x480)
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:] = [32, 17, 11]  # Dark navy background (#0B1120 BGR)
            
            # Draw soft background guide grids
            for i in range(0, 640, 80):
                cv2.line(frame, (i, 0), (i, 480), (45, 25, 18), 1)
            for j in range(0, 480, 80):
                cv2.line(frame, (0, j), (640, j), (45, 25, 18), 1)
                
            # Simulate box motion offset
            motion_offset = int(np.sin(frame_count * 0.1) * 8)
            
            # Load worker profiles
            if camera_id == "CAM-01":
                box = [180 + motion_offset, 120, 420 + motion_offset, 440]
                color = (120, 220, 80)
                verdict = "SAFE"
                details = ["HELMET: OK (99%)", "VEST: OK (98%)", "GLOVES: OK (96%)", "SHOES: OK (95%)"]
                worker_label = "Godwin (WRK-105) - Assembler"
            elif camera_id == "CAM-02":
                box = [200 + motion_offset, 100, 400 + motion_offset, 430]
                color = (80, 80, 240)
                verdict = "CRITICAL VIOLATION"
                details = ["HELMET: OK (98%)", "SHIELD: OK (99%)", "GLOVES: MISSING (12%)"]
                worker_label = "Praveen (WRK-084) - Welder"
                
                # Sparks animation
                spark_center = (300 + motion_offset, 250)
                for _ in range(5):
                    spark_x = spark_center[0] + random.randint(-40, 40)
                    spark_y = spark_center[1] + random.randint(-40, 40)
                    cv2.line(frame, spark_center, (spark_x, spark_y), (100, 220, 255), 1)
                    cv2.circle(frame, (spark_x, spark_y), 2, (150, 240, 255), -1)
            elif camera_id == "CAM-03":
                box = [170 + motion_offset, 110, 390 + motion_offset, 420]
                color = (80, 180, 240)
                verdict = "WARNING"
                details = ["HELMET: OK (97%)", "MASK: LOOSE (64%)", "GLOVES: OK (95%)"]
                worker_label = "Hari Priya (WRK-112) - Painter"
                
                # Mist animation
                cv2.circle(frame, (280 + motion_offset, 260), 50 + int(np.abs(motion_offset)*2), (180, 120, 80), -1)
                cv2.circle(frame, (280 + motion_offset, 260), 30 + int(np.abs(motion_offset)), (220, 160, 120), -1)
            elif camera_id == "CAM-04":
                box = [210 + motion_offset, 130, 430 + motion_offset, 450]
                color = (120, 220, 80)
                verdict = "SAFE"
                details = ["HELMET: OK (99%)", "VEST: OK (98%)", "SHOES: OK (99%)"]
                worker_label = "Harris (WRK-203) - Material Handler"
            else:
                box = [200 + motion_offset, 120, 420 + motion_offset, 440]
                color = (120, 220, 80)
                verdict = "SAFE"
                details = ["HELMET: OK (95%)"]
                worker_label = "Operator"

            # Draw worker bounding box
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
            cv2.rectangle(frame, (box[0], box[1] - 25), (box[2], box[1]), color, -1)
            cv2.putText(frame, f"{worker_label} | {verdict}", (box[0] + 8, box[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
            
            # Draw checklist overlays
            offset_y = box[1] + 25
            for detail in details:
                cv2.rectangle(frame, (box[0] + 10, offset_y - 12), (box[0] + 140, offset_y + 4), (10, 10, 10), -1)
                cv2.putText(frame, detail, (box[0] + 15, offset_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
                offset_y += 20
        else:
            # Video frame is loaded. Run real YOLO best.pt (or simulation) on the frame!
            # Convert OpenCV frame BGR to PIL image for detector if needed
            from PIL import Image
            pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            detections = detector.detect(pil_image, zone=camera_id.lower())
            
            # Draw AI detections on the frame
            for det in detections:
                box = det.get("box", [100, 100, 300, 300])
                label = det.get("label", "Worker")
                conf = det.get("confidence", 0.90)
                verdict = det.get("verdict", "Safe")
                reason = det.get("reason", "")
                
                # Determine classification colors
                if verdict == "Critical":
                    color = (80, 80, 240)  # Red BGR
                elif verdict == "Warning":
                    color = (80, 180, 240)  # Amber BGR
                else:
                    color = (120, 220, 80)  # Green BGR
                    
                # Bounding box
                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
                # Box tag
                cv2.rectangle(frame, (box[0], box[1] - 25), (box[2], box[1]), color, -1)
                cv2.putText(frame, f"{label} ({int(conf*100)}%) | {verdict}", (box[0] + 8, box[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
                
                # Short violation description if applicable
                if reason:
                    cv2.rectangle(frame, (box[0] + 10, box[1] + 15), (box[0] + 280, box[1] + 35), (10, 10, 10), -1)
                    cv2.putText(frame, reason[:35], (box[0] + 15, box[1] + 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)

        # Draw HUD overlays on top of either frame
        time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        cv2.rectangle(frame, (0, 0), (640, 95), (10, 10, 10), -1)
        cv2.putText(frame, f"SOLARSQUAD AI LIVE COMPLIANCE ENGINE - FEED: {camera_id.upper()}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 100), 1, cv2.LINE_AA)
        cv2.putText(frame, f"TIME: {time_str} | NODE: ONLINE", (15, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)
        
        mode_label = "MODE: AI INFERENCE ON (best.pt)" if not detector.is_mock_mode else "MODE: FACTORY SIMULATOR FALLBACK"
        cv2.putText(frame, mode_label, (15, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 220, 80) if not detector.is_mock_mode else (80, 180, 240), 1, cv2.LINE_AA)

        # Draw bottom status bar
        cv2.rectangle(frame, (0, 470), (640, 480), (20, 20, 20), -1)
        cv2.putText(frame, f"CAM NODE: ONLINE | FRAME: {frame_count} | FPS: 15.0", (15, 478),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1, cv2.LINE_AA)

        frame_count += 1
        
        # Encode frame as jpeg
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            break
            
        jpeg_bytes = jpeg.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg_bytes + b'\r\n')
        
        # Limit rate to ~15 FPS
        time.sleep(0.06)

@router.get("/cameras/{camera_id}/stream")
def stream_camera(camera_id: str):
    """Serve a high-fidelity live compliance monitoring video stream."""
    from fastapi.responses import StreamingResponse
    import time
    return StreamingResponse(
        generate_camera_stream(camera_id),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )



