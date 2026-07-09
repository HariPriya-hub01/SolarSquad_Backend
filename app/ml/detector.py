import os
import random
import numpy as np
from PIL import Image

class SafetyDetector:
    def __init__(self, model_path: str = "model.onnx"):
        self.model_path = model_path
        self.is_mock_mode = True
        self.session = None
        self.model = None
        self.classes = ["Helmet", "Safety Vest", "Gloves", "Steel Toe Shoes", "Face Shield"]

        # Check for PyTorch YOLO model weights (.pt format) first
        pt_model_path = "../Model/best.pt"
        if not os.path.exists(pt_model_path):
            pt_model_path = "Model/best.pt"
            
        if os.path.exists(pt_model_path):
            try:
                from ultralytics import YOLO
                self.model = YOLO(pt_model_path)
                self.is_mock_mode = False
                print(f"[AI CORE] PyTorch YOLO model loaded successfully from: {pt_model_path}")
            except Exception as e:
                print(f"[AI CORE] Failed to load PyTorch YOLO model: {e}. Checking for ONNX model...")

        # If PyTorch model is not found/loaded, fallback to ONNX model checking
        if self.is_mock_mode:
            if os.path.exists(model_path):
                try:
                    import onnxruntime as ort
                    self.session = ort.InferenceSession(model_path)
                    self.is_mock_mode = False
                    print(f"[AI CORE] Trained ONNX model loaded successfully from: {model_path}")
                except Exception as e:
                    print(f"[AI CORE] Failed to initialize ONNX model: {e}. Running in simulation.")
            else:
                print(f"[AI CORE] No model weights (best.pt or model.onnx) found. Running in simulation mode.")

    def preprocess(self, image: Image.Image):
        """
        Preprocesses the input image frame to match model input tensors (only needed for ONNX).
        """
        if self.is_mock_mode:
            return None

        # Resize image to model dimensions
        img_resized = image.resize((640, 640))
        img_array = np.array(img_resized).astype(np.float32) / 255.0
        
        # Transpose from (H, W, C) to (C, H, W) and add Batch dimension (1, C, H, W)
        img_array = np.transpose(img_array, (2, 0, 1))
        img_tensor = np.expand_dims(img_array, axis=0)
        return img_tensor

    def detect(self, image: Image.Image, zone: str = "assembly"):
        """
        Runs object detection inference on the frame image.
        Returns:
            list of dicts containing:
                - box: list of float coordinates [x_min, y_min, x_max, y_max]
                - label: str class name
                - confidence: float confidence score (0.0 to 1.0)
                - verdict: str ("Safe" | "Warning" | "Critical")
                - reason: str explanation
        """
        # Run PyTorch YOLO model if loaded
        if not self.is_mock_mode and self.model:
            try:
                results = self.model(image)
                detections = []
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        coords = box.xyxy[0].tolist()
                        conf = float(box.conf[0])
                        class_id = int(box.cls[0])
                        label = self.model.names[class_id]
                        
                        label_lower = label.lower()
                        verdict = "Safe"
                        reason = f"PPE {label} compliance verified."
                        
                        # Identify safety violations
                        if "no" in label_lower or "missing" in label_lower or "unshielded" in label_lower or "violation" in label_lower:
                            verdict = "Critical" if any(h in label_lower for h in ["helmet", "vest", "shield"]) else "Warning"
                            reason = f"Missing safety equipment: {label.replace('no-', '').replace('no ', '')}."
                            
                        detections.append({
                            "box": [int(c) for c in coords],
                            "label": label,
                            "confidence": round(conf, 2),
                            "verdict": verdict,
                            "reason": reason
                        })
                return detections
            except Exception as e:
                print(f"[AI CORE] PyTorch YOLO inference failed: {e}. Falling back to simulation.")

        # Run ONNX model if loaded
        if not self.is_mock_mode and self.session:
            try:
                input_tensor = self.preprocess(image)
                input_name = self.session.get_inputs()[0].name
                outputs = self.session.run(None, {input_name: input_tensor})
                return self.postprocess(outputs)
            except Exception as e:
                print(f"[AI CORE] ONNX Inference run exception: {e}. Falling back to simulation.")

        return self.simulate_detections(zone)

    def postprocess(self, outputs):
        """
        Decodes the raw model output tensors into bounding boxes and scores.
        Customize this according to your specific YOLO/PyTorch output layers.
        """
        # Place your custom parser here. Returning empty list as dummy.
        detections = []
        return detections

    def simulate_detections(self, zone: str):
        """
        High-fidelity safety simulations returning dynamic telemetry based on factory zone rules.
        """
        detections = []
        
        if zone == "welding":
            # Praveen (WRK-084) is welding without gloves
            detections = [
                {
                    "box": [120, 100, 350, 520],
                    "label": "Praveen (Welder)",
                    "confidence": 0.98,
                    "items": {
                        "Helmet": True,
                        "Face Shield": True,
                        "Safety Vest": True,
                        "Gloves": False # Critical Omission
                    },
                    "verdict": "Critical",
                    "reason": "Operator initiating welding arc without flame-resistant leather gloves."
                }
            ]
        elif zone == "paint":
            # Hari Priya (WRK-112) has a loose respirator mask
            detections = [
                {
                    "box": [210, 130, 420, 490],
                    "label": "Hari Priya (Painter)",
                    "confidence": 0.96,
                    "items": {
                        "Helmet": True,
                        "Respirator Mask": "Loose", # Warning Omission
                        "Gloves": True
                    },
                    "verdict": "Warning",
                    "reason": "Vapor protection respirator harness loose on left strap clasp."
                }
            ]
        elif zone == "assembly":
            # Godwin (WRK-105) is fully compliant
            detections = [
                {
                    "box": [250, 110, 410, 500],
                    "label": "Godwin (Assembler)",
                    "confidence": 0.99,
                    "items": {
                        "Helmet": True,
                        "Safety Vest": True,
                        "Steel Toe Shoes": True,
                        "Safety Glasses": True
                    },
                    "verdict": "Safe",
                    "reason": "100% EHS PPE compliance verified."
                }
            ]
        else:
            # Generic compliant worker
            detections = [
                {
                    "box": [180, 120, 320, 450],
                    "label": "Worker",
                    "confidence": 0.95,
                    "items": {
                        "Helmet": True,
                        "Safety Vest": True,
                        "Steel Toe Shoes": True
                    },
                    "verdict": "Safe",
                    "reason": "EHS standard PPE compliance check passed."
                }
            ]
            
        return detections
