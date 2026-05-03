import cv2
import numpy as np
from ultralytics import YOLO

class MultiPersonPoseDetector:
    def __init__(self, model_path='yolov8n-pose.pt', conf_threshold=0.3, 
                 overcrowd_threshold=3, window_left=0.1, window_right=0.9):
        """
        Initializes the YOLOv8 pose model.
        Args:
            model_path (str): Path to the YOLOv8 pose model (e.g., 'yolov8n-pose.pt').
            conf_threshold (float): Minimum confidence threshold for detections.
            overcrowd_threshold (int): Max people allowed before overcrowding alert.
            window_left (float): Left boundary for unsafe position (0.0 to 1.0).
            window_right (float): Right boundary for unsafe position (0.0 to 1.0).
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.config = {
            "overcrowd_threshold": overcrowd_threshold,
            "window_left": window_left,
            "window_right": window_right
        }

    def process_frame(self, frame):
        """
        Processes a single BGR frame and returns detected poses.
        Args:
            frame (np.ndarray): BGR image frame from OpenCV.
        Returns:
            tuple: (detections, alerts)
        """
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            keypoints = result.keypoints
            
            if boxes is None or keypoints is None:
                continue
                
            for i in range(len(boxes)):
                box = boxes.xyxy[i].cpu().numpy().tolist()
                conf = boxes.conf[i].cpu().item()
                # keypoints.data shape is (N, 17, 3) where 3 is (x, y, conf)
                kpts = keypoints.data[i].cpu().numpy().tolist() if hasattr(keypoints, 'data') else []
                
                detections.append({
                    "box": box,
                    "confidence": conf,
                    "keypoints": kpts
                })
                
        # Evaluate Safety
        h, w = frame.shape[:2]
        alerts = self.evaluate_safety(detections, w, h)
        
        return detections, alerts

    def evaluate_safety(self, detections, frame_width, frame_height):
        cfg = self.config
        standing_count = 0
        unsafe_count = 0
        
        for det in detections:
            kpts = det["keypoints"]
            is_standing = False
            is_unsafe = False
            
            # 1. Check Standing (Hips: 11, 12. Knees: 13, 14)
            hips = [k for i, k in enumerate(kpts) if i in (11, 12) and len(k) >= 3 and k[2] > 0.4]
            knees = [k for i, k in enumerate(kpts) if i in (13, 14) and len(k) >= 3 and k[2] > 0.4]
            
            if hips and knees:
                avg_hip_y = sum(h[1] for h in hips) / len(hips)
                avg_knee_y = sum(k[1] for k in knees) / len(knees)
                if avg_hip_y < avg_knee_y - (frame_height * 0.08):
                    is_standing = True
                    
            # 2. Check Unsafe Position (Nose:0, Ears:3,4, Elbows:7,8, Wrists:9,10)
            check_indices = [0, 3, 4, 7, 8, 9, 10]
            for idx in check_indices:
                if idx < len(kpts) and len(kpts[idx]) >= 3:
                    x, y, conf = kpts[idx]
                    if conf > 0.4:
                        norm_x = x / frame_width
                        if norm_x < cfg["window_left"] or norm_x > cfg["window_right"]:
                            is_unsafe = True
                            break
                            
            det["alerts"] = {"standing": is_standing, "unsafe_position": is_unsafe}
            if is_standing: standing_count += 1
            if is_unsafe: unsafe_count += 1
            
        return {
            "overcrowding": len(detections) > cfg["overcrowd_threshold"],
            "standing": standing_count > 0,
            "unsafe_position": unsafe_count > 0,
            "passenger_count": len(detections)
        }

    def draw_poses(self, frame, detections, alerts=None):
        """
        Draws bounding boxes, keypoints, skeleton lines, window boundaries, and alerts.
        """
        h, w = frame.shape[:2]
        annotated_frame = frame.copy()
        
        # Draw Window Boundaries
        win_left = int(self.config["window_left"] * w)
        win_right = int(self.config["window_right"] * w)
        cv2.line(annotated_frame, (win_left, 0), (win_left, h), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(annotated_frame, (win_right, 0), (win_right, h), (255, 255, 255), 2, cv2.LINE_AA)
        
        # COCO Keypoint Connections for Skeleton
        skeleton_connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),  # Head
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
            (5, 11), (6, 12), (11, 12),  # Torso
            (11, 13), (13, 15), (12, 14), (14, 16)  # Legs
        ]

        for det in detections:
            color = (0, 0, 255) if (det.get("alerts", {}).get("unsafe_position") or det.get("alerts", {}).get("standing")) else (255, 144, 30)
            
            # Draw Bounding Box
            x1, y1, x2, y2 = map(int, det["box"])
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            kpts = det["keypoints"]
            
            # Draw Skeleton Lines
            for connection in skeleton_connections:
                pt1_idx, pt2_idx = connection
                if pt1_idx < len(kpts) and pt2_idx < len(kpts):
                    pt1 = kpts[pt1_idx]
                    pt2 = kpts[pt2_idx]
                    if len(pt1) >= 3 and len(pt2) >= 3:
                        x1_c, y1_c, conf1 = pt1
                        x2_c, y2_c, conf2 = pt2
                        if conf1 > 0.4 and conf2 > 0.4:
                            cv2.line(annotated_frame, (int(x1_c), int(y1_c)), (int(x2_c), int(y2_c)), (0, 255, 255), 2)
            
            # Draw Keypoint Dots
            for i, kpt in enumerate(kpts):
                if len(kpt) >= 3:
                    x, y, conf = kpt
                    if conf > 0.4:
                        cv2.circle(annotated_frame, (int(x), int(y)), 4, (0, 0, 255), -1)

        # Draw Overall Alerts
        if alerts:
            y_offset = 30
            if alerts["overcrowding"]:
                cv2.putText(annotated_frame, f"ALERT: OVERCROWDING ({alerts['passenger_count']})", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                y_offset += 30
            if alerts["standing"]:
                cv2.putText(annotated_frame, "ALERT: STANDING PASSENGER", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                y_offset += 30
            if alerts["unsafe_position"]:
                cv2.putText(annotated_frame, "ALERT: UNSAFE POSITION (OUT OF WINDOW)", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                
        return annotated_frame
