import argparse
import cv2
import sys
from pose_detector import MultiPersonPoseDetector

def main():
    parser = argparse.ArgumentParser(description="Multi-Person Pose Detection CLI Demo")
    parser.add_argument("--source", type=str, default="0", 
                        help="Video source: '0' for webcam, or path to a video file.")
    parser.add_argument("--model", type=str, default="yolov8n-pose.pt", 
                        help="YOLO model path (e.g., yolov8n-pose.pt, yolov8s-pose.pt)")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold")
    parser.add_argument("--overcrowd", type=int, default=3, help="Max people before overcrowding alert")
    parser.add_argument("--win-left", type=float, default=0.1, help="Left window boundary (0.0 - 1.0)")
    parser.add_argument("--win-right", type=float, default=0.9, help="Right window boundary (0.0 - 1.0)")
    args = parser.parse_args()

    # Initialize Detector
    print(f"Loading model '{args.model}'...")
    try:
        detector = MultiPersonPoseDetector(
            model_path=args.model, 
            conf_threshold=args.conf,
            overcrowd_threshold=args.overcrowd,
            window_left=args.win_left,
            window_right=args.win_right
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # Open Video Source
    source = int(args.source) if args.source.isdigit() else args.source
    
    # Use DirectShow backend on Windows for webcam to prevent MSMF errors (-1072875772)
    if isinstance(source, int) and sys.platform.startswith('win'):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source {args.source}")
        sys.exit(1)
        
    # Attempt to force standard resolution to help DirectShow wake up the camera
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print(f"Starting detection on source {source}. Press 'q' to quit.")
    black_frame_warning_printed = False
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        # Check if frame is completely black
        if not black_frame_warning_printed and frame.sum() == 0:
            print("\n[WARNING] Captured frame is completely black!")
            print("This usually means:")
            print("  1. Your privacy shutter is closed.")
            print("  2. Camera index 0 is a virtual/IR camera. Try running: python cli_demo.py --source 1 (or 2)")
            black_frame_warning_printed = True
            
        # Process frame
        detections, alerts = detector.process_frame(frame)
        
        # Draw results
        annotated_frame = detector.draw_poses(frame, detections, alerts)
        
        # Print detected count to console for CLI demonstration
        print(f"\rDetected {len(detections)} person(s)", end="")
        
        # Display
        cv2.imshow("Multi-Person Pose Demo", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nExiting...")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
