# Python Backend Integration Guide

This document explains how to set up, run, and integrate the new Python-based multi-person pose detection module (located in `python_backend/`) with your main TanStack/React frontend.

## 1. Setup Environment

It's recommended to use a Python virtual environment to manage dependencies.

```bash
# Navigate to the Python backend directory
cd python_backend

# Create a virtual environment (optional but recommended)
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 2. Running the CLI Demo

You can immediately test the multi-person detection using the command-line interface.

```bash
# To run using your default webcam:
python cli_demo.py

# To run on a specific video file:
python cli_demo.py --source path/to/your/video.mp4

# Advanced configuration:
# Adjust the overcrowding threshold, and the window boundaries (0.0 to 1.0)
python cli_demo.py --source 0 --overcrowd 2 --win-left 0.15 --win-right 0.85
```

> **Note**: The first time you run this, it will automatically download the `yolov8n-pose.pt` model weights (about ~6MB).

## 3. Understanding the Code

The core logic is inside `pose_detector.py`. 
- **`MultiPersonPoseDetector`**: A class that loads the YOLOv8 model and evaluates passenger safety based on predefined rules.
- **`process_frame(frame)`**: Takes an OpenCV frame and returns a tuple `(detections, alerts)`:
  - `detections`: List of dictionaries containing:
    - `box`: Bounding box coordinates `[x1, y1, x2, y2]`
    - `confidence`: The confidence score of the detection
    - `keypoints`: A list of the 17 standard human keypoints `[[x, y, conf], [x, y, conf], ...]`.
    - `alerts`: Dictionary of safety violations specific to this person (`standing`, `unsafe_position`)
  - `alerts`: Dictionary of overall frame alerts (`overcrowding`, `standing`, `unsafe_position`, `passenger_count`).

## 4. Integration Strategies with Main System

Since your frontend is built with React (TanStack Start/Vite), it runs in the browser or via a Node.js server. Python runs as a separate process. You have two main ways to integrate them:

### Strategy A: WebSockets (Recommended for Real-time Video)

This is the best approach for integrating with your TanStack application since you want real-time video processing.

**1. Create the Python WebSocket Server (`python_backend/server.py`)**

First, install the required packages:
```bash
pip install fastapi uvicorn websockets
```

Create a new file `server.py` inside `python_backend/`:
```python
import asyncio
import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pose_detector import MultiPersonPoseDetector

app = FastAPI()
detector = MultiPersonPoseDetector(conf_threshold=0.3, overcrowd_threshold=3)

@app.websocket("/ws/detect")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Frontend connected!")
    try:
        while True:
            # Receive image frame from frontend as bytes
            data = await websocket.receive_bytes()
            
            # Decode bytes to OpenCV image
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is not None:
                # Process the frame
                detections, alerts = detector.process_frame(frame)
                
                # Send back the results as JSON
                await websocket.send_json({
                    "detections": detections,
                    "alerts": alerts
                })
    except WebSocketDisconnect:
        print("Frontend disconnected.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

Run the server with: `python server.py`

**2. Update your React Frontend (`src/hooks/use-pose-detector.ts`)**

In your TanStack app, instead of loading the MediaPipe model, you connect to the WebSocket, capture frames from the `<video>` element, and send them over.

```typescript
import { useEffect, useRef, useState } from 'react';

export function useWebSocketPoseDetector(videoRef: React.RefObject<HTMLVideoElement>, onResult: (data: any) => void) {
  const wsRef = useRef<WebSocket | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(document.createElement("canvas"));
  const [isConnected, setIsConnected] = useState(false);

  useEffect(() => {
    // Connect to the Python WebSocket server
    const ws = new WebSocket('ws://localhost:8000/ws/detect');
    wsRef.current = ws;

    ws.onopen = () => setIsConnected(true);
    ws.onclose = () => setIsConnected(false);
    
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      onResult(data); // Pass detections and alerts back to your UI
    };

    return () => ws.close();
  }, []);

  // Loop to continuously send frames
  useEffect(() => {
    let animationFrameId: number;
    
    const sendFrame = () => {
      if (isConnected && videoRef.current && videoRef.current.readyState >= 2) {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          // Compress frame to JPEG bytes and send to Python
          canvas.toBlob((blob) => {
            if (blob && wsRef.current?.readyState === WebSocket.OPEN) {
              wsRef.current.send(blob);
            }
          }, 'image/jpeg', 0.6); // 0.6 quality for faster networking
        }
      }
      // Send next frame after a small delay (e.g., target 15-30 FPS)
      setTimeout(() => {
        animationFrameId = requestAnimationFrame(sendFrame);
      }, 1000 / 20); 
    };

    if (isConnected) {
      animationFrameId = requestAnimationFrame(sendFrame);
    }

    return () => cancelAnimationFrame(animationFrameId);
  }, [isConnected]);

  return { isConnected };
}
```

By switching to this hook, your React app delegates the heavy lifting to the YOLOv8 model running in Python, and instantly updates the UI using the JSON `alerts` returned!
