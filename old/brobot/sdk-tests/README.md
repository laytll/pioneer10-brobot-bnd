# Brobot Pose API

A comprehensive REST API for real-time human pose detection using YOLOv8l-pose model with the Axelera SDK.

## Features

- 🤖 **YOLOv8l-pose** integration for high-accuracy pose detection
- 🎥 **Real-time video streaming** with pose annotations
- 🔄 **RESTful API** with comprehensive endpoints
- 📊 **Performance metrics** (FPS, confidence scores)
- 🎯 **Individual keypoint access** for specific body parts
- 🌐 **CORS enabled** for frontend integration
- ⚡ **Hardware accelerated** inference via Axelera SDK

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Make sure you're in the voyager-sdk environment
source /home/aetina/voyager-sdk/venv/bin/activate
```

### 2. Start the API Server

```bash
# Basic usage (webcam as source)
python brobot_api.py

# Custom configuration
python brobot_api.py --model yolov8l-pose --source 0 --port 5000

# Use video file as source
python brobot_api.py --source /path/to/video.mp4

# Help
python brobot_api.py --help
```

### 3. Test the API

```bash
# Run all tests
python test_brobot_api.py

# Quick health check
python test_brobot_api.py --test quick

# View video stream only
python test_brobot_api.py --test stream --duration 30
```

## API Endpoints

### Health & Status

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check and service info |
| `/api/status` | GET | Current system status and metrics |
| `/api/config` | GET | Configuration and available endpoints |

### Pose Detection

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/poses` | GET | Complete pose data for all detected people |
| `/api/poses/summary` | GET | Summarized pose statistics |
| `/api/poses/person/<id>` | GET | Pose data for specific person |
| `/api/poses/keypoint/<name>` | GET | Specific keypoint data for all people |

### Video Streaming

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/video/feed` | GET | Live video stream with annotations |
| `/api/video/frame` | GET | Current frame as base64 encoded image |

### Control

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/control/start` | POST | Start pose detection processing |
| `/api/control/stop` | POST | Stop pose detection processing |

## API Response Examples

### Health Check
```json
{
  "status": "healthy",
  "service": "brobot-pose-api",
  "version": "1.0.0",
  "timestamp": "2025-07-26T10:30:00",
  "model_loaded": true,
  "stream_active": true
}
```

### Pose Data
```json
{
  "timestamp": 1690363800.123,
  "pose_count": 2,
  "poses": [
    {
      "person_id": 0,
      "confidence": 0.92,
      "timestamp": 1690363800.123,
      "bounding_box": {
        "x1": 150.5,
        "y1": 80.2,
        "x2": 380.7,
        "y2": 450.8
      },
      "keypoints": {
        "nose": {"x": 265.1, "y": 120.3, "visibility": 0.95},
        "left_eye": {"x": 255.8, "y": 115.2, "visibility": 0.89},
        "right_eye": {"x": 274.3, "y": 114.7, "visibility": 0.91},
        // ... all 17 COCO keypoints
      }
    }
  ],
  "fps": 28.5,
  "model": "yolov8l-pose"
}
```

### Keypoint Data
```json
{
  "keypoint": "nose",
  "timestamp": 1690363800.123,
  "data": [
    {
      "person_id": 0,
      "keypoint": "nose",
      "position": {"x": 265.1, "y": 120.3},
      "visibility": 0.95,
      "confidence": 0.92
    }
  ]
}
```

## COCO Keypoints

The API uses the standard COCO pose format with 17 keypoints:

```
0: nose           9: left_wrist     
1: left_eye      10: right_wrist    
2: right_eye     11: left_hip       
3: left_ear      12: right_hip      
4: right_ear     13: left_knee      
5: left_shoulder 14: right_knee     
6: right_shoulder 15: left_ankle    
7: left_elbow    16: right_ankle    
8: right_elbow   
```

## Frontend Integration

### JavaScript Example

```javascript
// Get pose data
async function getPoses() {
    const response = await fetch('http://localhost:5000/api/poses');
    const data = await response.json();
    return data.poses;
}

// Display video stream
function showVideoStream() {
    const img = document.createElement('img');
    img.src = 'http://localhost:5000/api/video/feed';
    img.style.width = '100%';
    document.body.appendChild(img);
}

// Get specific keypoint data
async function getKeypoint(keypointName) {
    const response = await fetch(`http://localhost:5000/api/poses/keypoint/${keypointName}`);
    return await response.json();
}
```

### React Example

```jsx
import React, { useState, useEffect } from 'react';

function BrobotPoseViewer() {
    const [poses, setPoses] = useState([]);
    const [status, setStatus] = useState({});

    useEffect(() => {
        const interval = setInterval(async () => {
            // Get pose data
            const poseResponse = await fetch('http://localhost:5000/api/poses');
            const poseData = await poseResponse.json();
            setPoses(poseData.poses);

            // Get status
            const statusResponse = await fetch('http://localhost:5000/api/status');
            const statusData = await statusResponse.json();
            setStatus(statusData);
        }, 100); // 10 FPS update rate

        return () => clearInterval(interval);
    }, []);

    return (
        <div>
            <h2>Brobot Pose Detection</h2>
            <div>FPS: {status.fps?.toFixed(1)} | People: {poses.length}</div>
            <img 
                src="http://localhost:5000/api/video/feed" 
                alt="Pose Detection Stream"
                style={{width: '100%', maxWidth: '800px'}}
            />
            <div>
                {poses.map(pose => (
                    <div key={pose.person_id}>
                        Person {pose.person_id}: {(pose.confidence * 100).toFixed(1)}% confidence
                    </div>
                ))}
            </div>
        </div>
    );
}
```

## Performance Tuning

### Model Selection
- `yolov8n-pose`: Fastest, lower accuracy
- `yolov8s-pose`: Balanced speed/accuracy
- `yolov8m-pose`: Good accuracy
- `yolov8l-pose`: High accuracy (recommended)
- `yolov8x-pose`: Highest accuracy, slower

### Optimization Tips
1. **Frame Rate**: Use `--fps` parameter to limit processing rate
2. **Resolution**: Lower input resolution for better performance
3. **Queue Size**: Adjust `maxsize` in frame queues
4. **Hardware**: Ensure proper Axelera SDK hardware acceleration

## Troubleshooting

### Common Issues

1. **"ModuleNotFoundError: No module named 'axelera.app'"**
   ```bash
   # Make sure you're in the correct environment
   source /home/aetina/voyager-sdk/venv/bin/activate
   cd /home/aetina/voyager-sdk
   ```

2. **Camera not found**
   ```bash
   # List available cameras
   ls /dev/video*
   
   # Try different camera indices
   python brobot_api.py --source 1
   ```

3. **Low FPS**
   - Check if hardware acceleration is enabled
   - Try a smaller/faster model
   - Reduce input resolution

4. **API not responding**
   ```bash
   # Check if server is running
   curl http://localhost:5000/api/health
   
   # Check firewall/network settings
   netstat -tuln | grep 5000
   ```

## Development

### Adding New Endpoints

1. Add route in `setup_routes()` method
2. Implement handler function
3. Update API documentation
4. Add test in `test_brobot_api.py`

### Custom Analysis

The pose data can be extended for custom analysis:

```python
def analyze_pose(pose_data):
    """Custom pose analysis"""
    keypoints = pose_data['keypoints']
    
    # Calculate pose metrics
    shoulder_width = abs(
        keypoints['left_shoulder']['x'] - 
        keypoints['right_shoulder']['x']
    )
    
    # Detect specific poses
    arms_raised = (
        keypoints['left_wrist']['y'] < keypoints['left_shoulder']['y'] and
        keypoints['right_wrist']['y'] < keypoints['right_shoulder']['y']
    )
    
    return {
        'shoulder_width': shoulder_width,
        'arms_raised': arms_raised
    }
```

## License

This project is part of the Brobot application using the Axelera Voyager SDK.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review Axelera SDK documentation
3. Test with the provided client script
