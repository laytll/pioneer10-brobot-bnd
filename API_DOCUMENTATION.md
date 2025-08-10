# WebSocket Pose Detection API - Frontend Developer Guide

## 🚀 Performance Optimizations (IMPORTANT)

The API server includes comprehensive optimizations for production use:

### Server-Side Optimizations
- **Rate Limiting**: 15 FPS video stream, 20 FPS pose updates for stability
- **Buffer Management**: Automatic client cleanup and memory management
- **Quality Control**: JPEG quality=15 for optimal size/quality balance
- **Mirror & Color**: Images are horizontally mirrored and color-corrected (BGR→RGB)

### Recommended Client Optimizations
```javascript
// Memory management - implement in your frontend
let frameDropEnabled = true;
let cleanupCount = 0;
let droppedFrames = 0;

function manualCleanup() {
    // Clear arrays and trigger garbage collection
    if (window.gc) window.gc();
    // Clear old video frames from DOM
    // Reset statistics arrays
}

// Frame dropping for latency control
socket.on('video_update', (data) => {
    const latency = Date.now() - (data.timestamp * 1000);
    
    // Drop frames with high latency to prevent buildup
    if (frameDropEnabled && latency > 800) {
        droppedFrames++;
        console.log(`Dropped frame: ${latency}ms latency`);
        return;
    }
    
    // Process frame normally
    updateVideoDisplay(data.frame);
});

// Auto cleanup every 2 minutes or at 120MB memory
setInterval(() => {
    const memUsage = performance.memory ? 
        Math.round(performance.memory.usedJSHeapSize / 1024 / 1024) : 0;
    
    if (memUsage > 120 || Date.now() - lastCleanup > 120000) {
        manualCleanup();
    }
}, 5000);
```

## Events

## WebSocket Events

### 🎯 Core Events

#### `subscribe_poses`
Subscribe to real-time pose detection (20 FPS max)
```javascript
socket.emit('subscribe_poses');
```

#### `subscribe_video` 
Subscribe to video stream (15 FPS max, quality optimized)
```javascript
socket.emit('subscribe_video');
```

#### `pose_update` 
Real-time pose data with timestamps
```javascript
socket.on('pose_update', (data) => {
    const latency = Date.now() - (data.timestamp * 1000);
    console.log(`Pose latency: ${latency}ms`);
    console.log(`People detected: ${data.people_count}`);
    
    data.poses.forEach(person => {
        console.log(`Person ${person.person_id}: ${Object.keys(person.keypoints).length} keypoints`);
        // Available keypoints: nose, left_eye, right_eye, left_ear, right_ear,
        // left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist,
        // left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle
    });
});
```

#### `video_update`
Optimized video frames with timestamps
```javascript
socket.on('video_update', (data) => {
    const latency = Date.now() - (data.timestamp * 1000);
    
    // Implement frame dropping for performance
    if (latency > 800) {
        console.log('Dropping high latency frame');
        return;
    }
    
    // Display frame (base64 JPEG)
    videoElement.src = 'data:image/jpeg;base64,' + data.frame;
});
```

## 📊 Performance Expectations

### Optimal Performance Targets
- **Latency**: 25-100ms average (excellent performance)
- **Memory Usage**: < 80MB sustained, auto-cleanup at 120MB
- **Frame Rate**: 15 FPS video, 20 FPS poses (server limited for stability)
- **Frame Drops**: < 5% in optimal network conditions

### Performance Monitoring
```javascript
// Track key metrics
const performanceMetrics = {
    latencyHistory: [],
    droppedFrames: 0,
    memoryUsage: 0,
    avgLatency: 0
};

function updateLatencyStats(latency) {
    performanceMetrics.latencyHistory.push(latency);
    if (performanceMetrics.latencyHistory.length > 30) {
        performanceMetrics.latencyHistory.shift();
    }
    
    const avg = performanceMetrics.latencyHistory.reduce((a, b) => a + b, 0) / 
                 performanceMetrics.latencyHistory.length;
    performanceMetrics.avgLatency = Math.round(avg);
    
    // Alert for performance issues
    if (latency > 500) {
        console.warn(`High latency detected: ${latency}ms`);
    }
}
```

## 🛠️ Production Implementation Checklist

### Required Frontend Features
- ✅ Frame dropping logic (>800ms latency)
- ✅ Memory monitoring and cleanup
- ✅ Latency tracking and display
- ✅ Error handling for connection failures
- ✅ Automatic reconnection logic
- ✅ Performance metrics dashboard

### Server Connection
```javascript
const socket = io('http://YOUR_SERVER_IP:5000', {
    transports: ['websocket'],
    upgrade: true,
    rememberUpgrade: true
});

socket.on('connect', () => {
    console.log('Connected to optimized pose detection server');
});

socket.on('disconnect', (reason) => {
    console.log(`Disconnected: ${reason}`);
    // Implement reconnection logic
});
```

## ⚡ Network Requirements
- **Bandwidth**: 2-5 Mbps recommended for video stream
- **Latency**: < 100ms network RTT for optimal experience  
- **Stability**: Stable WebSocket connection required

## 🎯 Key Points for Frontend Developers

1. **Server is optimized** - 15/20 FPS limits prevent overload
2. **Implement client-side frame dropping** - Essential for sustained performance
3. **Monitor memory usage** - Browser heap can grow quickly with video streams
4. **Use timestamps** - All events include server timestamps for latency calculation
5. **Handle reconnections** - Network drops require automatic reconnection
6. **Images are pre-processed** - Color corrected and mirrored for direct display

## Test Files Available
- `simple_test.html` - Optimized lightweight client with all features
- `websocket_test.html` - Full test suite with comprehensive monitoring
- `http_test.html` - HTTP fallback for debugging (slower, not recommended)

## Data Format

### Pose Update Response
```json
{
  "timestamp": 1659012345.67,
  "people_detected": 1,
  "poses": [
    {
      "person_id": 0,
      "confidence": 0.934,
      "keypoints": {
        "nose": {"x": 1067.0, "y": 630.0, "confidence": 0.990, "visible": true},
        "left_eye": {"x": 1093.0, "y": 529.0, "confidence": 0.942, "visible": true},
        "right_eye": {"x": 1041.0, "y": 531.0, "confidence": 0.963, "visible": true}
        // ... 17 COCO keypoints total
      }
    }
  ]
}
```

### Video Update Response
```json
{
  "timestamp": 1659012345.67,
  "frame": "/9j/4AAQSkZJRgABAQAAAQ...",  // base64 JPEG (mirrored image)
  "format": "jpeg_base64"
}
```

## 17 COCO Keypoints
```
nose, left_eye, right_eye, left_ear, right_ear,
left_shoulder, right_shoulder, left_elbow, right_elbow,
left_wrist, right_wrist, left_hip, right_hip,
left_knee, right_knee, left_ankle, right_ankle
```

## Simple Working Example
```html
<!DOCTYPE html>
<html>
<head>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.0.1/socket.io.js"></script>
</head>
<body>
    <img id="video" style="max-width: 640px;" />
    <div id="poses"></div>

    <script>
        const socket = io('http://192.168.0.156:5000');
        
        socket.on('connect', () => {
            socket.emit('subscribe_video');
            socket.emit('subscribe_poses');
        });
        
        socket.on('video_update', (data) => {
            document.getElementById('video').src = 'data:image/jpeg;base64,' + data.frame;
        });
        
        socket.on('pose_update', (data) => {
            document.getElementById('poses').innerHTML = `People: ${data.people_detected}`;
        });
    </script>
</body>
</html>
```

## Performance
- **Latency**: 25-100ms (real-time)
- **FPS**: ~30 FPS
- **Image**: Mirrored (selfie-style), JPEG 30% quality
- **Keypoint visibility**: Only keypoints with confidence > 0.3 have `visible: