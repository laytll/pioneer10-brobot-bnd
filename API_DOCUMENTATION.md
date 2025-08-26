# WebSocket Pose Detection API - Frontend Developer Guide

## 🚀 What changed (simplified server)

- No server-side reformatting of pose data. The server now passes through the SDK’s meta as-is (made JSON-safe only).
- HTTP endpoints trimmed to metadata/status only.
- WebSocket is the real‑time transport for video and meta.

### Server behavior
- Rate limiting: ~15 FPS video
- Video frames: JPEG base64, horizontally mirrored for “selfie” view.

---

## WebSocket Events

### subscribe_combined
Subscribe to both meta and video (15 FPS max)
```javascript
socket.emit('subscribe_combined');
```

### combined_update
Meta and frame in a single event
```javascript
socket.on('combined_update', (data) => {
  videoElement.src = 'data:image/jpeg;base64,' + data.frame;
  // data.meta contains the raw pose detection output, see format below.
});
```

---

## HTTP Endpoints

- GET /api/status — API status and subscriber counts
- GET /api/meta — Latest raw meta (JSON-safe)

Example
```bash
curl http://SERVER_IP:5000/api/meta
```
Response
```json
{
  "timestamp": 1724245200.12,
  "meta": {
    "yolov8spose-yolov8n": {
      "keypoints": [[...]],
      "boxes": [[...]],
      "scores": [...]
    }
  }
}
```

---

## Data Format (raw meta passthrough)

The server forwards the SDK’s meta with no semantic changes. Arrays are converted to lists for JSON.

Notes on default structure (typical YOLOv8 Pose):
- keypoints shape: [N, 17, 3] => N persons, 17 COCO points, per‑point [x, y, conf]
- boxes shape: [N, 4] => [x1, y1, x2, y2]
- scores shape: [N] => per-person confidence
- Task name key (e.g., "yolov8spose-yolov8n") may vary with the configured network.

### combined_update (meta + frame)
```json
{
  "timestamp": 1724245200.12,
  "meta": {
    "yolov8spose-yolov8n": {
      "keypoints": [
        [
          [608.6, 138.8, 0.95],
          [610.2, 133.1, 0.94],
          [599.1, 132.8, 0.93]
        ]
      ],
      "boxes": [
        [580.1, 120.5, 640.0, 250.3]
      ],
      "scores": [0.91]
    }
  },
  "frame": "/9j/4AAQSkZJRgABAQAAAQ...",
  "format": "jpeg_base64"
}
```

---

## Client performance tips

- Implement tab focus based unsubscribe to prevent backpressure
- Avoid storing prior base64 strings; reuse elements.

---