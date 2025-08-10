from axelera.app import config, display
from axelera.app.stream import create_inference_stream
from axelera.app.meta import CocoBodyKeypointsMeta
import cv2
import numpy as np
from flask import Flask, Response, jsonify
import json
import threading
import queue
import time

class YoloPoseAPI:
    def __init__(self, model_name="yolov8n-pose", video_source=0):
        self.app = Flask(__name__)
        self.video_source = video_source
        self.model_name = model_name
        self.frame_queue = queue.Queue(maxsize=10)
        self.pose_data_queue = queue.Queue(maxsize=10)
        self.current_frame = None
        self.current_poses = []
        
        # Initialize the inference stream
        self.stream = create_inference_stream(
            network=self.model_name,
            sources=[video_source],
        )
        
        # Setup Flask routes
        self.setup_routes()
        
    def setup_routes(self):
        @self.app.route('/video_feed')
        def video_feed():
            return Response(self.generate_frames(),
                          mimetype='multipart/x-mixed-replace; boundary=frame')
        
        @self.app.route('/pose_data')
        def get_pose_data():
            return jsonify({
                'timestamp': time.time(),
                'poses': self.current_poses
            })
        
        @self.app.route('/status')
        def status():
            return jsonify({
                'model': self.model_name,
                'source': str(self.video_source),
                'active': True
            })
    
    def process_stream(self):
        """Process the inference stream and extract pose data"""
        for image, meta in self.stream:
            # Extract pose information from metadata
            poses = []
            for task_name, task_meta in meta.items():
                if hasattr(task_meta, 'keypoints') and task_meta.keypoints is not None:
                    # Convert pose data to serializable format
                    for i, (keypoints, box, score) in enumerate(zip(
                        task_meta.keypoints, task_meta.boxes, task_meta.scores
                    )):
                        pose_data = {
                            'person_id': i,
                            'confidence': float(score),
                            'bounding_box': {
                                'x1': float(box[0]),
                                'y1': float(box[1]),
                                'x2': float(box[2]),
                                'y2': float(box[3])
                            },
                            'keypoints': self.format_keypoints(keypoints)
                        }
                        poses.append(pose_data)
            
            # Update current data
            self.current_poses = poses
            
            # Convert PIL image to OpenCV format for streaming
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Draw pose annotations on frame
            annotated_frame = self.draw_poses(frame, poses)
            
            # Update current frame
            if not self.frame_queue.full():
                self.frame_queue.put(annotated_frame)
            
    def format_keypoints(self, keypoints):
        """Format keypoints according to COCO format"""
        # COCO pose keypoints: 17 points with (x, y, visibility)
        coco_keypoint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        formatted_keypoints = {}
        if keypoints is not None and len(keypoints) >= 51:  # 17 * 3
            for i, name in enumerate(coco_keypoint_names):
                x = float(keypoints[i * 3])
                y = float(keypoints[i * 3 + 1])
                visibility = float(keypoints[i * 3 + 2])
                formatted_keypoints[name] = {
                    'x': x,
                    'y': y,
                    'visibility': visibility
                }
        
        return formatted_keypoints
    
    def draw_poses(self, frame, poses):
        """Draw pose keypoints and skeleton on frame"""
        # COCO skeleton connections
        skeleton = [
            [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
            [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
            [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
            [2, 4], [3, 5], [4, 6], [5, 7]
        ]
        
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
        
        for i, pose in enumerate(poses):
            color = colors[i % len(colors)]
            keypoints = pose['keypoints']
            
            # Draw bounding box
            bbox = pose['bounding_box']
            cv2.rectangle(frame, 
                         (int(bbox['x1']), int(bbox['y1'])), 
                         (int(bbox['x2']), int(bbox['y2'])), 
                         color, 2)
            
            # Draw confidence score
            cv2.putText(frame, f"Person {pose['person_id']}: {pose['confidence']:.2f}", 
                       (int(bbox['x1']), int(bbox['y1']) - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Draw keypoints
            for name, kpt in keypoints.items():
                if kpt['visibility'] > 0.5:
                    cv2.circle(frame, (int(kpt['x']), int(kpt['y'])), 3, color, -1)
            
            # Draw skeleton
            for connection in skeleton:
                kpt1_name = list(keypoints.keys())[connection[0] - 1]
                kpt2_name = list(keypoints.keys())[connection[1] - 1]
                
                kpt1 = keypoints[kpt1_name]
                kpt2 = keypoints[kpt2_name]
                
                if kpt1['visibility'] > 0.5 and kpt2['visibility'] > 0.5:
                    cv2.line(frame, 
                           (int(kpt1['x']), int(kpt1['y'])), 
                           (int(kpt2['x']), int(kpt2['y'])), 
                           color, 2)
        
        return frame
    
    def generate_frames(self):
        """Generate frames for video streaming"""
        while True:
            try:
                if not self.frame_queue.empty():
                    frame = self.frame_queue.get()
                    
                    # Encode frame as JPEG
                    ret, buffer = cv2.imencode('.jpg', frame)
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                else:
                    time.sleep(0.01)  # Small delay to prevent busy waiting
            except Exception as e:
                print(f"Error generating frame: {e}")
                break
    
    def run(self, host='0.0.0.0', port=5000, debug=False):
        """Start the API server and stream processing"""
        # Start stream processing in a separate thread
        stream_thread = threading.Thread(target=self.process_stream, daemon=True)
        stream_thread.start()
        
        # Start Flask app
        self.app.run(host=host, port=port, debug=debug, threaded=True)

if __name__ == "__main__":
    # Example usage
    api = YoloPoseAPI(
        model_name="yolov8n-pose",  # or another pose model from your SDK
        video_source=0  # webcam, or path to video file
    )
    api.run(host='0.0.0.0', port=5000)