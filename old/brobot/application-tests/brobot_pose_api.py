#!/usr/bin/env python
"""
Brobot Pose API - YOLOv8l-pose Integration
REST API for pose detection compatible with brobot frontend
"""

from axelera.app import config, display
from axelera.app.stream import create_inference_stream
from axelera.app.meta import CocoBodyKeypointsMeta
import cv2
import numpy as np
from flask import Flask, Response, jsonify, request
from flask_cors import CORS
import json
import threading
import queue
import time
import base64
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BrobotPoseAPI:
    def __init__(self, model_name="yolov8spose-yolov8n", video_source=0):
        self.app = Flask(__name__)
        CORS(self.app)  # Enable CORS for frontend compatibility
        
        self.video_source = video_source
        self.model_name = model_name
        self.frame_queue = queue.Queue(maxsize=10)
        self.current_poses = []
        self.current_frame = None
        self.is_running = False
        self.stream_active = False
        
        # Performance metrics
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        # Initialize the inference stream
        try:
            # Convert video source to proper format for Axelera SDK
            if isinstance(video_source, int):
                # For camera, use string format like "0", "1", etc.
                source_list = [str(video_source)]
            else:
                # For file paths, use as string
                source_list = [str(video_source)]
            
            self.stream = create_inference_stream(
                network=self.model_name,
                sources=source_list,
            )
            logger.info(f"Initialized stream with model: {self.model_name}")
            logger.info(f"Video source: {source_list}")
        except Exception as e:
            logger.error(f"Failed to initialize stream: {e}")
            raise
        
        # Setup Flask routes
        self.setup_routes()
    
    def setup_routes(self):
        """Setup all API endpoints for brobot compatibility"""
        
        @self.app.route('/api/health', methods=['GET'])
        def get_health():
            """Health check endpoint"""
            return jsonify({
                'status': 'healthy',
                'service': 'brobot-pose-api',
                'version': '1.0.0',
                'timestamp': datetime.now().isoformat(),
                'model_loaded': hasattr(self, 'stream'),
                'stream_active': self.stream_active
            })
        
        @self.app.route('/api/status', methods=['GET'])
        def get_status():
            """Get system status"""
            return jsonify({
                'status': 'running' if self.is_running else 'stopped',
                'model': self.model_name,
                'video_source': str(self.video_source),
                'stream_active': self.stream_active,
                'fps': self.fps,
                'uptime': time.time() - self.start_time,
                'timestamp': datetime.now().isoformat()
            })
        
        @self.app.route('/api/poses', methods=['GET'])
        def get_poses():
            """Get current pose detection data"""
            return jsonify({
                'timestamp': time.time(),
                'pose_count': len(self.current_poses),
                'poses': self.current_poses,
                'fps': self.fps,
                'model': self.model_name
            })
        
        @self.app.route('/api/poses/summary', methods=['GET'])
        def get_poses_summary():
            """Get summarized pose data"""
            summary = {
                'timestamp': time.time(),
                'people_detected': len(self.current_poses),
                'average_confidence': 0.0,
                'visible_keypoints_avg': 0.0,
                'bounding_boxes': []
            }
            
            if self.current_poses:
                total_confidence = sum(pose['confidence'] for pose in self.current_poses)
                summary['average_confidence'] = total_confidence / len(self.current_poses)
                
                total_visible = 0
                for pose in self.current_poses:
                    visible_kpts = sum(1 for kpt in pose['keypoints'].values() if kpt['visibility'] > 0.5)
                    total_visible += visible_kpts
                    
                    bbox = pose['bounding_box']
                    summary['bounding_boxes'].append({
                        'person_id': pose['person_id'],
                        'center': {
                            'x': (bbox['x1'] + bbox['x2']) / 2,
                            'y': (bbox['y1'] + bbox['y2']) / 2
                        },
                        'width': bbox['x2'] - bbox['x1'],
                        'height': bbox['y2'] - bbox['y1']
                    })
                
                if self.current_poses:
                    summary['visible_keypoints_avg'] = total_visible / len(self.current_poses)
            
            return jsonify(summary)
        
        @self.app.route('/api/video/feed')
        def video_feed():
            """Live video stream with pose annotations"""
            return Response(
                self.generate_frames(),
                mimetype='multipart/x-mixed-replace; boundary=frame'
            )
        
        @self.app.route('/api/video/frame', methods=['GET'])
        def get_current_frame():
            """Get current frame as base64"""
            if self.current_frame is not None:
                _, buffer = cv2.imencode('.jpg', self.current_frame)
                frame_b64 = base64.b64encode(buffer).decode('utf-8')
                
                return jsonify({
                    'timestamp': time.time(),
                    'image': frame_b64,
                    'pose_count': len(self.current_poses),
                    'format': 'jpeg'
                })
            
            return jsonify({'error': 'No frame available'}), 404
        
        @self.app.route('/api/control/start', methods=['POST'])
        def start_stream():
            """Start pose detection"""
            if not self.is_running:
                self.start_processing()
                return jsonify({'status': 'started', 'timestamp': time.time()})
            return jsonify({'status': 'already_running'})
        
        @self.app.route('/api/control/stop', methods=['POST'])
        def stop_stream():
            """Stop pose detection"""
            self.stop_processing()
            return jsonify({'status': 'stopped', 'timestamp': time.time()})
        
        @self.app.route('/api/extract_keypoints', methods=['POST'])
        def extract_keypoints():
            """Extract keypoints from uploaded image or current frame"""
            try:
                # Check if image is uploaded in request
                if 'image' in request.files:
                    file = request.files['image']
                    # Process uploaded image (implementation depends on requirements)
                    return jsonify({
                        'error': 'Image upload processing not implemented yet',
                        'suggestion': 'Use /api/poses for real-time pose data'
                    }), 501
                else:
                    # Return current pose data
                    return jsonify({
                        'timestamp': time.time(),
                        'keypoints_extracted': len(self.current_poses),
                        'poses': self.current_poses,
                        'message': 'Current real-time pose data'
                    })
            except Exception as e:
                return jsonify({'error': str(e)}), 500
    
    def start_processing(self):
        """Start pose detection processing"""
        if not self.is_running:
            self.is_running = True
            self.stream_active = True
            self.start_time = time.time()
            self.frame_count = 0
            
            self.processing_thread = threading.Thread(
                target=self.process_stream, 
                daemon=True,
                name="BrobotPoseProcessing"
            )
            self.processing_thread.start()
            logger.info("Started pose detection processing")
    
    def stop_processing(self):
        """Stop pose detection processing"""
        self.is_running = False
        self.stream_active = False
        logger.info("Stopped pose detection processing")
    
    def process_stream(self):
        """Process the inference stream and extract pose data"""
        logger.info("Starting stream processing...")
        
        try:
            # Fix: Iterate over FrameResult objects directly, don't unpack
            for frame_result in self.stream:
                if not self.is_running:
                    break
                
                self.frame_count += 1
                
                # Calculate FPS
                elapsed_time = time.time() - self.start_time
                if elapsed_time > 0:
                    self.fps = self.frame_count / elapsed_time
                
                # Extract image and metadata from frame_result
                image = frame_result.image
                meta = frame_result.meta
                
                # Extract pose information from metadata
                poses = []
                if hasattr(meta, 'items'):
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
                                    'keypoints': self.format_keypoints(keypoints),
                                    'timestamp': time.time()
                                }
                                poses.append(pose_data)
                
                # Update current data
                self.current_poses = poses
                
                # Convert PIL image to OpenCV format
                if hasattr(image, 'mode'):  # PIL Image
                    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                else:  # Already numpy array
                    frame = image
                
                # Draw pose annotations
                annotated_frame = self.draw_poses(frame, poses)
                
                # Update current frame and queue
                self.current_frame = annotated_frame.copy()
                
                if not self.frame_queue.full():
                    self.frame_queue.put(annotated_frame)
                else:
                    try:
                        self.frame_queue.get_nowait()
                        self.frame_queue.put(annotated_frame)
                    except queue.Empty:
                        pass
                        
        except Exception as e:
            logger.error(f"Error in stream processing: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stream_active = False
            logger.info("Stream processing ended")
    
    def format_keypoints(self, keypoints):
        """Format keypoints according to COCO format"""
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
        # COCO skeleton connections (0-indexed)
        skeleton = [
            [15, 13], [13, 11], [16, 14], [14, 12], [11, 12],
            [5, 11], [6, 12], [5, 6], [5, 7], [6, 8],
            [7, 9], [8, 10], [1, 2], [0, 1], [0, 2],
            [1, 3], [2, 4], [3, 5], [4, 6]
        ]
        
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255)
        ]
        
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
            label = f"Person {pose['person_id']}: {pose['confidence']:.2f}"
            cv2.putText(frame, label, 
                       (int(bbox['x1']), int(bbox['y1']) - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw keypoints
            for name, kpt in keypoints.items():
                if kpt['visibility'] > 0.5:
                    cv2.circle(frame, (int(kpt['x']), int(kpt['y'])), 4, color, -1)
            
            # Draw skeleton
            keypoint_list = list(keypoints.values())
            for connection in skeleton:
                if connection[0] < len(keypoint_list) and connection[1] < len(keypoint_list):
                    kpt1 = keypoint_list[connection[0]]
                    kpt2 = keypoint_list[connection[1]]
                    
                    if kpt1['visibility'] > 0.5 and kpt2['visibility'] > 0.5:
                        cv2.line(frame, 
                               (int(kpt1['x']), int(kpt1['y'])), 
                               (int(kpt2['x']), int(kpt2['y'])), 
                               color, 2)
        
        # Add frame info
        cv2.putText(frame, f"FPS: {self.fps:.1f} | People: {len(poses)}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def generate_frames(self):
        """Generate frames for video streaming"""
        while True:
            try:
                if not self.frame_queue.empty():
                    frame = self.frame_queue.get()
                    
                    ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                else:
                    time.sleep(0.01)
            except Exception as e:
                logger.error(f"Error generating frame: {e}")
                break
    
    def run(self, host='0.0.0.0', port=5000, debug=False):
        """Start the API server"""
        self.start_processing()
        
        logger.info(f"Starting Brobot Pose API on {host}:{port}")
        logger.info(f"Model: {self.model_name}")
        logger.info("Available endpoints:")
        logger.info(f"  - Health: http://{host}:{port}/api/health")
        logger.info(f"  - Status: http://{host}:{port}/api/status")
        logger.info(f"  - Poses: http://{host}:{port}/api/poses")
        logger.info(f"  - Video: http://{host}:{port}/api/video/feed")
        
        self.app.run(host=host, port=port, debug=debug, threaded=True)

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Brobot Pose API Server')
    parser.add_argument('--model', default='yolov8spose-yolov8n', 
                       help='YOLO pose model (default: yolov8spose-yolov8n)')
    parser.add_argument('--source', default=0, 
                       help='Video source: camera index or file path (default: 0)')
    parser.add_argument('--host', default='0.0.0.0', 
                       help='Host (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000, 
                       help='Port (default: 5000)')
    parser.add_argument('--debug', action='store_true', 
                       help='Enable debug mode')
    
    args = parser.parse_args()
    
    # Keep source as provided by user - don't convert to int yet
    # The BrobotPoseAPI class will handle the conversion
    video_source = args.source
    
    api = BrobotPoseAPI(
        model_name=args.model,
        video_source=video_source
    )
    
    try:
        api.run(host=args.host, port=args.port, debug=args.debug)
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        api.stop_processing()

if __name__ == "__main__":
    main()
