#!/usr/bin/env python
from axelera.app import config, display
from axelera.app.stream import create_inference_stream
import numpy as np
from flask import Flask, jsonify
from flask_cors import CORS
import threading
import time

stream = create_inference_stream(
        network="yolov8spose-yolov8n",
    sources=[
        "usb:20",
    ],
)

# COCO keypoint names for reference
COCO_KEYPOINTS = [
    'nose',           # 0
    'left_eye',       # 1
    'right_eye',      # 2
    'left_ear',       # 3
    'right_ear',      # 4
    'left_shoulder',  # 5
    'right_shoulder', # 6
    'left_elbow',     # 7
    'right_elbow',    # 8
    'left_wrist',     # 9
    'right_wrist',    # 10
    'left_hip',       # 11
    'right_hip',      # 12
    'left_knee',      # 13
    'right_knee',     # 14
    'left_ankle',     # 15
    'right_ankle'     # 16
]

# Global variables for API
current_poses = []
last_update_time = 0

# Flask API setup
app = Flask(__name__)
CORS(app)

@app.route('/api/keypoints', methods=['GET'])
def get_keypoints():
    """Get current pose keypoints"""
    return jsonify({
        'timestamp': last_update_time,
        'people_detected': len(current_poses),
        'poses': current_poses
    })

@app.route('/api/keypoints/simple', methods=['GET'])
def get_keypoints_simple():
    """Get simplified keypoint data - just coordinates"""
    simple_poses = []
    for pose in current_poses:
        simple_pose = {
            'person_id': pose['person_id'],
            'confidence': pose.get('confidence', 0),
            'keypoints': {name: {'x': kp['x'], 'y': kp['y']} 
                         for name, kp in pose['keypoints'].items() if kp['visible']}
        }
        simple_poses.append(simple_pose)
    
    return jsonify({
        'timestamp': last_update_time,
        'people_detected': len(simple_poses),
        'poses': simple_poses
    })

@app.route('/api/keypoints/person/<int:person_id>', methods=['GET'])
def get_person_keypoints(person_id):
    """Get keypoints for a specific person"""
    for pose in current_poses:
        if pose['person_id'] == person_id:
            return jsonify(pose)
    
    return jsonify({'error': f'Person {person_id} not found'}), 404

@app.route('/api/status', methods=['GET'])
def get_status():
    """Get API status"""
    return jsonify({
        'status': 'running',
        'people_detected': len(current_poses),
        'last_update': last_update_time,
        'model': 'yolov8spose-yolov8n'
    })

def start_api_server():
    """Start the Flask API server in a separate thread"""
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

def extract_keypoint_data(frame_result):
    poses = []

    # Access the metadata from frame_result
    if hasattr(frame_result, 'meta') and frame_result.meta:
        for task_name, task_meta in frame_result.meta.items():
            # Check for keypoints in the metadata
            if hasattr(task_meta, 'keypoints') and task_meta.keypoints is not None:
                keypoints = task_meta.keypoints
                
                # Also get bounding boxes and scores if available
                boxes = getattr(task_meta, 'boxes', None)
                scores = getattr(task_meta, 'scores', None)
                
                # Process each detected person
                for i, person_keypoints in enumerate(keypoints):
                    person_data = {
                        'person_id': i,
                        'keypoints': {}
                    }
                    
                    # Add bounding box and score if available - CONVERT TO NATIVE PYTHON TYPES
                    if boxes is not None and i < len(boxes):
                        # Convert numpy array to Python list
                        bbox = boxes[i]
                        if hasattr(bbox, 'tolist'):
                            person_data['bbox'] = bbox.tolist()
                        else:
                            person_data['bbox'] = [float(x) for x in bbox]
                    
                    if scores is not None and i < len(scores):
                        # Convert numpy scalar to Python float
                        score = scores[i]
                        person_data['confidence'] = float(score)
                    
                    # Extract individual keypoints (format: x, y, confidence)
                    if len(person_keypoints) >= 51:  # 17 keypoints * 3 values each
                        for j, keypoint_name in enumerate(COCO_KEYPOINTS):
                            # Convert all values to native Python types
                            x = float(person_keypoints[j * 3])
                            y = float(person_keypoints[j * 3 + 1])
                            conf = float(person_keypoints[j * 3 + 2])
                            
                            person_data['keypoints'][keypoint_name] = {
                                'x': x,
                                'y': y,
                                'confidence': conf,
                                'visible': conf > 0.5
                            }
                    
                    poses.append(person_data)
    
    return poses

def pose_processing_worker(stream):
    """Worker function to process poses and update global data"""
    global current_poses, last_update_time
    
    for frame_result in stream:
        # Extract keypoints from the current frame
        poses = extract_keypoint_data(frame_result)
        
        # Update global data
        current_poses = poses
        last_update_time = time.time()
        
        # Print status for debugging
        if poses:
            # print(f"Detected {len(poses)} people at {last_update_time}")
            for i, pose in enumerate(poses):
                visible_keypoints = sum(1 for kp in pose['keypoints'].values() if kp['visible'])
                # print(f"  Person {i}: {visible_keypoints} visible keypoints")
        # else:
            # print(f"No poses detected at {last_update_time}")

def main():
    """Main function that starts both pose processing and API server"""
    global stream
    
    # Start the API server in a separate thread
    import threading
    api_thread = threading.Thread(target=start_api_server, daemon=True)
    api_thread.start()
    print("API server started on http://0.0.0.0:5000")
    
    # Display available endpoints
    print("\nAvailable API endpoints:")
    print("  GET /api/keypoints         - All keypoints data")
    print("  GET /api/keypoints/simple  - Simplified keypoints (just x,y coordinates)")
    print("  GET /api/keypoints/person/<id> - Keypoints for specific person")
    print("  GET /api/status            - API status")
    
    try:
        # Start pose processing (this will run the main loop)
        pose_processing_worker(stream)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        stream.stop()

if __name__ == "__main__":
    import time
    main()
