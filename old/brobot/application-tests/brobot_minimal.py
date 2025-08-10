#!/usr/bin/env python
"""
Minimal Brobot Pose API - Working version
"""

print("🚀 Starting Brobot Pose API...")

# Test imports first
try:
    print("📦 Testing imports...")
    from axelera.app import config, display
    from axelera.app.stream import create_inference_stream
    print("✅ Axelera imports OK")
    
    from flask import Flask, jsonify, Response
    from flask_cors import CORS
    print("✅ Flask imports OK")
    
    import cv2
    import numpy as np
    import threading
    import time
    import queue
    print("✅ Other imports OK")
    
except Exception as e:
    print(f"❌ Import error: {e}")
    exit(1)

print("🔧 Creating Flask app...")
app = Flask(__name__)
CORS(app)

# Global variables
current_poses = []
frame_queue = queue.Queue(maxsize=5)
is_running = False

@app.route('/api/health')
def health():
    return jsonify({
        'status': 'healthy',
        'service': 'brobot-pose-api-minimal',
        'version': '1.0.0'
    })

@app.route('/api/status')
def status():
    return jsonify({
        'status': 'running' if is_running else 'stopped',
        'poses': len(current_poses)
    })

@app.route('/api/poses')
def poses():
    return jsonify({
        'pose_count': len(current_poses),
        'poses': current_poses,
        'timestamp': time.time()
    })

def pose_processing():
    """Background pose processing"""
    global current_poses, is_running
    
    print("🎯 Starting pose processing thread...")
    
    try:
        # Create inference stream
        print("🔄 Creating inference stream...")
        stream = create_inference_stream(
            network="yolov8spose-yolov8n",
            sources=[0],  # Use webcam
        )
        print("✅ Stream created successfully")
        
        is_running = True
        frame_count = 0
        
        for image, meta in stream:
            if not is_running:
                break
                
            frame_count += 1
            print(f"📸 Processing frame {frame_count}")
            
            # Extract pose information from metadata
            poses = []
            for task_name, task_meta in meta.items():
                print(f"🔍 Checking task: {task_name}")
                print(f"    Task meta type: {type(task_meta)}")
                print(f"    Task meta attributes: {[attr for attr in dir(task_meta) if not attr.startswith('_')]}")
                
                # Try to find pose data
                if hasattr(task_meta, 'keypoints') and task_meta.keypoints is not None:
                    print(f"✅ Found keypoints in {task_name}")
                    try:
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
                                'keypoints_count': len(keypoints) if keypoints is not None else 0
                            }
                            poses.append(pose_data)
                            print(f"👤 Person {i}: conf={score:.2f}, keypoints={len(keypoints) if keypoints else 0}")
                    except Exception as e:
                        print(f"⚠️  Error processing pose data: {e}")
            
            current_poses = poses
            print(f"📊 Updated poses: {len(poses)} people detected")
            
            # Limit processing rate
            if frame_count % 10 == 0:  # Every 10 frames
                time.sleep(0.1)
                
    except Exception as e:
        print(f"❌ Error in pose processing: {e}")
        import traceback
        traceback.print_exc()
    finally:
        is_running = False
        print("🛑 Pose processing stopped")

if __name__ == "__main__":
    print("🌐 Starting background pose processing...")
    
    # Start pose processing in background thread
    pose_thread = threading.Thread(target=pose_processing, daemon=True)
    pose_thread.start()
    
    print("🚀 Starting Flask server on port 5000...")
    print("📡 Available endpoints:")
    print("   - http://localhost:5000/api/health")
    print("   - http://localhost:5000/api/status") 
    print("   - http://localhost:5000/api/poses")
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")
        is_running = False
