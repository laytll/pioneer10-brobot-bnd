#!/usr/bin/env python
from axelera.app.stream import create_inference_stream
import numpy as np
import cv2
import base64
from flask import Flask, jsonify, request
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import threading
import time

# Global variables for API
current_meta = {}
last_update_time = 0
current_frame = None
current_frame_jpeg = None

# Flask API setup
app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins='*')

# globals for the socket
connected_clients = set()
subscribed_combined = set()

# Axelera InferenceStream
stream = create_inference_stream(
        network="yolov8lpose-custom", 
        # network="yolov8spose-yolov8n",
    sources=[
        "usb:20",
    ],
)

# $3 headless_processing_worker() puts frame_result here
def frame_to_jpeg_base64(frame_result, quality=60):
    """Convert frame result to base64-encoded JPEG string with optimized settings"""
    try:
        # Get the frame as numpy array, put to selfie mode
        # Couldn't seem to get the pipeline config for color format working
        frame = np.flip(frame_result.image.asarray('BGR'), 1)
        
        # Encode as JPEG with lower quality for speed
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]  # quality% (faster)
        success, buffer = cv2.imencode('.jpg', frame, encode_param)
        
        if success:
            # Convert to base64
            jpg_as_text = base64.b64encode(buffer).decode('utf-8')
            return jpg_as_text
        else:
            print("JPEG encoding failed")
            return None
    except Exception as e:
        print(f"Exception in frame_to_jpeg_base64: {e}")
        return None

# HTTP Endpoints. Optional for setup and debugging.

@app.route('/api/meta', methods=['GET'])
def get_meta():
    """Get current raw meta (JSON-safe) without server-side reformatting"""
    return jsonify({
        'timestamp': last_update_time,
        'meta': current_meta
    })

@app.route('/api/status', methods=['GET'])
def get_status():
    """Get API status"""
    return jsonify({
        'status': 'running',
        'last_update': last_update_time,
        'model': 'yolov8spose-yolov8n',
        'websocket_clients': {
            'total': len(connected_clients),
            # 'pose_subscribers': len(subscribed_poses),
            # 'video_subscribers': len(subscribed_video),
            'combined_subscribers': len(subscribed_combined)
        }
    })


# WebSocket event handlers - the main purpose of the server
@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    connected_clients.add(request.sid)
    emit('status', {'message': 'Connected to pose detection server'})
    print(f"Client {request.sid} connected. Total clients: {len(connected_clients)}")

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    connected_clients.discard(request.sid)
    subscribed_combined.discard(request.sid)
    print(f"Client {request.sid} disconnected. Total clients: {len(connected_clients)}")

@socketio.on('subscribe_combined')
def handle_subscribe_combined():
    """Handle combined data subscription"""
    subscribed_combined.add(request.sid)
    print(f"Client {request.sid} subscribed to combined updates")
    
    # Send current combined data immediately using update schema
    emit('combined_update', {
        'timestamp': last_update_time,
        'meta': current_meta,
        'frame': current_frame_jpeg,
        'format': 'jpeg_base64'
    })

@socketio.on('unsubscribe_combined')
def handle_unsubscribe_combined():
    """handle unsubscribe combined request"""
    subscribed_combined.discard(request.sid)
    print(f'client {request.sid} unsubscribed to combined updates')


def start_api_server():
    """Start the SocketIO API server in a separate thread"""
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)


def meta_to_json_safe(meta):
    """Convert SDK meta to a JSON-safe structure without reformatting.
    Keeps original task keys and attribute names, only converting arrays to lists.
    """
    out = {}
    try:
        if not meta:
            return out
        items = getattr(meta, 'items', lambda: [])()
        for task_name, task_meta in items:
            entry = {}
            for attr in ('keypoints', 'boxes', 'scores'):
                try:
                    val = getattr(task_meta, attr)
                except Exception:
                    val = None
                if val is None:
                    continue
                try:
                    if hasattr(val, 'tolist'):
                        entry[attr] = val.tolist()
                    else:
                        entry[attr] = list(val)
                except Exception:
                    # Fallback to repr if non-iterable
                    entry[attr] = repr(val)
            if entry:
                out[task_name] = entry
    except Exception as e:
        # Keep server resilient; client can handle partial data
        out['error'] = f"meta_to_json_safe failed: {e}"
    return out

# Standard Axelera preview which is not called unless explicitly uncommented from main
def pose_processing_worker(window, stream):
    """Worker function to view SDK output on native desktop"""
    global last_update_time
    
    window.options(0, title="Pose Detection API - Video Feed")
    
    for frame_result in stream:
        # Show the video frame with pose annotations
        window.show(frame_result.image, frame_result.meta, frame_result.stream_id)
        last_update_time = time.time()

# the main disconnect does this job, it's legacy from http mode but but can't hurt to keep to cover edge cases
def cleanup_disconnected_clients():
    """Clean up disconnected clients from subscriber sets"""
    global subscribed_combined, connected_clients
    subscribed_combined &= connected_clients

# application enters here for websocket/http service
def headless_processing_worker(stream):
    """Optimized processing with buffer management and rate limiting"""
    global current_meta, last_update_time, current_frame, current_frame_jpeg, subscribed_combined
    
    print("Starting WebSocket processing with buffer management...")
    frame_count = 0
    last_combined_send = 0
    
    for frame_result in stream:
        frame_count += 1
        current_time = time.time()

        # Capture raw meta in JSON-safe form (no server-side reformatting)
        current_meta = meta_to_json_safe(getattr(frame_result, 'meta', None))

        last_update_time = current_time
        need_combined = subscribed_combined and (current_time - last_combined_send) > 0.067

        # if need_video or 
        if need_combined:
            # Encode one fresh JPEG for this frame
            current_frame_jpeg = frame_to_jpeg_base64(frame_result, quality=15)

            if current_frame_jpeg:
                if need_combined and len(subscribed_combined) > 0: # helps stop wasting resource with no clients
                    socketio.emit('combined_update', {
                        'timestamp': last_update_time,
                        'meta': current_meta,
                        'frame': current_frame_jpeg,
                        'format': 'jpeg_base64'
                    })
                    last_combined_send = current_time

        # Debug and cleanup every 2 seconds
        if frame_count % 60 == 0:  # 60 frames at ~30fps = 2 seconds
            active_clients = len(connected_clients)
            jpeg_size = len(current_frame_jpeg) if current_frame_jpeg else 0
            tasks = list(current_meta.keys()) if isinstance(current_meta, dict) else []
            print(
                f"Frame {frame_count}: tasks={tasks} clients={active_clients}, "
                f"combined_subs={len(subscribed_combined)}, JPEG={jpeg_size//1024}KB"
            )

            # Clean up disconnected clients every 2 seconds
            cleanup_disconnected_clients()

def main():
    """Main function that starts both pose processing and API server"""
    global stream
    
    # Start the API server in a separate thread
    api_thread = threading.Thread(target=start_api_server, daemon=True)
    api_thread.start()
    print("API server started on http://0.0.0.0:5000")
    
    # Display available endpoints
    print("\nWebSocket-Only API - HTTP endpoints trimmed for simplicity")
    print("HTTP endpoints:")
    print("  GET /api/status            - API status")
    print("  GET /api/meta              - Current raw meta (JSON-safe)")
    
    print("\nWebSocket Events (Real-time, low-latency):")
    print("  connect                    - Connect to WebSocket")
    print("  subscribe_combined         - Get both poses and video (~15 FPS)")
    
    print("\nStarting video display window...")
    print("Close the window or press Ctrl+C to stop")
    
    try:

        # Start the GUI application with video display

        # with display.App(visible=True) as app:
        #     # Create a window for video display
        #     wnd = app.create_window("Pose Detection API - Debug View", (1280, 720))
            
        #     # Start pose processing thread that also handles GUI display
        #     app.start_thread(pose_processing_worker, (wnd, stream), name='PoseProcessingThread')
            
        #     # Run the GUI (this blocks until window is closed)
        #     app.run()

            
        headless_processing_worker(stream)
            
    except KeyboardInterrupt:
        print("\nShutting down...")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        stream.stop()
        print("Stream stopped")

if __name__ == "__main__":
    import time
    main()
