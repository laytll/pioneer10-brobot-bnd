#!/usr/bin/env python
"""
Simple test to check if Axelera SDK and Flask work together
"""

print("🔍 Testing imports...")

try:
    from axelera.app import config, display
    from axelera.app.stream import create_inference_stream
    print("✅ Axelera SDK imports successful")
except Exception as e:
    print(f"❌ Axelera SDK import failed: {e}")
    exit(1)

try:
    from flask import Flask
    print("✅ Flask import successful")
except Exception as e:
    print(f"❌ Flask import failed: {e}")
    exit(1)

try:
    from flask_cors import CORS
    print("✅ Flask-CORS import successful")
except Exception as e:
    print(f"❌ Flask-CORS import failed: {e}")
    exit(1)

print("🚀 Creating simple Flask app...")

app = Flask(__name__)
CORS(app)

@app.route('/test')
def test():
    return {"status": "working", "message": "Brobot API test successful"}

print("📡 Testing Axelera stream creation...")

try:
    # Try to create a simple stream
    stream = create_inference_stream(
        network="yolov8n-pose",  # Use smaller model for testing
        sources=[0],  # Webcam
    )
    print("✅ Stream created successfully")
    stream.stop()
except Exception as e:
    print(f"❌ Stream creation failed: {e}")

print("🎯 Starting test Flask server on port 5001...")

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5001, debug=True)
