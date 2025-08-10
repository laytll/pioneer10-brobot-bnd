#!/usr/bin/env python
"""
Simple test client for the Brobot Pose API
"""

import requests
import time
import json

def test_api(base_url="http://localhost:5000"):
    """Test the main API endpoints"""
    
    print("🤖 Testing Brobot Pose API")
    print("=" * 40)
    
    # Test health check
    try:
        response = requests.get(f"{base_url}/api/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✅ Health Check:")
            print(f"   Status: {data['status']}")
            print(f"   Service: {data['service']}")
            print(f"   Model Loaded: {data['model_loaded']}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False
    
    # Test status
    try:
        response = requests.get(f"{base_url}/api/status", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("\n✅ Status:")
            print(f"   Status: {data['status']}")
            print(f"   Model: {data['model']}")
            print(f"   FPS: {data['fps']:.1f}")
            print(f"   Stream Active: {data['stream_active']}")
        else:
            print(f"❌ Status failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Status error: {e}")
    
    # Test poses
    try:
        response = requests.get(f"{base_url}/api/poses", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("\n✅ Poses:")
            print(f"   People detected: {data['pose_count']}")
            print(f"   FPS: {data['fps']:.1f}")
            
            if data['poses']:
                for pose in data['poses']:
                    visible_kpts = sum(1 for kpt in pose['keypoints'].values() 
                                     if kpt['visibility'] > 0.5)
                    print(f"   Person {pose['person_id']}: "
                          f"confidence {pose['confidence']:.2f}, "
                          f"{visible_kpts} visible keypoints")
            else:
                print("   No people detected")
        else:
            print(f"❌ Poses failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Poses error: {e}")
    
    # Test summary
    try:
        response = requests.get(f"{base_url}/api/poses/summary", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("\n✅ Poses Summary:")
            print(f"   People: {data['people_detected']}")
            print(f"   Avg confidence: {data['average_confidence']:.2f}")
            print(f"   Avg visible keypoints: {data['visible_keypoints_avg']:.1f}")
        else:
            print(f"❌ Summary failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Summary error: {e}")
    
    print("\n🌐 Available endpoints:")
    print(f"   Video feed: {base_url}/api/video/feed")
    print(f"   Current frame: {base_url}/api/video/frame")
    print(f"   All poses: {base_url}/api/poses")
    print(f"   Summary: {base_url}/api/poses/summary")
    
    return True

if __name__ == "__main__":
    import sys
    
    url = "http://localhost:5000"
    if len(sys.argv) > 1:
        url = sys.argv[1]
    
    print(f"Testing API at: {url}")
    test_api(url)
