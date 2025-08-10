#!/usr/bin/env python
"""
Brobot API Test Client
Test all the API endpoints provided by the brobot_api.py server
"""

import requests
import time
import json
from urllib.request import urlopen
import cv2
import numpy as np
import base64

class BrobotAPIClient:
    def __init__(self, base_url="http://localhost:5000"):
        self.base_url = base_url
        
    def test_health(self):
        """Test health check endpoint"""
        try:
            response = requests.get(f"{self.base_url}/api/health")
            if response.status_code == 200:
                data = response.json()
                print("✅ Health Check:")
                print(f"   Status: {data['status']}")
                print(f"   Service: {data['service']}")
                print(f"   Model Loaded: {data['model_loaded']}")
                return True
            else:
                print(f"❌ Health Check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Health Check error: {e}")
            return False
    
    def test_status(self):
        """Test status endpoint"""
        try:
            response = requests.get(f"{self.base_url}/api/status")
            if response.status_code == 200:
                data = response.json()
                print("✅ Status:")
                print(f"   Status: {data['status']}")
                print(f"   Model: {data['model']}")
                print(f"   FPS: {data['fps']:.1f}")
                print(f"   Stream Active: {data['stream_active']}")
                return True
            else:
                print(f"❌ Status failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Status error: {e}")
            return False
    
    def test_poses(self):
        """Test poses endpoint"""
        try:
            response = requests.get(f"{self.base_url}/api/poses")
            if response.status_code == 200:
                data = response.json()
                print("✅ Poses:")
                print(f"   People detected: {data['pose_count']}")
                print(f"   FPS: {data['fps']:.1f}")
                print(f"   Model: {data['model']}")
                
                if data['poses']:
                    for pose in data['poses']:
                        visible_kpts = sum(1 for kpt in pose['keypoints'].values() 
                                         if kpt['visibility'] > 0.5)
                        print(f"   Person {pose['person_id']}: "
                              f"confidence {pose['confidence']:.2f}, "
                              f"{visible_kpts} visible keypoints")
                return True
            else:
                print(f"❌ Poses failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Poses error: {e}")
            return False
    
    def test_poses_summary(self):
        """Test poses summary endpoint"""
        try:
            response = requests.get(f"{self.base_url}/api/poses/summary")
            if response.status_code == 200:
                data = response.json()
                print("✅ Poses Summary:")
                print(f"   People detected: {data['people_detected']}")
                print(f"   Average confidence: {data['average_confidence']:.2f}")
                print(f"   Average visible keypoints: {data['visible_keypoints_avg']:.1f}")
                print(f"   Bounding boxes: {len(data['bounding_boxes'])}")
                return True
            else:
                print(f"❌ Poses Summary failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Poses Summary error: {e}")
            return False
    
    def test_keypoint_data(self, keypoint="nose"):
        """Test specific keypoint endpoint"""
        try:
            response = requests.get(f"{self.base_url}/api/poses/keypoint/{keypoint}")
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Keypoint '{keypoint}':")
                print(f"   Data points: {len(data['data'])}")
                for kpt_data in data['data']:
                    pos = kpt_data['position']
                    print(f"   Person {kpt_data['person_id']}: "
                          f"({pos['x']:.0f}, {pos['y']:.0f}) "
                          f"visibility: {kpt_data['visibility']:.2f}")
                return True
            else:
                print(f"❌ Keypoint '{keypoint}' failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Keypoint '{keypoint}' error: {e}")
            return False
    
    def test_config(self):
        """Test configuration endpoint"""
        try:
            response = requests.get(f"{self.base_url}/api/config")
            if response.status_code == 200:
                data = response.json()
                print("✅ Configuration:")
                print(f"   Model: {data['model']}")
                print(f"   Video source: {data['video_source']}")
                print(f"   Keypoint names: {len(data['keypoint_names'])}")
                print(f"   Skeleton connections: {len(data['skeleton_connections'])}")
                print(f"   Supported endpoints: {len(data['supported_endpoints'])}")
                return True
            else:
                print(f"❌ Configuration failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Configuration error: {e}")
            return False
    
    def test_current_frame(self):
        """Test current frame endpoint"""
        try:
            response = requests.get(f"{self.base_url}/api/video/frame")
            if response.status_code == 200:
                data = response.json()
                print("✅ Current Frame:")
                print(f"   Format: {data['format']}")
                print(f"   Pose count: {data['pose_count']}")
                print(f"   Image size: {len(data['image'])} characters (base64)")
                
                # Optionally save the frame
                try:
                    img_data = base64.b64decode(data['image'])
                    with open('test_frame.jpg', 'wb') as f:
                        f.write(img_data)
                    print("   Frame saved as 'test_frame.jpg'")
                except Exception as e:
                    print(f"   Could not save frame: {e}")
                
                return True
            else:
                print(f"❌ Current Frame failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Current Frame error: {e}")
            return False
    
    def test_control_endpoints(self):
        """Test start/stop control endpoints"""
        try:
            # Test stop
            response = requests.post(f"{self.base_url}/api/control/stop")
            if response.status_code == 200:
                print("✅ Stop control: Success")
            else:
                print(f"❌ Stop control failed: {response.status_code}")
                return False
            
            time.sleep(1)
            
            # Test start
            response = requests.post(f"{self.base_url}/api/control/start")
            if response.status_code == 200:
                print("✅ Start control: Success")
            else:
                print(f"❌ Start control failed: {response.status_code}")
                return False
                
            return True
        except Exception as e:
            print(f"❌ Control endpoints error: {e}")
            return False
    
    def view_video_stream(self, duration=10):
        """View the video stream for a specified duration"""
        print(f"📹 Viewing video stream for {duration} seconds...")
        print("Press 'q' to quit early")
        
        try:
            stream_url = f"{self.base_url}/api/video/feed"
            stream = urlopen(stream_url)
            bytes_data = bytes()
            
            cv2.namedWindow("Brobot Video Stream", cv2.WINDOW_AUTOSIZE)
            start_time = time.time()
            
            while time.time() - start_time < duration:
                bytes_data += stream.read(1024)
                a = bytes_data.find(b'\xff\xd8')  # Start of JPEG
                b = bytes_data.find(b'\xff\xd9')  # End of JPEG
                
                if a != -1 and b != -1:
                    jpg = bytes_data[a:b+2]
                    bytes_data = bytes_data[b+2:]
                    
                    # Decode and display frame
                    frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        cv2.imshow("Brobot Video Stream", frame)
                    
                    # Check for exit
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            
            cv2.destroyAllWindows()
            print("✅ Video stream test completed")
            return True
            
        except Exception as e:
            print(f"❌ Video stream error: {e}")
            return False
    
    def run_all_tests(self):
        """Run all API tests"""
        print("🤖 Starting Brobot API Tests")
        print("=" * 50)
        
        tests = [
            ("Health Check", self.test_health),
            ("Status", self.test_status),
            ("Configuration", self.test_config),
            ("Poses", self.test_poses),
            ("Poses Summary", self.test_poses_summary),
            ("Keypoint Data", lambda: self.test_keypoint_data("nose")),
            ("Current Frame", self.test_current_frame),
            ("Control Endpoints", self.test_control_endpoints),
        ]
        
        passed = 0
        total = len(tests)
        
        for test_name, test_func in tests:
            print(f"\n🧪 Testing {test_name}...")
            try:
                if test_func():
                    passed += 1
                time.sleep(0.5)  # Small delay between tests
            except Exception as e:
                print(f"❌ {test_name} failed with exception: {e}")
        
        print("\n" + "=" * 50)
        print(f"📊 Test Results: {passed}/{total} tests passed")
        
        if passed == total:
            print("🎉 All tests passed! API is working correctly.")
        else:
            print("⚠️  Some tests failed. Check the server logs.")
        
        return passed == total

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Brobot API Test Client')
    parser.add_argument('--url', default='http://localhost:5000', 
                       help='Base URL of the API server')
    parser.add_argument('--test', choices=['all', 'stream', 'quick'], 
                       default='all', help='Type of test to run')
    parser.add_argument('--duration', type=int, default=10,
                       help='Duration for video stream test (seconds)')
    
    args = parser.parse_args()
    
    client = BrobotAPIClient(args.url)
    
    if args.test == 'all':
        success = client.run_all_tests()
        if success:
            print(f"\n📹 Starting video stream test for {args.duration} seconds...")
            client.view_video_stream(args.duration)
    elif args.test == 'stream':
        print("Testing video stream only...")
        client.view_video_stream(args.duration)
    elif args.test == 'quick':
        print("Running quick tests...")
        client.test_health()
        client.test_status()
        client.test_poses()

if __name__ == "__main__":
    main()
