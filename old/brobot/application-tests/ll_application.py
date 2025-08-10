#!/usr/bin/env python
from axelera.app import config, display
from axelera.app.stream import create_inference_stream

stream = create_inference_stream(
    network="yolov5m-v7-coco",
    sources=[
        str(config.env.framework / "media/traffic1_1080p.mp4"),
        str(config.env.framework / "media/traffic2_1080p.mp4"),
    ],
)


def main(window, stream):
    window.options(0, title="Traffic 1")
    window.options(1, title="Traffic 2")
    VEHICLE = ('car', 'truck', 'motorcycle')
    center = lambda box: ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
    
    for frame_result in stream:
        window.show(frame_result.image, frame_result.meta, frame_result.stream_id)
        
        # Debug: Print available attributes
        print(f"Available attributes: {[attr for attr in dir(frame_result) if not attr.startswith('_')]}")
        
        # Try different ways to access detections
        try:
            # Check if there are detections directly
            if hasattr(frame_result, 'detections'):
                detections = frame_result.detections
                print(f"Found {len(detections)} detections")
                for i, detection in enumerate(detections):
                    if hasattr(detection, 'label') and detection.label in VEHICLE:
                        if hasattr(detection, 'box'):
                            box = detection.box
                            print(f"{detection.label} {i}: center at {center(box)} @ stream {frame_result.stream_id}")
            
            # Check if there's a meta attribute with tracking info
            elif hasattr(frame_result, 'meta'):
                meta = frame_result.meta
                print(f"Meta type: {type(meta)}")
                print(f"Meta attributes: {[attr for attr in dir(meta) if not attr.startswith('_')]}")
                
                # Look for tracking or detection data in meta
                for attr_name in dir(meta):
                    if 'track' in attr_name.lower() or 'detect' in attr_name.lower():
                        attr_value = getattr(meta, attr_name)
                        print(f"Found tracking/detection attribute: {attr_name} = {attr_value}")
            
            # Check if there are any other tracking-related attributes
            else:
                tracking_attrs = [attr for attr in dir(frame_result) if 'track' in attr.lower()]
                detection_attrs = [attr for attr in dir(frame_result) if 'detect' in attr.lower()]
                print(f"Tracking attributes: {tracking_attrs}")
                print(f"Detection attributes: {detection_attrs}")
                
        except Exception as e:
            print(f"Error accessing frame data: {e}")
            continue


with display.App(visible=True) as app:
    wnd = app.create_window("Business logic demo", (900, 600))
    app.start_thread(main, (wnd, stream), name='InferenceThread')
    app.run()
stream.stop()