## The basics
summary of this thread
https://community.axelera.ai/project-challenge-recognize-react-27/see-and-hear-pioneer10-project-230

to get started, try
	./inference.py yolov5s-v7-coco media/traffic1_1080p.mp4

First download will take a while. If it works, move on.

Ensure the USB webcam is detected with 
	v412-ctl --list-devices

it should return this:

	HD Pro Webcam C920 (usb-xhci-hcd.6.auto-1):
		/dev/video20
		/dev/video21
		/dev/media2

The subsequent command to get video going is

	./inference.py yolov5s-v7-coco usb:20

Seems more reliable to use python3 to run code instead of relying on bash

	python3 inference.py yolov5s-v7-coco usb:20


## Moving on from the basics
valid model name strings found in:
/home/aetina/voyager-sdk/ax_models/zoo/yolo/keypoint_detection
