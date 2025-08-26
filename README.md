## ToDo
- ~~script for detection of metis and axrefresh on start~~
- ~~ move cv2 functions to voyager~~
- ~~test performance using raw numpy array not compressed jpg~~
- when refreshing frontend it causes errors in logs

# Running the Brobot project
This project is current suitable for 1-1 only - multiple clients are not handled well becuase there is no specific acknowedgement of recipt, the server just pumps frames out at the rate limit

## Backend
The filestructure would be as follows:
>home/voyager-sdk
>	/pioneer10-brobot-bnd

Get the enviroment setup (axrefresh should be optional, but was always neccessary on my system)
`cd /home/aetina/voyager-sdk && source venv/bin/activate && axdevice --refresh`

Run the app
`../pioneer10-brobot-bnd/ll-application-advanced-api-ws.py`

Success would look like the flask server running

## Frontend
### Websocket
Subscribe with Socket.io for combined results, that would be frames + meta
`socket.emit('subscribe_combined');`

Then apply listeners as you see fit for your application

### HTTP
HTTP is present for simple debugging of the server

- GET /api/status — API status and subscriber counts
- GET /api/meta — Latest raw meta (JSON-safe)

# Working Notes
## The basics
summary of this thread
https://community.axelera.ai/project-challenge-recognize-react-27/see-and-hear-pioneer10-project-230

to get started, try
	./inference.py yolov5s-v7-coco media/traffic1_1080p.mp4

First download will take a while. If it works, move on.

Ensure the USB webcam is detected with:
	v412-ctl --list-devices

it should return this:

	HD Pro Webcam C920 (usb-xhci-hcd.6.auto-1):
		/dev/video20
		/dev/video21
		/dev/media2

The subsequent command to get video going is:

	./inference.py yolov5s-v7-coco usb:20




## Moving on from the basics
When using `create_inference_stream()`, the _network_ arguments' valid strings are found in:

	/home/aetina/voyager-sdk/ax_models/zoo/yolo/keypoint_detection/

## What was changed from the standard dev kit
- WiFi was added
- Keyboard locale was changed in OS GUI
- SD card was added to try and alleviate eMMC from swap [Guide by Saad](https://github.com/laytll/axelera/blob/main/board_preparation/AetinaRK3588_MetisM2_setup.md#set-up-sd-card-to-extend-storage-and-swap-file)


## Troubleshooting
### Venv
Seems better to activate the venv from ~/voyager-sdk/

### metis is not detected when running an example
`axdevice --refresh`

### Python code just will not run
Can be more reliable to use python3 to run code instead of relying on bash (_./_):

	python3 inference.py yolov5s-v7-coco usb:20