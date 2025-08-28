## ToDo
- ~~script for detection of metis and axrefresh on start~~
- ~~ move cv2 functions to voyager~~
- ~~test performance using raw numpy array not compressed jpg~~
- when refreshing frontend it causes errors in logs
- reorg folders so the .yaml is visible

# Running the Brobot project
This project is current tested for 1-1 only - multiple clients are not optimised well becuase there is no specific acknowedgement of recipt, and encoding happens for every client.

## Pre-requisites
1. Install the Voyager-SDK from the [Axelera Docs](https://github.com/axelera-ai-hub/voyager-sdk/blob/release/v1.4/docs/tutorials/install.md)

2. place this file from the **models** folder into **voyager-sdk/customers** or any other valid location in the enviroment. Alternatively you can put somewhere else and provide the absolute path in the application file.

3. USB Camera is plugged in and visible on video:20 

You can check with
`v412-ctl --list-devices`

it should return this:
```
HD Pro Webcam C920 (usb-xhci-hcd.6.auto-1):
    /dev/video20   
    /dev/video21
    /dev/media2
```

4. Know the IP Address so you can point your frontend to this app
`ip a | grep eth0 | grep inet`

## Backend
The filestructure was tested as follows. The Voyager SDK can be installed elsewhere but you need to adjust the commands to suit:
>home/voyager-sdk
>home/pioneer10-brobot-bnd

Get the enviroment setup (axrefresh should be optional, but was always neccessary on my system)
`cd /home/aetina/voyager-sdk && source venv/bin/activate && axdevice --refresh`

Run the app, best to do it from the voyager-sdk folder
`../pioneer10-brobot-bnd/ll-application-advanced-api-ws.py`

The first build of the large model used took 1 hour on the Aetina evaluation kit.

Success would look like the flask server running.

You can open the simple websocket test from the **tests** folder, this should work fine on Google Chrome.

## Frontend
### Websocket
Subscribe with Socket.io for combined results, that would be frames + meta
`socket.emit('subscribe_combined');`

Then apply listeners as you see fit for your application

### HTTP
HTTP is present for simple debugging of the server

- GET /api/status — API status and subscriber counts
- GET /api/meta — Latest raw meta (JSON-safe)