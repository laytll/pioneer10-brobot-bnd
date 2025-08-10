#!/usr/bin/env python
from axelera.app import config, display
from axelera.app.stream import create_inference_stream

stream = create_inference_stream(
        network="yolov8spose-yolov8n",
    sources=[
        # str(config.env.framework / "media/dancing.mp4"),
        "usb:20",
    ],
)


def main(window, stream):
    window.options(0, title="YoloPose TEST")
    # VEHICLE = ('car', 'truck', 'motorcycle')
    # center = lambda box: ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
    for frame_result in stream:
        window.show(frame_result.image, frame_result.meta, frame_result.stream_id)
        # for veh in frame_result.pedestrian_and_vehicle_tracker:
        #     print(
        #         f"{veh.label.name} {veh.track_id}: {center(veh.history[0])} → {center(veh.history[-1])} @ stream {frame_result.stream_id}"
        #     )


with display.App(visible=True) as app:
    wnd = app.create_window("Business logic demo", (900, 600))
    app.start_thread(main, (wnd, stream), name='InferenceThread')
    app.run()
stream.stop()
