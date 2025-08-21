#!/usr/bin/env python3
"""
Quick inspector for Axelera SDK frame_result iterator.

It prints the raw Python object structure (repr/types/shapes) of
frame_result.meta as produced by the SDK, without converting to JSON
or importing NumPy. This helps you see the SDK's native data layout.
"""

import argparse
import json
import time
from typing import Any

from axelera.app.stream import create_inference_stream


def short_repr(obj: Any, limit: int = 200) -> str:
    """Truncate repr to keep logs readable."""
    try:
        r = repr(obj)
    except Exception as e:
        r = f"<repr error: {e}>"
    return r if len(r) <= limit else r[:limit] + "…"


def image_shape(frame_result) -> str:
    """Best-effort image shape string without heavy processing."""
    try:
        # Prefer explicit format; fall back gracefully
        try:
            arr = frame_result.image.asarray('BGR')
        except Exception:
            arr = frame_result.image.asarray()
        try:
            return str(tuple(arr.shape))
        except Exception:
            return short_repr(arr)
    except Exception:
        return "unknown"

def inspect_meta(frame_result) -> None:
    """Print raw meta structure: mapping keys, types, shapes and brief reprs."""
    try:
        meta = getattr(frame_result, 'meta', None)
        print(f"meta type={type(meta).__name__} :: {short_repr(meta)}")
        if not meta:
            return

        # If meta is mapping-like, iterate items
        try:
            items = meta.items()
        except Exception:
            items = []

        for task_name, task_meta in items:
            print(f"  task={task_name!r} type={type(task_meta).__name__} :: {short_repr(task_meta)}")
            for attr in ("keypoints", "boxes", "scores"):
                try:
                    val = getattr(task_meta, attr)
                except Exception:
                    val = None
                tname = type(val).__name__
                # Best-effort shape/len without importing numpy
                try:
                    shp = getattr(val, 'shape', None)
                except Exception:
                    shp = None
                try:
                    ln = len(val)  # may raise
                except Exception:
                    ln = None
                print(f"    - {attr}: type={tname} shape={shp} len={ln} sample={short_repr(val)}")
    except Exception as e:
        print(f"❌ inspect_meta error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Inspect raw frame_result meta (no NumPy, no JSON)")
    parser.add_argument("--network", default="yolov8spose-yolov8n", help="Network name")
    parser.add_argument("--source", default="usb:20", help="Input source (e.g., usb:20, file:path, rtsp:url)")
    parser.add_argument("--max-frames", type=int, default=10, help="Number of frames to inspect (0 = infinite)")
    parser.add_argument("--dump-first", default="", help="Optional path to dump first frame's meta repr to a file")
    parser.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds between frames (throttle output)")

    args = parser.parse_args()

    print("Creating inference stream…")
    stream = create_inference_stream(network=args.network, sources=[args.source])

    count = 0
    dumped = False
    start = time.time()
    try:
        for frame_result in stream:
            count += 1
            now = time.time()

            ishape = image_shape(frame_result)
            print(f"[#{count} t+{now-start:.2f}s] image={ishape}")

            inspect_meta(frame_result)

            if args.dump_first and not dumped:
                try:
                    with open(args.dump_first, "w", encoding="utf-8") as f:
                        # Save a plain-text repr of the meta
                        meta = getattr(frame_result, 'meta', None)
                        f.write(repr(meta))
                    print(f"Saved first meta repr to {args.dump_first}")
                    dumped = True
                except Exception as e:
                    print(f"❌ dump_first failed: {e}")

            if args.sleep > 0:
                time.sleep(args.sleep)

            if args.max_frames > 0 and count >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        try:
            stream.stop()
        except Exception:
            pass
        print("Stream closed")


if __name__ == "__main__":
    main()
