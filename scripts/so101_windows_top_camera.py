"""Send the Windows DirectShow camera to LeRobot's local ZMQ camera."""

import argparse
import base64
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time


FRAME_LENGTH = struct.Struct("!I")
WIDTH, HEIGHT, FPS = 640, 480, 30
TOP_CAMERA_VID, TOP_CAMERA_PID = 0x32E6, 0x9228


def stop_publisher(_signal, _frame):
    raise KeyboardInterrupt


def find_top_camera_index(backend):
    from cv2_enumerate_cameras import enumerate_cameras

    matches = [
        camera for camera in enumerate_cameras(backend)
        if (camera.vid, camera.pid) == (TOP_CAMERA_VID, TOP_CAMERA_PID)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one Windows DirectShow camera 32e6:9228, found {len(matches)}. "
            "Check that the environment camera is connected to Windows."
        )
    camera = matches[0]
    print(f"Selected {camera.name} (32e6:9228), DirectShow index {camera.index}", file=sys.stderr)
    return camera.index


def capture_on_windows(index):
    import cv2

    if index is None:
        index = find_top_camera_index(cv2.CAP_DSHOW)
    while True:
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if not camera.isOpened():
                print(
                    f"Cannot open Windows DirectShow camera {index}; retrying",
                    file=sys.stderr, flush=True,
                )
            else:
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
                camera.set(cv2.CAP_PROP_FPS, FPS)
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                print(
                    f"Windows DirectShow camera {index} reports {camera.get(cv2.CAP_PROP_FPS):g} FPS",
                    file=sys.stderr, flush=True,
                )
                while True:
                    ok, frame = camera.read()
                    if not ok:
                        print(
                            "Windows camera read failed; reopening",
                            file=sys.stderr, flush=True,
                        )
                        break
                    if frame.shape[:2] != (HEIGHT, WIDTH):
                        print(
                            f"Expected {WIDTH}x{HEIGHT}, received {frame.shape[1]}x{frame.shape[0]}; reopening",
                            file=sys.stderr, flush=True,
                        )
                        break
                    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if not ok:
                        print("Could not encode frame; reopening", file=sys.stderr, flush=True)
                        break
                    sys.stdout.buffer.write(FRAME_LENGTH.pack(jpeg.nbytes))
                    sys.stdout.buffer.write(jpeg)
                    sys.stdout.buffer.flush()
        except BrokenPipeError:
            return
        finally:
            camera.release()
        time.sleep(1.0)


def publish_on_wsl(windows_python, index, port):
    import zmq

    script = subprocess.check_output(["wslpath", "-w", str(Path(__file__).resolve())], text=True).strip()
    capture_command = [windows_python, "-u", script]
    if index is not None:
        capture_command.extend(["--index", str(index)])
    with zmq.Context() as context, context.socket(zmq.PUB) as publisher:
        publisher.setsockopt(zmq.SNDHWM, 2)
        publisher.setsockopt(zmq.LINGER, 0)
        publisher.bind(f"tcp://127.0.0.1:{port}")
        with subprocess.Popen(capture_command, stdout=subprocess.PIPE) as reader:
            try:
                print(f"Publishing camera 'top' at 127.0.0.1:{port}", flush=True)
                while True:
                    header = reader.stdout.read(FRAME_LENGTH.size)
                    if len(header) != FRAME_LENGTH.size:
                        raise RuntimeError("Windows camera process stopped")
                    size = FRAME_LENGTH.unpack(header)[0]
                    if not 0 < size <= WIDTH * HEIGHT * 3:
                        raise RuntimeError(f"Invalid JPEG length: {size}")
                    jpeg = reader.stdout.read(size)
                    if len(jpeg) != size:
                        raise RuntimeError("Incomplete JPEG from Windows camera")
                    publisher.send_json({
                        "timestamps": {"top": time.time()},
                        "images": {"top": base64.b64encode(jpeg).decode("ascii")},
                    })
            finally:
                if reader.poll() is None:
                    reader.terminate()
                    try:
                        reader.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        reader.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, help="Override automatic selection of USB camera 32e6:9228")
    parser.add_argument("--port", type=int, default=5555, help="Local WSL ZMQ port")
    parser.add_argument("--windows-python", default="/mnt/d/python/python.exe")
    args = parser.parse_args()
    try:
        if os.name == "nt":
            capture_on_windows(args.index)
        else:
            signal.signal(signal.SIGTERM, stop_publisher)
            publish_on_wsl(args.windows_python, args.index, args.port)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
