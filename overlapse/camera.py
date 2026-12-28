"""Live pictures from USB cameras, USB microscopes and HDMI capture cards (Linux, V4L2)."""
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

DEVICES = Path("/sys/class/video4linux")
LARGEST = 10000                 # asking for more than any camera has gives its largest picture
SMOOTH = 15                     # pictures per second needed to focus by eye
PATIENCE = 3                    # seconds without a picture that mean the camera is gone


@dataclass(frozen=True)
class Device:
    path: str
    name: str


def find_devices():
    """All cameras that are plugged in."""
    found = []
    for entry in DEVICES.glob("video*"):
        try:
            if (entry / "index").read_text().strip() != "0":
                continue                    # extra node of the same camera, without pictures
            name = (entry / "name").read_text().strip()
        except OSError:                     # unplugged meanwhile
            continue
        first, _, second = name.partition(": ")
        found.append(Device(f"/dev/{entry.name}", first if first == second else name))
    return sorted(found, key=lambda device: (len(device.path), device.path))


class Camera:
    """Reads one camera in the background and keeps only its newest picture."""

    def __init__(self, device, previous=None):
        """previous: camera to wait for before opening, since it may be the same device."""
        self.device = device
        self.newest = 0, None               # (count, BGR picture), replaced as a whole
        self.error = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(previous,), daemon=True)
        self._thread.start()

    def stop(self):
        """Ask it to stop, without waiting."""
        self._stop.set()

    def wait(self, seconds=None):
        self._thread.join(seconds)

    def _run(self, previous):
        if previous:
            previous.wait()
        if self._stop.is_set():
            return
        source = None
        try:
            source = _open(self.device.path)
            self._read(source)
        except (OSError, cv2.error) as error:
            self.error = str(error)
        finally:
            if source is not None:
                source.release()

    def _read(self, source):
        last = time.monotonic()
        while not self._stop.is_set():
            worked, picture = source.read()
            if worked:
                self.newest, last = (self.newest[0] + 1, picture), time.monotonic()
            elif time.monotonic() - last > PATIENCE or not os.path.exists(self.device.path):
                raise OSError("The camera stopped sending pictures. Check the cable, then press Refresh.")
            else:
                self._stop.wait(.05)


def _open(path):
    """Uncompressed pictures if the camera sends them fast enough, otherwise JPEG."""
    if not os.path.exists(path):
        raise OSError("The camera was unplugged. Plug it in, then press Refresh.")
    if not os.access(path, os.R_OK | os.W_OK):
        raise OSError(f"No permission to use {path}. Adding your user to the group “video” usually fixes that.")
    # If neither is fast enough, JPEG anyway. A few cameras know neither and send what they like.
    for code, slowest in (("YUYV", SMOOTH), ("MJPG", SMOOTH), ("MJPG", 0), (None, 0)):
        wanted = [] if code is None else [
            cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*code),
            cv2.CAP_PROP_FRAME_WIDTH, LARGEST, cv2.CAP_PROP_FRAME_HEIGHT, LARGEST]
        source = cv2.VideoCapture(path, cv2.CAP_V4L2, wanted)
        if source.isOpened() and source.get(cv2.CAP_PROP_FPS) >= slowest:
            return source
        source.release()
    raise OSError("Could not open the camera. Another program may be using it.")
