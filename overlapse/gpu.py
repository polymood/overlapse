"""OpenCL device handling. The same kernels run on a graphics card or, without one, on the processor (PoCL)."""
import os
import threading
from pathlib import Path

import numpy as np

os.environ.setdefault("PYOPENCL_COMPILER_OUTPUT", "0")
import pyopencl as cl  # noqa: E402

READ_COPY = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
MATCH_BATCH = 4096          # short jobs keep the desktop responsive


class Gpu:
    def __init__(self, device):
        self.device = device
        board_name = getattr(device, "board_name_amd", "") if "AMD" in device.platform.name else ""
        self.name = board_name or device.name
        self.is_gpu = bool(device.type & cl.device_type.GPU)
        self.context = cl.Context([device])
        self.queue = cl.CommandQueue(self.context)
        source = (Path(__file__).parent / "kernels.cl").read_text()
        self.program = cl.Program(self.context, source).build()
        self.lock = threading.RLock()      # kernels carry their arguments, so one user at a time
        self._kernels = {}

    # ---- running and moving data
    def run(self, name, size, *args, offset=None):
        with self.lock:
            if name not in self._kernels:
                self._kernels[name] = cl.Kernel(self.program, name)
            return self._kernels[name](self.queue, size, None, *args, global_offset=offset)

    def upload(self, array):
        return cl.Buffer(self.context, READ_COPY, hostbuf=np.ascontiguousarray(array))

    def empty(self, byte_count):
        return cl.Buffer(self.context, cl.mem_flags.READ_WRITE, max(int(byte_count), 16))

    def zeros(self, byte_count):
        buffer = self.empty(byte_count)
        cl.enqueue_fill_buffer(self.queue, buffer, np.zeros(1, np.uint8), 0, max(int(byte_count), 16))
        return buffer

    def download(self, buffer, shape, dtype):
        out = np.empty(shape, dtype)
        cl.enqueue_copy(self.queue, out, buffer)
        return out

    def colour_image(self, bgra):
        return self._image(bgra, cl.channel_order.RGBA, cl.channel_type.UNORM_INT8)

    def weighted_image(self, texture, weight):
        """Two-channel image for `correlate`."""
        both = np.dstack([texture, weight]).astype(np.float32)
        return self._image(both, cl.channel_order.RG, cl.channel_type.FLOAT)

    def _image(self, array, channels, kind):
        return cl.create_image(self.context, READ_COPY, cl.ImageFormat(channels, kind),
                               shape=array.shape[1::-1], hostbuf=array)

    # ---- jobs with their own arithmetic around the kernel
    def match(self, descriptors, others):
        """Best partner in `others` for every descriptor: (index, cosine, runner-up cosine)."""
        count = len(descriptors)
        if count == 0 or len(others) < 2:
            return np.zeros(count, int), np.zeros(count), np.ones(count)
        with self.lock:
            query, train = self.upload(descriptors), self.upload(others)
            best, scores = self.empty(4 * count), self.empty(8 * count)
            for start in range(0, count, MATCH_BATCH):
                self.run("match_descriptors", (min(MATCH_BATCH, count - start),),
                         query, train, np.int32(len(others)), best, scores, offset=(start,))
                self.queue.flush()
            best, scores = self.download(best, count, np.int32), self.download(scores, (count, 2), np.float32)
        scores /= 255.0 ** 2
        return best, scores[:, 0], scores[:, 1]

    def correlate(self, first, second, homographies, step=1.5):
        """Weighted correlation of `second` with `first` moved by each homography.
        Tries small offsets around each and returns (best score, weight both images share there)."""
        rows, trials = second.height, len(homographies)
        inverse = np.array([np.linalg.inv(H) for H in homographies], np.float32).reshape(trials, 9)
        with self.lock:
            out = self.empty(trials * 9 * rows * 32)
            self.run("correlate_rows", (rows, 9, trials), first, second, self.upload(inverse), np.float32(step), out)
            sums = self.download(out, (trials, 9, rows, 8), np.float32)
        sums = sums.astype(np.float64).sum(2)
        weight = np.maximum(sums[..., 0], 1e-6)
        mean_a, mean_b, square_a, square_b, product = (sums[..., k] / weight for k in range(1, 6))
        variance = (square_a - mean_a ** 2) * (square_b - mean_b ** 2)
        score = (product - mean_a * mean_b) / np.sqrt(np.maximum(variance, 1e-9))
        best = score.argmax(1)
        each = np.arange(trials)
        return score[each, best], sums[each, best, 0]


skipped_devices = []        # (name, reason) of devices that were listed but did not work; shown in the window
_default = None


def default_gpu():
    """Fastest usable device. Tries each in turn, because a broken driver can still list a card."""
    global _default
    if _default is None:
        for device in _devices_fastest_first():
            try:
                _default = Gpu(device)
                break
            except cl.Error as error:
                skipped_devices.append((device.name, str(error)))
        else:
            raise RuntimeError(f"No working OpenCL device found ({skipped_devices or 'none installed'}).")
    return _default


def _devices_fastest_first():
    devices = []
    for platform in cl.get_platforms():
        try:
            devices += [d for d in platform.get_devices() if d.image_support and d.available]
        except cl.Error:
            pass
    return sorted(devices, key=lambda d: (not d.type & cl.device_type.GPU, -d.max_compute_units * d.max_clock_frequency))
