"""Time a single local media request and sample host plus Metal worker memory on macOS."""

import argparse
import ctypes
import json
import os
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from pcc_llm import captions, ltx, ltx_audio, ltx_vae, media, qwen_image, qwen_vae
from pcc_llm.flash_stream import FlashDevice
from pcc_llm.muse_driver import flash_runner
from pcc_llm.safetensors import json_object


class Recorder:
    """Exclusive wall times. Peak physical footprint excludes unrelated processes."""

    def __init__(self, footprint):
        self.footprint = footprint
        self.workers = {}
        self.current = "other"
        self.times = {}
        self.peaks = {}

    def sample(self):
        pids = [os.getpid(), *tuple(self.workers)]
        stage = self.current
        size = sum(self.footprint(pid) for pid in pids)
        self.peaks[stage] = max(size, self.peaks.get(stage, 0))

    @contextmanager
    def record(self):
        stop = threading.Event()

        def monitor():
            while not stop.wait(.1):
                self.sample()

        original_init, original_close = FlashDevice.__init__, FlashDevice.close

        def init(device, *args, **kwargs):
            original_init(device, *args, **kwargs)
            self.workers[device.proc.pid] = device

        def close(device):
            try:
                self.sample()
                return original_close(device)
            finally:
                self.workers.pop(device.proc.pid, None)

        with ExitStack() as stack:
            stack.enter_context(patch.object(FlashDevice, "__init__", init))
            stack.enter_context(patch.object(FlashDevice, "close", close))
            for module, name, label in [
                (captions, "recognize", "speech"), (media, "_frames", "frames"),
                (media, "_answer", "answer"), (qwen_image, "generate", "image_setup"),
                (qwen_image, "conditioning", "image_text"),
                (qwen_image.Denoiser, "predict", "image_denoise"),
                (qwen_vae.Decoder, "decode", "image_vae"),
                (ltx, "generate", "video_setup"), (ltx, "project", "video_text"),
                (ltx.Denoiser, "sample", "video_denoise"),
                (ltx_vae.Decoder, "decode", "video_vae"),
                (ltx_audio.AudioDecoder, "decode", "audio_vae"),
                (ltx_vae, "encode_video", "mux"), (captions, "render", "subtitles"),
            ]:
                stack.enter_context(patch.object(module, name, self.timed(getattr(module, name), label)))
            thread = threading.Thread(target=monitor)
            thread.start()
            self.last = time.perf_counter()
            try:
                yield
            finally:
                self.switch("other")
                stop.set()
                thread.join()

    def switch(self, target):
        now = time.perf_counter()
        stage = self.current
        self.times[stage] = self.times.get(stage, 0.) + now-self.last
        self.last, self.current = now, target
        return stage

    def timed(self, fn, label):
        def call(*args, **kwargs):
            previous = self.switch(label)
            try:
                return fn(*args, **kwargs)
            finally:
                self.switch(previous)
        return call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    path = parser.parse_args().request.resolve(strict=True)
    body = json_object(path.read_bytes())
    if sys.platform != "darwin":
        parser.error("physical footprint measurement requires macOS")
    usage = ctypes.CDLL(None).proc_pid_rusage
    usage.argtypes = ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    usage.restype = ctypes.c_int

    def footprint(pid):
        # rusage_info_v0, 16-byte UUID followed by ten uint64_t counters.
        data = (ctypes.c_uint64 * 12)()
        return data[9] if usage(pid, 0, data) == 0 else 0

    if not footprint(os.getpid()):
        raise RuntimeError("cannot read host physical footprint")
    with flash_runner() as (_, driver):
        if driver["cache"] == "bypass":
            raise RuntimeError("use the installed PCC wheel with driver caching")
    recorder = Recorder(footprint)
    with recorder.record():
        outputs = media.run(body, base=path.parent)
    print(json.dumps(dict(driver=driver, seconds=sum(recorder.times.values()), stages=recorder.times,
                          footprint_bytes=recorder.peaks, outputs=outputs)))


if __name__ == "__main__":
    main()
