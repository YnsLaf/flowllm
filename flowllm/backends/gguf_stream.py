"""Stream a GGUF that is larger than memory ahead of llama.cpp's own reads.

llama.cpp maps the file and lets the OS fault pages in when a tensor is
touched. For a file larger than free memory every token faults most of the
file back in, in 16 KB pages. On the M5 that measured about 0.8 GB/s for a
19.85 GB 32B model, while the same SSD reads 7 GB/s in large sequential
requests.

The streamer reads the transformer blocks front to back in 32 MB requests
on a background thread, over and over. The data lands in the OS page cache,
which is the same memory llama.cpp's mapping reads from, so its compute
finds the pages already there. Nothing is copied into llama.cpp and no
llama.cpp internals are touched.
"""

from __future__ import annotations

import contextlib
import os
import threading
from pathlib import Path

from .gguf_layout import read_layout

CHUNK = 32 * 1024 * 1024


class GgufStreamer:
    """Read the block region of one GGUF in a loop until stopped."""

    def __init__(self, path: str | Path, chunk: int = CHUNK):
        layout = read_layout(path)
        blocks = layout.blocks()
        if not blocks:
            raise ValueError(f"{path} has no transformer blocks to stream")
        self.path = Path(path)
        # The token embedding comes first in the file, but a step only reads
        # the rows of the tokens it sees, so streaming it would be wasted I/O.
        self.first_byte = min(block.start for block in blocks)
        self.end_byte = layout.file_size
        self.chunk = int(chunk)
        self.bytes_read = 0
        self.passes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "GgufStreamer":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="flowllm-gguf-stream", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=5)
        self._thread = None

    def _run(self) -> None:
        fd = os.open(self.path, os.O_RDONLY)
        buffer = memoryview(bytearray(self.chunk))
        try:
            while not self._stop.is_set():
                offset = self.first_byte
                while offset < self.end_byte and not self._stop.is_set():
                    size = min(self.chunk, self.end_byte - offset)
                    got = os.preadv(fd, [buffer[:size]], offset)
                    if got <= 0:
                        break
                    self.bytes_read += got
                    offset += got
                self.passes += 1
        finally:
            os.close(fd)


_PARAMS_LOCK = threading.Lock()


@contextlib.contextmanager
def no_weight_repack():
    """Build a llama.cpp model without the CPU backend's repacked copy.

    The CPU backend repacks quantized weights into anonymous memory for its
    ARM kernels. For a 20 GB file that is 20 GB of anonymous pages, which
    macOS can only swap: in the first 32B run, swap grew by 3 GB in 20
    seconds. With the extra buffer types off, the weights stay file-backed
    mmap pages that the OS can drop and read again.

    ``llama_cpp.Llama`` takes no argument for this, so the default-params
    function it calls is swapped for the duration of the constructor.
    """
    import llama_cpp.llama_cpp as native

    with _PARAMS_LOCK:
        original = native.llama_model_default_params

        def params():
            value = original()
            value.use_extra_bufts = False
            return value

        native.llama_model_default_params = params
        try:
            yield
        finally:
            native.llama_model_default_params = original
