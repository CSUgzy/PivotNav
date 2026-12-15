"""Byte-bounded CPU observation prefetch in the rank's execution order."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from threading import Condition, Thread
from time import perf_counter

import torch

from qwen_vl.data.sft_index import open_frame


@dataclass
class ObservationBlock:
    tensors: dict
    read_seconds: float
    processor_seconds: float


def observation_bytes(block):
    return sum(tensor.numel() * tensor.element_size() for tensor in block.values()
               if isinstance(tensor, torch.Tensor))


def prepare_observation_block(serializer, read, start, end, readers=None):
    started = perf_counter()
    indices = range(start, end)
    images = list(readers.map(read, indices) if readers is not None else map(read, indices))
    loaded = perf_counter()
    tensors = serializer.encode_observations(images, start)
    return ObservationBlock(tensors, loaded - started, perf_counter() - loaded)


class ObservationPrefetch:
    """One producer and one consumer, with a shared pool for the producer's PNG reads."""

    def __init__(self, serializer, root, batch_size, frame_workers, budget_bytes, bytes_per_frame):
        self.serializer = serializer
        self.root = root
        self.batch_size = batch_size
        self.frame_workers = frame_workers
        self.budget_bytes = budget_bytes
        self.bytes_per_frame = bytes_per_frame
        self.available = Condition()
        self.requests = deque()
        self.ready = deque()
        self.reserved_bytes = 0
        self.peak_bytes = 0
        self.closed = False
        self.worker = Thread(target=self._produce, name="observation-prefetch")

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        with self.available:
            self.closed = True
            self.requests.clear()
            self.ready.clear()
            self.available.notify_all()
        self.worker.join()

    def fits(self, episode):
        return min(len(episode), self.batch_size) * self.bytes_per_frame <= self.budget_bytes

    def schedule(self, step, episodes):
        with self.available:
            for episode in episodes:
                if self.fits(episode):
                    self.requests.extend((step, episode, start, min(start + self.batch_size, len(episode)))
                                         for start in range(0, len(episode), self.batch_size))
            self.available.notify_all()

    def _produce(self):
        pool = ThreadPoolExecutor(max_workers=self.frame_workers) if self.frame_workers else nullcontext()
        with pool as readers:
            while True:
                with self.available:
                    self.available.wait_for(lambda: self.closed or bool(self.requests))
                    if self.closed:
                        return
                    step, episode, start, end = self.requests.popleft()
                    reservation = (end - start) * self.bytes_per_frame
                    self.available.wait_for(lambda: self.closed or
                                            self.reserved_bytes + reservation <= self.budget_bytes)
                    if self.closed:
                        return
                    self.reserved_bytes += reservation
                    self.peak_bytes = max(self.peak_bytes, self.reserved_bytes)

                def read(frame):
                    try:
                        return open_frame(self.root, episode, frame)
                    except Exception as exc:
                        exc.add_note(f"{episode.uid} frame {frame}")
                        raise

                try:
                    block = prepare_observation_block(self.serializer, read, start, end, readers)
                    actual = observation_bytes(block.tensors)
                    if actual > reservation:
                        raise ValueError(f"Processor returned {actual} bytes for a {reservation}-byte reservation")
                except Exception as exc:
                    exc.add_note(f"Prefetch step {step}, {episode.uid} frames {start}–{end - 1}")
                    with self.available:
                        self.reserved_bytes -= reservation
                        self.ready.append((step, episode.uid, start, exc, 0))
                        self.available.notify_all()
                    return

                with self.available:
                    if self.closed:
                        return
                    self.reserved_bytes += actual - reservation
                    self.ready.append((step, episode.uid, start, block, actual))
                    self.available.notify_all()
                del block

    def batches(self, step, episode):
        for start in range(0, len(episode), self.batch_size):
            with self.available:
                self.available.wait_for(lambda: self.closed or bool(self.ready))
                if self.closed:
                    raise RuntimeError("Observation prefetch closed before the episode was consumed")
                actual_step, uid, offset, result, size = self.ready.popleft()
            if (actual_step, uid, offset) != (step, episode.uid, start):
                raise RuntimeError(f"Out-of-order observations for step {step}, {episode.uid}, frame {start}")
            if isinstance(result, Exception):
                raise result
            try:
                yield result
            finally:
                del result
                with self.available:
                    self.reserved_bytes -= size
                    self.available.notify_all()
