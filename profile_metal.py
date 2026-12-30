"""Profile a prepared Hati peak search with Apple Metal stage counters.

Run from a checkout on Apple silicon, for example
    python profile_metal.py cutout --cube visit.npz --trials 256 --batch 128
    python profile_metal.py ccd --trials 12

Times are milliseconds per complete search. Wall timing runs separately so
resolving the counters in Python cannot inflate it. Encoder and command buffer
times can differ because the latter also cover gaps and scheduling.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import Metal
import numpy as np

from benchmark import workload
from hati import MetalStack


class TimedQueue:
    """Instrument one synchronous DeviceStack without changing its hot path."""

    def __init__(self, gpu):
        self.queue = gpu.queue
        device = gpu.device
        if not device.supportsCounterSampling_(
            Metal.MTLCounterSamplingPointAtStageBoundary
        ):
            raise RuntimeError("This GPU does not expose Metal stage boundary counters")
        counters = next(
            (c for c in device.counterSets() if c.name() == "timestamp"), None
        )
        if counters is None:
            raise RuntimeError("This GPU has no timestamp counter")
        desc = Metal.MTLCounterSampleBufferDescriptor.new()
        desc.setCounterSet_(counters)
        desc.setStorageMode_(Metal.MTLStorageModeShared)
        desc.setSampleCount_(8)
        self.samples, error = device.newCounterSampleBufferWithDescriptor_error_(
            desc, None
        )
        if error is not None:
            raise RuntimeError(str(error))
        self.passes = []
        for i in range(4):
            stage = Metal.MTLComputePassDescriptor.new()
            slot = stage.sampleBufferAttachments().objectAtIndexedSubscript_(0)
            slot.setSampleBuffer_(self.samples)
            slot.setStartOfEncoderSampleIndex_(2 * i)
            slot.setEndOfEncoderSampleIndex_(2 * i + 1)
            self.passes.append(stage)
        self.rows = []

    def commandBuffer(self):
        self.cmd = self.queue.commandBuffer()
        self.index = 0
        return self

    def computeCommandEncoder(self):
        stage = self.passes[self.index]
        self.index += 1
        return self.cmd.computeCommandEncoderWithDescriptor_(stage)

    def commit(self):
        self.cmd.commit()

    def error(self):
        return self.cmd.error()

    def waitUntilCompleted(self):
        self.cmd.waitUntilCompleted()
        if self.cmd.error() is not None:
            raise RuntimeError(str(self.cmd.error()))
        data = self.samples.resolveCounterRange_((0, 8))
        ticks = np.frombuffer(data, np.uint64).reshape(4, 2)
        if self.index != 4 or (ticks[:, 1] < ticks[:, 0]).any() or (ticks == 0).any():
            raise RuntimeError("Invalid Metal stage timestamps")
        gpu_ms = (self.cmd.GPUEndTime() - self.cmd.GPUStartTime()) * 1000
        self.rows.append([gpu_ms, *((ticks[:, 1] - ticks[:, 0]) / 1e6)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["cutout", "ccd"])
    parser.add_argument("--cube", type=Path)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--interpolation", choices=["nearest", "bilinear"], default="bilinear"
    )
    args = parser.parse_args()
    cube, paths, batch, border = workload(args.case, args.cube)
    if args.trials is not None and not 1 <= args.trials <= len(paths):
        parser.error(f"--trials must be in [1, {len(paths)}]")
    if args.repeats < 1 or (args.batch is not None and args.batch < 1):
        parser.error("Batch size and repeat count must be positive")
    paths = paths[: args.trials]
    engine = MetalStack(
        cube,
        backend="metal",
        interpolation=args.interpolation,
        batch=args.batch or batch,
    )
    expected = engine.peaks(paths, border=border)
    wall = []
    for _ in range(args.repeats):
        start = perf_counter()
        result = engine.peaks(paths, border=border)
        wall.append((perf_counter() - start) * 1000)
        np.testing.assert_array_equal(result, expected)

    gpu = engine._gpu
    trace = TimedQueue(gpu)
    gpu.queue = trace
    totals = []
    try:
        for _ in range(args.repeats):
            trace.rows.clear()
            np.testing.assert_array_equal(engine.peaks(paths, border=border), expected)
            totals.append(np.sum(trace.rows, axis=0))
    finally:
        gpu.queue = trace.queue
    labels = ["command_buffers", "sample", "vertical", "horizontal", "peak"]
    print(
        json.dumps(
            {
                "gpu": gpu.device.name(),
                "shape": cube.shape,
                "paths": len(paths),
                "border": border,
                "batch": engine.batch,
                "interpolation": args.interpolation,
                "repeats": args.repeats,
                "wall_ms": median(wall),
                "gpu_ms": dict(
                    zip(labels, np.median(totals, axis=0).tolist(), strict=True)
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
