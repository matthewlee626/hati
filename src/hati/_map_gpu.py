"""Metal execution for nearest-pixel motion maps."""

from functools import cache
from pathlib import Path

import Metal
import numpy as np
import objc

from ._gpu import _runtime, view


@cache
def _kernel():
    device, queue, _ = _runtime()
    source = Path(__file__).with_name("maps.metal").read_text()
    options = Metal.MTLCompileOptions.new()
    options.setFastMathEnabled_(False)
    lib, error = device.newLibraryWithSource_options_error_(source, options, None)
    if lib is None:
        raise RuntimeError(str(error))
    fn = lib.newFunctionWithName_("winners")
    pipeline, error = device.newComputePipelineStateWithFunction_error_(fn, None)
    if pipeline is None:
        raise RuntimeError(str(error))
    return device, queue, pipeline


def winners(a, b, paths, full, limit):
    device, queue, pipeline = _kernel()
    n, h, w = a.shape
    if max(a.size, paths.size // 2) >= 2**32 or max(h, w) >= 2**30:
        raise ValueError("Metal index range exceeded. Use smaller cutouts.")

    def alloc(size):
        if size > device.maxBufferLength():
            raise MemoryError("Cube exceeds Metal buffer size. Use smaller cutouts.")
        buf = device.newBufferWithLength_options_(
            size, Metal.MTLResourceStorageModeShared
        )
        if buf is None:
            raise MemoryError("Metal allocation failed")
        return buf

    def upload(x):
        buf = alloc(x.nbytes)
        view(buf, x.dtype).reshape(x.shape)[:] = x
        return buf

    with objc.autorelease_pool():
        shape = alloc(16)
        start = alloc(4)
        output = [alloc(h * w * 4) for _ in range(4)]
        args = [
            upload(a),
            upload(b),
            upload(paths),
            shape,
            upload(np.array([full, limit], "f4")),
            *output,
            start,
        ]
        # Bound work per command buffer on large detectors.
        step = max(1, min(512, 2**31 // a.size))
        for first in range(0, len(paths), step):
            view(shape, "u4")[:] = w, h, n, min(first + step, len(paths))
            view(start, "u4")[0] = first
            cmd = queue.commandBuffer()
            enc = cmd.computeCommandEncoder()
            enc.setComputePipelineState_(pipeline)
            for i, buf in enumerate(args):
                enc.setBuffer_offset_atIndex_(buf, 0, i)
            enc.dispatchThreads_threadsPerThreadgroup_((w, h, 1), (32, 8, 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            if cmd.error():
                raise RuntimeError(str(cmd.error()))
        return tuple(
            view(buf, dtype).reshape(h, w).copy()
            for buf, dtype in zip(output, ("f4", "i4", "f4", "f4"), strict=True)
        )
