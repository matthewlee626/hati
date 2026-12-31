"""Batched shift-and-stack on Apple Metal. See the package README for conventions."""

from functools import cache
from pathlib import Path

import numpy as np
import objc

import Metal


def view(buffer, dtype=np.float32):
    return np.frombuffer(buffer.contents().as_buffer(buffer.length()), dtype=dtype)


@cache
def default_device():
    return Metal.MTLCreateSystemDefaultDevice()


@cache
def _runtime():
    """Share only device resources. Each stack owns its input and scratch buffers."""
    device = default_device()
    if device is None:
        raise RuntimeError("No Metal GPU found")
    source = Path(__file__).with_name("shift_stack.metal").read_text()
    lib, err = device.newLibraryWithSource_options_error_(source, None, None)
    if lib is None:
        raise RuntimeError(str(err))
    return device, device.newCommandQueue(), lib


@cache
def _pipeline(name):
    device, _, lib = _runtime()
    fn = lib.newFunctionWithName_(name)
    pipeline, err = device.newComputePipelineStateWithFunction_error_(fn, None)
    if pipeline is None:
        raise RuntimeError(str(err))
    return pipeline


class DeviceStack:
    """Private scratch space. The public API consumes all views before reuse."""

    def __init__(self, data, valid, weights, bilinear, batch, g):
        self.device, self.queue, _ = _runtime()
        accumulate = _pipeline("weighted" if bilinear else "accumulate")
        smooth = _pipeline("smooth")
        self.n, self.h, self.w = n, h, w = data.shape
        self.block = (1, 2) if bilinear else (4, 1)
        if max(n, batch) * h * w >= 2**32:
            raise ValueError("Metal index range exceeded. Use tile_size.")

        alloc, upload = self.alloc, self.upload
        self.noise_stages = None
        self.batch = batch
        self.cube = upload(data)
        masked = valid.strides != (0, 0, 0)
        self.can_pair = bilinear and not masked
        self.valid = upload(valid) if masked else alloc(1)
        self.dims = upload(np.array([w, h, n, masked], dtype="u4"))
        self.offsets = alloc(n * batch * 16)
        self.motion = view(self.offsets).reshape(batch, n, 4)
        self.motion[:, :, 2] = weights
        self.sums = alloc(h * w * batch * 8)
        self.coverage = alloc(h * w * batch * 4)
        self.output = view(self.sums).reshape(batch, h, w, 2)
        self.counts = view(self.coverage).reshape(batch, h, w)
        radius = len(g) // 2
        kernel = upload(g[radius:].astype("f4"))
        self.kernel = kernel
        self.radius = radius
        self.response = alloc(16)
        self.stages = [
            (
                accumulate,
                [
                    self.cube,
                    self.valid,
                    self.offsets,
                    self.sums,
                    self.coverage,
                    self.dims,
                    self.response,
                ],
            )
        ]
        # Aim for 32 samples per strip on cutouts to bound the CPU reduction.
        self.strips = min(w * h, 4096, max(256, (w * h + 31) // 32))
        self.partial = alloc(batch * self.strips * 8)
        self.border = alloc(4)
        self.settings = view(self.response)
        if radius:
            self.temp = alloc(h * w * batch * 8)
            for axis, (src, dst) in enumerate(
                [(self.sums, self.temp), (self.temp, self.sums)]
            ):
                params = upload(np.array([axis, radius], dtype="u4"))
                self.stages.append(
                    (
                        smooth,
                        [
                            src,
                            dst,
                            kernel,
                            self.dims,
                            params,
                            self.coverage,
                            self.response,
                        ],
                    )
                )

        else:
            # With radius zero, smooth only writes coverage. The otherwise unused
            # destination binding can borrow the peak scratch buffer.
            self.stages.append(
                (
                    smooth,
                    [
                        self.sums,
                        self.partial,
                        kernel,
                        self.dims,
                        upload(np.array([1, 0], dtype="u4")),
                        self.coverage,
                        self.response,
                    ],
                )
            )

    def alloc(self, size):
        if size > self.device.maxBufferLength():
            raise MemoryError("Metal buffer too large. Use tile_size.")
        buf = self.device.newBufferWithLength_options_(
            size, Metal.MTLResourceStorageModeShared
        )
        if buf is None:
            raise MemoryError("Metal allocation failed. Use smaller tiles.")
        return buf

    def upload(self, a):
        buf = self.alloc(a.nbytes)
        view(buf, a.dtype).reshape(a.shape)[:] = a
        return buf

    def _prepare_noise(self, variance, valid):
        """Build the statistics passes lazily. Keep scalar and per-frame noise compact."""
        mapped = variance is not None and variance.strides[1:] != (0, 0)
        self.noise_scale = 1.0
        min_weight_squared = float(self.motion[0, :, 2].min()) ** 2
        if variance is None:
            self.motion[:, :, 3] = 1.0
            noise = self.alloc(4)
        else:
            # Rescale to leave float32 headroom for squaring small relative weights.
            # Invalid inputs are ignored by the same mask as the signal.
            if mapped:
                noise = self.alloc(self.cube.length())
                target = view(noise).reshape(variance.shape)
                values = variance
                ok = valid
            else:
                noise = self.alloc(4)
                target = self.motion[:, :, 3]
                values = variance[:, 0, 0]
                ok = valid.any(axis=(1, 2))
            top = float(np.max(values, where=ok, initial=0))
            if top > 0:
                low = float(
                    np.min(
                        values,
                        where=ok,
                        initial=np.iinfo(values.dtype).max
                        if values.dtype.kind in "iu"
                        else np.inf,
                    )
                )
                # Keep ordinary data in native units. For extreme variance scales,
                # reserve exponent range for weights and up to 4096 summed frames.
                if low * min_weight_squared < 1e-30 or top > 1e30:
                    self.noise_scale = max(top / 2**60, float(np.nextafter(0.0, 1.0)))
                if low / self.noise_scale * min_weight_squared < 1e-30:
                    raise ValueError(
                        "Variance and weight range exceeds Metal precision. Use backend='cpu'."
                    )
            if self.noise_scale == 1.0:
                np.copyto(target, values, where=ok, casting="unsafe")
            else:
                np.divide(
                    values, self.noise_scale, out=target, dtype=np.float64, where=ok
                )
        params = self.upload(np.array([self.radius, mapped], dtype="u4"))
        size = self.batch * self.h * self.w
        moments = self.alloc(size * 16)
        if not self.radius:
            self.temp = self.alloc(size * 8)
        self.noise_stages = [
            (
                _pipeline("moments"),
                [noise, self.valid, self.offsets, moments, self.dims, params],
            ),
            (
                _pipeline("vertical_noise"),
                [moments, self.temp, self.kernel, self.dims, params],
            ),
            (
                _pipeline("finish_noise"),
                [
                    self.temp,
                    self.sums,
                    self.kernel,
                    self.dims,
                    params,
                    self.coverage,
                    self.response,
                ],
            ),
        ]

    def run(
        self,
        shifts,
        scale,
        threshold,
        missing,
        border=None,
        *,
        variance=None,
        valid=None,
    ):
        # Peaks only need the search region plus the Gaussian halo.
        # Align to the output blocks processed by the sampling kernels.
        margin = max(0, (border or 0) - self.radius) // 4 * 4
        width, height = self.w - 2 * margin, self.h - 2 * margin
        self.settings[:] = scale, threshold, missing, margin
        # Positive scale requests a response map. Zero preserves both signal
        # and support for normalization in the last noise pass.
        stats = scale == 0
        reduce = border is not None
        stages = self.stages
        if stats:
            if self.noise_stages is None:
                self._prepare_noise(variance, valid)
            stages = (stages if self.radius else stages[:1]) + self.noise_stages
        if reduce:
            view(self.border, np.uint32)[0] = border
            stages = stages + [
                (
                    _pipeline("peaks"),
                    [self.coverage, self.partial, self.dims, self.border],
                )
            ]
        m = len(shifts)
        self.motion[:m, :, :2] = shifts
        # Round the last block up to 16 rows. Its last interpolation also
        # reads the row below it. Leave partial or masked fields on weighted.
        paired = (
            reduce
            and self.can_pair
            and margin >= 16
            and shifts[:, :, 1].min() >= -margin
            and shifts[:, :, 1].max() < margin - (-height % 16)
        )
        with objc.autorelease_pool():
            cmd = self.queue.commandBuffer()
            for index, (pipe, buffers) in enumerate(stages):
                if index == 0 and paired:
                    pipe = _pipeline("column_pairs")
                enc = cmd.computeCommandEncoder()
                enc.setComputePipelineState_(pipe)
                for i, buf in enumerate(buffers):
                    enc.setBuffer_offset_atIndex_(buf, 0, i)
                if index == 0:
                    x, y = (2, 16) if paired else self.block
                    grid = (m, (width + x - 1) // x, (height + y - 1) // y)
                    group = (3, 32, 1) if reduce and m >= 3 else (1, 32, 8)
                elif reduce and index == len(stages) - 1:
                    grid, group = (self.strips, m, 1), (256, 1, 1)
                elif stats and pipe is self.noise_stages[0][0]:
                    grid, group = (m, self.w, self.h), (1, 32, 8)
                else:
                    grid, group = (width, height, m), (32, 8, 1)
                enc.dispatchThreads_threadsPerThreadgroup_(grid, group)
                enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            if cmd.error() is not None:
                raise RuntimeError(str(cmd.error()))
        if reduce:
            pairs = view(self.partial, np.uint32).reshape(-1, self.strips, 2)[:m]
            values = pairs[:, :, 0].view(np.float32)
            best = values.max(axis=1)
            idx = np.where(
                values == best[:, None], pairs[:, :, 1], np.uint32(0xFFFFFFFF)
            ).min(axis=1)
            return best, idx.astype(np.int64)
        if not stats:
            return self.counts[:m]
        return self.output[:m, :, :, 0], self.output[:m, :, :, 1], self.counts[:m]
