"""Replace a rectangular patch in a contiguous binary32 latent tensor.

The layout is frame, row, column, channel. A still image has one frame.
The patch uses the same layout with no padding between its rows.
"""

from __future__ import annotations

from pcc import gpu


def upload(data: bytes):
    """Create a caller-owned f32 tensor in the kernel module's device context."""
    if not data or len(data) % 4:
        raise ValueError("expected complete binary32 elements")
    return gpu.tensor(gpu.f32, data)


class Region:
    """All coordinates and extents are in latent cells."""

    def __init__(self, shape, origin, extent) -> None:
        frames, rows, cols, channels = shape
        t, y, x = origin
        depth, height, width = extent
        for n in (frames, rows, cols, channels, depth, height, width):
            if type(n) is not int or n <= 0:
                raise ValueError("positive integer dimensions required")
        for n in (t, y, x):
            if type(n) is not int or n < 0:
                raise ValueError("nonnegative integer coordinates required")
        if t + depth > frames or y + height > rows or x + width > cols:
            raise ValueError("patch exceeds latent shape")
        if frames * rows * cols * channels > 0xffffffff:
            raise ValueError("latent tensor exceeds u32 indexing")
        self.total = frames * rows * cols * channels
        self.count = depth * height * width * channels
        self.start = ((t * rows + y) * cols + x) * channels
        self.row_stride = cols * channels
        self.frame_stride = rows * self.row_stride
        self.height = height
        self.span = width * channels


def patch_bytes(data: bytes, patch: bytes, region: Region) -> bytes:
    """CPU reference for a patch of any number of frames, including one."""
    if len(data) != region.total * 4 or len(patch) != region.count * 4:
        raise ValueError("latent byte length mismatch")
    result = bytearray(data)
    row_bytes = region.span * 4
    for row in range(region.count // region.span):
        frame = row // region.height
        y = row % region.height
        start = 4 * (region.start + frame * region.frame_stride + y * region.row_stride)
        result[start:start + row_bytes] = patch[row * row_bytes:(row + 1) * row_bytes]
    return bytes(result)


@gpu.kernel
def _patch_cells(
    dst: gpu.ptr_f32, src: gpu.ptr_f32, start: gpu.u32, row_stride: gpu.u32,
    frame_stride: gpu.u32, height: gpu.u32, span: gpu.u32, size: gpu.u32,
    items: gpu.u32, width: gpu.u32,
):
    # Each lane writes disjoint elements. Padded lanes never read the patch.
    begin = (gpu.group_id_x() * width + gpu.local_id_x()) * items
    for k in range(items):
        offset = begin + k
        if offset < size:
            row = offset // span
            frame = row // height
            position = start + frame * frame_stride + (row % height) * row_stride + offset % span
            dst[position] = src[offset]


def patch_tensor(dst, src, region: Region, group: int = 32, items: int = 1) -> None:
    """Apply to separate, caller-owned f32 device tensors. No host readback."""
    if dst is src:
        raise ValueError("patch and destination must be separate tensors")
    if len(dst) != region.total or len(src) != region.count:
        raise ValueError("latent tensor length mismatch")
    if type(group) is not int or group not in (32, 64, 128, 256):
        raise ValueError("unsupported patch group")
    if type(items) is not int or items not in (1, 2, 4):
        raise ValueError("unsupported elements per thread")
    groups = (region.count + group * items - 1) // (group * items)
    if groups > 1048576:
        raise ValueError("patch exceeds launch grid")
    gpu.launch(
        _patch_cells, dst, src, region.start, region.row_stride, region.frame_stride,
        region.height, region.span, region.count, items, group, count=groups * group, group=group,
    )
