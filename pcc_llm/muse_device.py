"""Freestanding arm64 Muse driver linked to PCC's Metal runtime.

The parent supplies a checked, immutable dispatch plan over a private pipe.
One file mapping, one activation/KV arena, one IQ table and one pipeline
live for the session. No Python interpreter runs in this process.
"""

from pcc import i64
from pcc.extern import c_abi_export
from pcc.gpu_runtime.metal_device import (
    BINDING_BYTES,
    BINDING_EXTENT,
    BINDING_INDEX,
    BINDING_KIND,
    BINDING_POINTER,
    COMMAND_BUFFER_COMPLETED,
    CONTEXT_DEVICE,
    CONTEXT_QUEUE,
    MAPPING_BUFFERS,
    _check_launch,
    _encode_dispatch,
    _pool_pop,
    _pool_push,
    _send,
    _send_void,
    _send_word,
    _wait_enter,
    _wait_leave,
    pcc_metal_device_buffer_contents,
    pcc_metal_device_buffer_create,
    pcc_metal_device_buffer_release,
    pcc_metal_device_close,
    pcc_metal_device_mapping_create,
    pcc_metal_device_mapping_locate,
    pcc_metal_device_mapping_release,
    pcc_metal_device_open,
    pcc_metal_device_pipeline_create,
    pcc_metal_device_pipeline_limits,
    pcc_metal_device_pipeline_release,
    pcc_metal_device_set_math_mode,
)
from pcc.unsafe import (
    calloc,
    cstr,
    darwin_current_rss_bytes,
    darwin_peak_rss_bytes,
    frame_address,
    free,
    load_i64,
    load_ptr,
    memset,
    ptr_add,
    ptr_is_null,
    read,
    stack_alloc,
    store_i64,
    store_ptr,
    write,
)

__pcc_freestanding__ = True

@c_abi_export("muse_receive")
def receive(dst, size: i64) -> i64:
    at: i64 = 0
    while at < size:
        got: i64 = read(0, ptr_add(dst, at), size - at)
        if got <= 0:
            return 1
        at = at + got
    return 0


@c_abi_export("muse_send")
def send(src, size: i64) -> i64:
    at: i64 = 0
    while at < size:
        wrote: i64 = write(1, ptr_add(src, at), size - at)
        if wrote <= 0:
            return 1
        at = at + wrote
    return 0


@c_abi_export("muse_bind")
def bind_arg(records, slot: i64, kind: i64, data, extent: i64) -> i64:
    record = ptr_add(records, slot * BINDING_BYTES)
    store_i64(record, BINDING_KIND, kind)
    store_i64(record, BINDING_INDEX, slot)
    store_ptr(record, BINDING_POINTER, data)
    store_i64(record, BINDING_EXTENT, extent)
    return 0


@c_abi_export("muse_process")
def process(ctx, state, header, plan) -> i64:
    arena = load_ptr(state, 0)
    tables = load_ptr(state, 8)
    mapping = load_ptr(state, 16)
    pipeline = load_ptr(state, 24)
    count: i64 = load_i64(header, 48)
    output: i64 = load_i64(header, 56)
    vocab: i64 = load_i64(header, 64)
    context: i64 = load_i64(header, 72)
    if output < 0 or vocab <= 0 or output + 4 * vocab + 4 > load_i64(header, 24):
        return 20
    answer = ptr_add(pcc_metal_device_buffer_contents(ctx, arena), output)
    records = stack_alloc(5 * BINDING_BYTES)
    grid = stack_alloc(24)
    group = stack_alloc(24)
    batch_limit: i64 = load_i64(header, 80)
    pitch: i64 = load_i64(header, 88)
    final_ops: i64 = load_i64(header, 96)
    group_limit: i64 = load_i64(header, 104)
    if batch_limit < 1 or batch_limit > 64 or pitch < 1 or group_limit < 1:
        return 29
    if final_ops < 1 or final_ops >= count:
        return 30
    command = stack_alloc(536)
    loc = stack_alloc(16)
    # The ABI counts threadgroups, not threads. Exactly one 32-lane group per row.
    store_i64(grid, 0, 1)
    store_i64(grid, 16, 1)
    store_i64(group, 0, 32)
    store_i64(group, 8, 1)
    store_i64(group, 16, 1)
    bind_arg(records, 1, 1, arena, 0)
    bind_arg(records, 2, 1, tables, 0)
    bind_arg(records, 4, 2, command, 24 + batch_limit * 8)
    store_i64(grid, 16, batch_limit)
    # Resolve each tensor once. The first two plan words become a retained
    # buffer reference and its aligned byte offset for later positions.
    i: i64 = 0
    while i < count:
        row = ptr_add(plan, i * 96)
        off: i64 = load_i64(row, 0)
        size: i64 = load_i64(row, 8)
        if off < 0 or size <= 0 or off + size > load_i64(header, 8):
            return 21
        if pcc_metal_device_mapping_locate(ctx, mapping, off, size, loc) != 0:
            return 22
        store_ptr(row, 0, load_ptr(mapping, MAPPING_BUFFERS + 8 * load_i64(loc, 0)))
        store_i64(row, 8, load_i64(loc, 8))
        # Validate the largest grid before publishing the session. Shorter
        # batches only reduce z. The buffers and their offsets stay fixed.
        bind_arg(records, 0, 1, load_ptr(row, 0), load_i64(row, 8))
        bind_arg(records, 3, 2, ptr_add(row, 32), 64)
        store_i64(grid, 8, load_i64(row, 16))
        if _check_launch(ctx, pipeline, records, 5, grid, group) != 0:
            return 31
        i = i + 1
    store_i64(command, 0, count)
    if send(command, 8) != 0:
        return 23
    position: i64 = 0
    device = load_ptr(ctx, CONTEXT_DEVICE)
    peak: i64 = _send_word(ctx, device, cstr("currentAllocatedSize"))
    while receive(command, 24) == 0:
        batch: i64 = load_i64(command, 0)
        pos: i64 = load_i64(command, 8)
        mode: i64 = load_i64(command, 16)
        if batch == 0 and mode == 3:
            # A separate request leaves the timed token path unchanged.
            store_i64(command, 0, darwin_current_rss_bytes())
            store_i64(command, 8, darwin_peak_rss_bytes())
            store_i64(command, 16, _send_word(ctx, device, cstr("currentAllocatedSize")))
            store_i64(command, 24, peak)
            if send(command, 32) != 0:
                return 36
            continue
        if batch < 1 or batch > batch_limit or pos < 0 or pos > context - batch:
            return 24
        if mode < 0 or mode > 2 or (pos != 0 and pos != position):
            return 25
        if receive(ptr_add(command, 24), 8 * batch) != 0:
            return 32
        i = 0
        while i < batch:
            token: i64 = load_i64(command, 24 + 8 * i)
            if token < 0 or token >= vocab:
                return 33
            i = i + 1
        store_i64(command, 16, pitch)
        bind_arg(records, 4, 2, command, 24 + 8 * batch)
        active: i64 = count
        if mode == 0:
            active = count - final_ops
        i = 0
        while i < active:
            pool = _pool_push(ctx)
            buffer = _send(ctx, load_ptr(ctx, CONTEXT_QUEUE), cstr("commandBuffer"))
            if ptr_is_null(buffer):
                _pool_pop(ctx, pool)
                return 34
            stop: i64 = i + group_limit
            while i < active and i < stop:
                op = ptr_add(plan, i * 96)
                kind: i64 = load_i64(op, 24)
                depth: i64 = batch
                if kind == 1:
                    depth = 1
                elif kind == 2:
                    depth = (batch + 3) // 4
                bind_arg(records, 0, 1, load_ptr(op, 0), load_i64(op, 8))
                bind_arg(records, 3, 2, ptr_add(op, 32), 64)
                store_i64(grid, 8, load_i64(op, 16))
                store_i64(grid, 16, depth)
                if _encode_dispatch(ctx, buffer, pipeline, records, 5, grid, group) != 0:
                    _pool_pop(ctx, pool)
                    return 26
                i = i + 1
            _send_void(ctx, buffer, cstr("commit"))
            wait: i64 = _wait_enter(ctx, frame_address())
            _send_void(ctx, buffer, cstr("waitUntilCompleted"))
            _wait_leave(ctx, wait)
            status: i64 = _send_word(ctx, buffer, cstr("status"))
            allocated: i64 = _send_word(ctx, device, cstr("currentAllocatedSize"))
            if allocated > peak:  # noqa: PLR1730 - freestanding integer comparison
                peak = allocated
            _pool_pop(ctx, pool)
            if status != COMMAND_BUFFER_COMPLETED:
                return 35
        position = pos + batch
        store_i64(command, 8, position)
        if mode == 0:
            if send(ptr_add(command, 8), 4) != 0:
                return 28
        elif mode == 2:
            if send(answer, 4 * vocab + 4) != 0:
                return 27
        else:
            if send(ptr_add(answer, 4 * vocab), 4) != 0:
                return 28
    return 0


@c_abi_export("muse_prepare")
def prepare(ctx, state, h, plan, src) -> i64:
    diag = stack_alloc(4096)
    memset(diag, 0, 4096)
    info = stack_alloc(24)
    if pcc_metal_device_set_math_mode(ctx, 0) != 0:
        return 10
    if pcc_metal_device_buffer_create(ctx, load_i64(h, 24), state) != 0:
        return 11
    if pcc_metal_device_buffer_create(ctx, load_i64(h, 32), ptr_add(state, 8)) != 0:
        return 12
    if pcc_metal_device_mapping_create(ctx, load_i64(h, 0), load_i64(h, 8), 0, load_i64(h, 16), ptr_add(state, 16)) != 0:
        return 13
    if receive(src, load_i64(h, 40)) != 0:
        return 14
    if receive(pcc_metal_device_buffer_contents(ctx, load_ptr(state, 8)), load_i64(h, 32)) != 0:
        return 15
    if receive(plan, load_i64(h, 48) * 96) != 0:
        return 16
    if pcc_metal_device_pipeline_create(ctx, src, cstr("muse"), ptr_add(state, 24), diag, 4096) != 0:
        write(2, diag, 4096)
        return 17
    if pcc_metal_device_pipeline_limits(ctx, load_ptr(state, 24), info) != 0 or load_i64(info, 8) != 32:
        return 18
    return process(ctx, state, h, plan)


@c_abi_export("muse_main")
def muse_main() -> i64:
    header = stack_alloc(112)
    slot = stack_alloc(8)
    if receive(header, 112) != 0:
        return 1
    count: i64 = load_i64(header, 48)
    size: i64 = load_i64(header, 40)
    if count <= 0 or count > 65536 or size <= 0 or size > 1048576:
        return 2
    if pcc_metal_device_open(slot) != 0:
        return 3
    ctx = load_ptr(slot, 0)
    state = calloc(1, 32)
    plan = calloc(count, 96)
    src = calloc(1, size + 1)
    status: i64 = 4
    if ptr_is_null(state) == 0 and ptr_is_null(plan) == 0 and ptr_is_null(src) == 0:
        status = prepare(ctx, state, header, plan, src)
        if ptr_is_null(load_ptr(state, 24)) == 0:
            pcc_metal_device_pipeline_release(ctx, load_ptr(state, 24))
        if ptr_is_null(load_ptr(state, 16)) == 0:
            pcc_metal_device_mapping_release(ctx, load_ptr(state, 16))
        if ptr_is_null(load_ptr(state, 8)) == 0:
            pcc_metal_device_buffer_release(ctx, load_ptr(state, 8))
        if ptr_is_null(load_ptr(state, 0)) == 0:
            pcc_metal_device_buffer_release(ctx, load_ptr(state, 0))
    free(state)
    free(plan)
    free(src)
    pcc_metal_device_close(ctx)
    return status
