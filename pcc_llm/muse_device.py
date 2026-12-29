"""Freestanding arm64 Muse driver linked to PCC's Metal runtime.

The parent supplies a checked, immutable dispatch plan over a private pipe.
One file mapping, one activation/KV arena, one IQ table and the active
pipelines live for the session. No Python interpreter runs in this process.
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
    CONSTANT_BYTES,
    CONSTANT_INDEX,
    CONSTANT_TYPE,
    CONSTANT_VALUE,
    CONTEXT_DEVICE,
    CONTEXT_QUEUE,
    CONTEXT_SEND,
    DATA_TYPE_UINT,
    MAPPING_BUFFERS,
    _check_launch,
    _pool_pop,
    _pool_push,
    _selector,
    _send,
    _send_bind,
    _send_void,
    _send_void1,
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
    pcc_metal_device_pipeline_create_constants,
    pcc_metal_device_pipeline_limits,
    pcc_metal_device_pipeline_release,
    pcc_metal_device_set_math_mode,
)
from pcc.unsafe import (
    call_c_abi,
    calloc,
    cstr,
    darwin_current_rss_bytes,
    darwin_peak_rss_bytes,
    frame_address,
    free,
    load_i8,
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


@c_abi_export("muse_specialize")
def specialize(ctx, state, src, key: i64, records, grid, group) -> i64:
    slot = ptr_add(state, 24 + key * 8)
    if ptr_is_null(load_ptr(slot, 0)):
        diag = stack_alloc(4096)
        memset(diag, 0, 4096)
        constants = stack_alloc(CONSTANT_BYTES)
        store_i64(constants, CONSTANT_INDEX, 0)
        store_i64(constants, CONSTANT_TYPE, DATA_TYPE_UINT)
        store_i64(constants, CONSTANT_VALUE, key)
        if pcc_metal_device_pipeline_create_constants(ctx, src, cstr("muse"), constants, 1, slot, diag, 4096) != 0:
            write(2, diag, 4096)
            return 17
        info = stack_alloc(24)
        if pcc_metal_device_pipeline_limits(ctx, load_ptr(slot, 0), info) != 0 or load_i64(info, 8) != 32:
            return 18
    if _check_launch(ctx, load_ptr(slot, 0), records, 5, grid, group) != 0:
        return 31
    return 0


@c_abi_export("muse_process")
def process(ctx, state, header, plan, src) -> i64:
    arena = load_ptr(state, 0)
    tables = load_ptr(state, 8)
    mapping = load_ptr(state, 16)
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
    timestamps = stack_alloc(16)
    pending = stack_alloc(8 * 8)
    loc = stack_alloc(16)
    # The x dimension is always one 32-lane SIMD group.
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
        key: i64 = load_i8(row, 25)
        if key < 0 or key >= 128:
            return 36
        store_i64(grid, 8, load_i64(row, 16))
        store_i64(group, 8, load_i8(row, 26))
        mode_key: i64 = load_i8(row, 24)
        single: i64 = key
        if load_i8(row, 27) != 0:
            if load_i8(row, 27) != 1 or (mode_key != 2 and mode_key != 3):
                return 41
            if (key & 64) == 0 or load_i8(row, 26) != 4 or load_i64(row, 16) % 4 != 0:
                return 41
            single = 320 + (key & 63)
            store_i64(grid, 8, load_i64(row, 16) // 4)
            store_i64(grid, 16, 1)
        result: i64 = specialize(ctx, state, src, single, records, grid, group)
        if result != 0:
            return result
        if single != key:
            store_i64(grid, 8, load_i64(row, 16))
            store_i64(grid, 16, batch_limit)
        if (mode_key == 2 or mode_key == 3) and batch_limit > 1:
            result = specialize(ctx, state, src, key + 128, records, grid, group)
            if result != 0:
                return result
        # Kind 4 retains the four-group attention pipeline for prefill.
        # The second pipeline covers one position with 16 SIMD groups.
        if mode_key == 4:
            if key != 62 or load_i8(row, 26) != 4:
                return 39
            store_i64(grid, 16, 1)
            store_i64(group, 8, 16)
            result = specialize(ctx, state, src, 61, records, grid, group)
            if result != 0:
                return result
            store_i64(grid, 16, batch_limit)
        # Kind 3 adds a full 64-position matrix pipeline. Each group
        # writes 32 rows, eight times as many as the base launch.
        if mode_key == 3:
            if batch_limit != 64 or load_i64(row, 16) % 8 != 0 or load_i8(row, 26) != 4:
                return 37
            store_i64(grid, 8, load_i64(row, 16) // 8)
            store_i64(grid, 16, 1)
            result = specialize(ctx, state, src, 256 + (key & 63), records, grid, group)
            if result != 0:
                return result
            store_i64(grid, 16, batch_limit)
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
        # Bit 2 requests the completed GPU time interval of each command
        # buffer before the normal result. Keep the default wire format.
        profile: i64 = mode & 4
        mode = mode - profile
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
        active: i64 = count
        if mode == 0:
            active = count - final_ops
        i = 0
        while i < active:
            pool = _pool_push(ctx)
            # One autorelease pool owns a bounded group of command buffers.
            # Commit in order so the GPU can run while the CPU encodes the
            # next buffer. Drain every committed buffer even on failure.
            queued: i64 = 0
            failure: i64 = 0
            while i < active and queued < 8:
                buffer = _send(ctx, load_ptr(ctx, CONTEXT_QUEUE), cstr("commandBuffer"))
                if ptr_is_null(buffer):
                    failure = 34
                    break
                # A serial encoder preserves data dependencies between
                # dispatches and retains the three session-wide bindings.
                encoder = _send(ctx, buffer, cstr("computeCommandEncoder"))
                if ptr_is_null(encoder):
                    failure = 26
                    break
                _send_bind(ctx, encoder, cstr("setBuffer:offset:atIndex:"), arena, 0, 1)
                _send_bind(ctx, encoder, cstr("setBuffer:offset:atIndex:"), tables, 0, 2)
                _send_bind(ctx, encoder, cstr("setBytes:length:atIndex:"), command, 24 + 8 * batch, 4)
                dispatch = _selector(ctx, cstr("dispatchThreadgroups:threadsPerThreadgroup:"))
                stop: i64 = i + group_limit
                while i < active and i < stop:
                    op = ptr_add(plan, i * 96)
                    kind: i64 = load_i8(op, 24)
                    variant: i64 = load_i8(op, 25)
                    height: i64 = load_i8(op, 26)
                    depth: i64 = batch
                    if batch == 1 and load_i8(op, 27) == 1:
                        variant = 320 + (variant & 63)
                    elif kind == 1:
                        depth = 1
                    # Position is zero-based. The plan also checks that
                    # the attention window holds at least 512 positions.
                    elif kind == 4 and batch == 1 and pos >= 511:
                        height = 16
                        variant = 61
                    elif kind == 3 and batch == 64:
                        depth = 1
                        variant = 256 + (variant & 63)
                    elif kind == 2 or kind == 3:
                        depth = (batch + 3) // 4
                        if batch > 1:
                            variant = variant + 128
                    pipeline = load_ptr(state, 24 + variant * 8)
                    _send_void1(ctx, encoder, cstr("setComputePipelineState:"), pipeline)
                    _send_bind(ctx, encoder, cstr("setBuffer:offset:atIndex:"), load_ptr(op, 0), load_i64(op, 8), 0)
                    _send_bind(ctx, encoder, cstr("setBytes:length:atIndex:"), ptr_add(op, 32), 64, 3)
                    groups: i64 = load_i64(op, 16)
                    # The two bit-8 specializations override row pairing.
                    if variant >= 320:
                        groups = groups // 4
                    elif variant >= 256:
                        groups = groups // 8
                    elif (variant & 64) != 0:
                        groups = groups // 2
                    call_c_abi(
                        load_ptr(ctx, CONTEXT_SEND), "void",
                        ("ptr", "ptr", "{i64,i64,i64}", "{i64,i64,i64}"),
                        (encoder, dispatch, (1, groups, depth), (32, height, 1)), None,
                    )
                    i = i + 1
                _send_void(ctx, encoder, cstr("endEncoding"))
                _send_void(ctx, buffer, cstr("commit"))
                store_ptr(pending, queued*8, buffer)
                queued = queued + 1
            done: i64 = 0
            while done < queued:
                buffer = load_ptr(pending, done*8)
                wait: i64 = _wait_enter(ctx, frame_address())
                _send_void(ctx, buffer, cstr("waitUntilCompleted"))
                _wait_leave(ctx, wait)
                status: i64 = _send_word(ctx, buffer, cstr("status"))
                if status != COMMAND_BUFFER_COMPLETED:
                    failure = 35
                if profile != 0 and failure == 0:
                    call_c_abi(
                        load_ptr(ctx, CONTEXT_SEND), "f64", ("ptr", "ptr"),
                        (buffer, _selector(ctx, cstr("GPUStartTime"))), timestamps,
                    )
                    call_c_abi(
                        load_ptr(ctx, CONTEXT_SEND), "f64", ("ptr", "ptr"),
                        (buffer, _selector(ctx, cstr("GPUEndTime"))), ptr_add(timestamps, 8),
                    )
                    if send(timestamps, 16) != 0:
                        failure = 40
                allocated: i64 = _send_word(ctx, device, cstr("currentAllocatedSize"))
                if allocated > peak:  # noqa: PLR1730 - freestanding integer comparison
                    peak = allocated
                done = done + 1
            _pool_pop(ctx, pool)
            if failure != 0:
                return failure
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
    return process(ctx, state, h, plan, src)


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
    # Three retained buffers followed by all six banks of 64 pipelines.
    state = calloc(1, 24 + 384 * 8)
    plan = calloc(count, 96)
    src = calloc(1, size + 1)
    status: i64 = 4
    if ptr_is_null(state) == 0 and ptr_is_null(plan) == 0 and ptr_is_null(src) == 0:
        status = prepare(ctx, state, header, plan, src)
        key: i64 = 0
        while key < 384:
            pipeline = load_ptr(state, 24 + 8 * key)
            if ptr_is_null(pipeline) == 0:
                pcc_metal_device_pipeline_release(ctx, pipeline)
            key = key + 1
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
