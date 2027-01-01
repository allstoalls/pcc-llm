"""Freestanding arm64 process for the Flash 1214 streaming graph.

The model host supplies checked, disjoint reads into persistent Metal buffers.
Workers finish before any dependent kernel reads a slot. Concurrent kernels
access disjoint slots and retire before the next slot replacement.
"""

from pcc import i64
from pcc.extern import c_abi_export
from pcc.gpu_runtime.metal_device import (
    COMMAND_BUFFER_COMPLETED, CONTEXT_QUEUE, CONTEXT_SEND,
    _map_descriptor, pcc_metal_device_buffer_wrap,
    _pool_pop, _pool_push, _selector, _send, _send_bind, _send_void, _send_void1, _send_word,
    pcc_metal_device_buffer_contents, pcc_metal_device_buffer_create,
    pcc_metal_device_buffer_release, pcc_metal_device_close, pcc_metal_device_open,
    pcc_metal_device_pipeline_create, pcc_metal_device_pipeline_release, pcc_metal_device_set_math_mode,
)
from pcc.unsafe import (
    call_c_abi, calloc, cstr, darwin_libsystem_symbol, dynamic_library_close, dynamic_library_open,
    dynamic_library_symbol, free, function_addr, load_i64,
    load_ptr, memset, null, page_free, ptr_add, ptr_is_null, read, stack_alloc, store_i64, store_ptr, write,
)

__pcc_freestanding__ = True


@c_abi_export("flash_receive")
def receive(dst, size: i64) -> i64:
    at: i64 = 0
    while at < size:
        got: i64 = read(0, ptr_add(dst, at), size - at)
        if got <= 0:
            return 1
        at = at + got
    return 0


@c_abi_export("flash_send")
def send(src, size: i64) -> i64:
    at: i64 = 0
    while at < size:
        wrote: i64 = write(1, ptr_add(src, at), size - at)
        if wrote <= 0:
            return 1
        at = at + wrote
    return 0


@c_abi_export("flash_load")
def flash_load(state, index: i64) -> i64:
    # Each worker owns a complete, non-overlapping range. Reuse the byte
    # count as the completion flag so a short read cannot expose stale data.
    job = ptr_add(load_ptr(state, 64), index * 32)
    offset: i64 = load_i64(job, 0)
    target: i64 = load_i64(job, 8)
    start: i64 = load_i64(job, 16)
    size: i64 = load_i64(job, 24)
    store_i64(job, 24, -1)
    if target < 0 or target > 2 or size <= 0 or start < 0 or offset < 0:
        return 1
    h = load_ptr(state, 48)
    if size > load_i64(h, 8) - offset or size > load_i64(h, 16 + 8 * target) - start:
        return 1
    dst = ptr_add(load_ptr(state, 24 + 8 * target), start)
    slot = stack_alloc(8)
    while size > 0:
        call_c_abi(load_ptr(state, 56), "i64", ("i32", "ptr", "i64", "i64"),
                   (load_i64(h, 0), dst, size, offset), slot)
        got: i64 = load_i64(slot, 0)
        if got <= 0 or got > size:
            return 1
        dst = ptr_add(dst, got)
        offset = offset + got
        size = size - got
    store_i64(job, 24, 0)
    return 0


@c_abi_export("flash_fetch")
def flash_fetch(state, n: i64) -> i64:
    if n > 0:
        apply = darwin_libsystem_symbol(cstr("dispatch_apply_f"))
        if ptr_is_null(apply):
            return 5
        call_c_abi(apply, "void", ("i64", "ptr", "ptr", "ptr"),
                   (n, null(), state, function_addr("flash_load")), None)
        plan = load_ptr(state, 64)
        i: i64 = 0
        while i < n:
            if load_i64(plan, i * 32 + 24) != 0:
                return 15
            i = i + 1
    return 0


@c_abi_export("flash_join")
def flash_join(record) -> i64:
    # Only the command thread owns the group reference. Drain a region
    # before its first use, including on partial startup and early exit.
    group = load_ptr(record, 24)
    if ptr_is_null(group) == 0:
        result = stack_alloc(8)
        call_c_abi(darwin_libsystem_symbol(cstr("dispatch_group_wait")), "i64",
                   ("ptr", "i64"), (group, -1), result)
        call_c_abi(darwin_libsystem_symbol(cstr("dispatch_release")), "void",
                   ("ptr",), (group,), None)
        store_ptr(record, 24, null())
    return 0


@c_abi_export("flash_cpu_down")
def flash_cpu_down(state, job) -> i64:
    # The optional NEON image lives beside this private driver. Its entry
    # joins all row workers before returning, including on validation errors.
    h = load_ptr(state, 48)
    # Two words following the mapping table belong to this worker.
    # Resolve the optional library once, on the first CPU assignment.
    slot = ptr_add(state, 584 + load_i64(h, 56) * 32)
    project = load_ptr(slot, 8)
    if ptr_is_null(project):
        lib = dynamic_library_open(cstr("@executable_path/flash-neon.dylib"))
        if ptr_is_null(lib):
            return 25
        store_ptr(slot, 0, lib)
        project = dynamic_library_symbol(lib, cstr("flash_neon_down"))
        if ptr_is_null(project):
            return 26
        store_ptr(slot, 8, project)
    result = stack_alloc(8)
    call_c_abi(project, "i64", ("ptr", "ptr", "i64", "ptr", "i64"),
               (job, load_ptr(state, 32), load_i64(h, 24), load_ptr(state, 40), load_i64(h, 32)), result)
    return load_i64(result, 0)


@c_abi_export("flash_launch")
def flash_launch(ctx, state, ops, count: i64, reads: i64) -> i64:
    # An independent CPU projection may accompany a Metal-only region.
    # The host has retired its input producer and all slot replacements.
    cpu = ops
    hybrid: i64 = 0
    if load_i64(ops, 0) == -1:
        if count < 2 or reads != 0:
            return 27
        hybrid = 1
        ops = ptr_add(ops, 128)
        count = count - 1
    buffer = _send(ctx, load_ptr(ctx, CONTEXT_QUEUE), cstr("commandBuffer"))
    if ptr_is_null(buffer):
        return 20
    encoder = _send(ctx, buffer, cstr("computeCommandEncoder"))
    if ptr_is_null(encoder):
        return 21
    dispatch = _selector(ctx, cstr("dispatchThreadgroups:threadsPerThreadgroup:"))
    i: i64 = 0
    while i < 3:
        _send_bind(ctx, encoder, cstr("setBuffer:offset:atIndex:"), load_ptr(state, i * 8), 0, i)
        i = i + 1
    bound: i64 = 0
    i = 0
    while i < count:
        op = ptr_add(ops, 128 * i)
        key: i64 = load_i64(op, 0)
        width: i64 = load_i64(op, 32)
        if key < 0 or key >= load_i64(load_ptr(state, 48), 48) or width < 32 or width > 1024:
            _send_void(ctx, encoder, cstr("endEncoding"))
            return 22
        # Two 16-bit mapping IDs share the last command field.
        # Most kernels only bind buffer 0. Zero means no new binding.
        regions: i64 = load_i64(op, 120)
        region: i64 = regions & 65535
        second: i64 = regions >> 16
        limit: i64 = load_i64(load_ptr(state, 48), 56)
        if regions < 0 or region > limit or second > limit:
            _send_void(ctx, encoder, cstr("endEncoding"))
            return 24
        if second != 0:
            extra = ptr_add(state, 584 + (second - 1) * 32)
            flash_join(extra)
            _send_bind(ctx, encoder, cstr("setBuffer:offset:atIndex:"), load_ptr(extra, 16), 0, 4)
        if region != 0 and region != bound:
            record = ptr_add(state, 584 + (region - 1) * 32)
            flash_join(record)
            dense = load_ptr(record, 16)
            _send_bind(ctx, encoder, cstr("setBuffer:offset:atIndex:"), dense, 0, 0)
            bound = region
        pipeline = load_ptr(state, 72 + 8 * key)
        _send_void1(ctx, encoder, cstr("setComputePipelineState:"), pipeline)
        _send_bind(ctx, encoder, cstr("setBytes:length:atIndex:"), ptr_add(op, 40), 80, 3)
        call_c_abi(load_ptr(ctx, CONTEXT_SEND), "void",
                   ("ptr", "ptr", "{i64,i64,i64}", "{i64,i64,i64}"),
                   (encoder, dispatch, (load_i64(op, 8), load_i64(op, 16), load_i64(op, 24)),
                    (width, 1, 1)), None)
        i = i + 1
    _send_void(ctx, encoder, cstr("endEncoding"))
    _send_void(ctx, buffer, cstr("commit"))
    # Only the independent prefix may run during DMA. Even a failed
    # pread must retire this command buffer before we release its storage.
    result: i64 = flash_fetch(state, reads)
    late: i64 = 0
    if hybrid != 0:
        result = flash_cpu_down(state, cpu)
        if _send_word(ctx, buffer, cstr("status")) == COMMAND_BUFFER_COMPLETED:
            late = 1
    _send_void(ctx, buffer, cstr("waitUntilCompleted"))
    if _send_word(ctx, buffer, cstr("status")) != COMMAND_BUFFER_COMPLETED:
        return 23
    if hybrid != 0 and result == 0:
        # The first activation is dead after both sets of projections.
        # Return one timing hint without inserting another round trip.
        store_i64(load_ptr(state, 40), load_i64(cpu, 16) * 4, late)
    return result


@c_abi_export("flash_prefault")
def flash_prefault(record) -> i64:
    # Resolve static file pages ahead of the first dependent command. They
    # stay read-only and file-backed. Unmapping releases any successful lock.
    # Locked memory can be limited, so failure leaves a pageable mapping.
    pin = darwin_libsystem_symbol(cstr("mlock"))
    if ptr_is_null(pin) == 0:
        status = stack_alloc(8)
        start: i64 = 0
        size: i64 = load_i64(record, 8)
        while start < size:
            part: i64 = size - start
            if part > 67108864:
                part = 67108864
            store_i64(status, 0, 0)
            call_c_abi(pin, "i32", ("ptr", "i64"),
                       (ptr_add(load_ptr(record, 0), start), part), status)
            if load_i64(status, 0) != 0:
                break
            start = start + part
    return 0


@c_abi_export("flash_process")
def flash_process(ctx, state, h, plan, src, lazy: i64) -> i64:
    store_ptr(state, 48, h)
    store_ptr(state, 56, darwin_libsystem_symbol(cstr("pread")))
    store_ptr(state, 64, plan)
    if ptr_is_null(load_ptr(state, 56)):
        return 5
    if pcc_metal_device_set_math_mode(ctx, 0) != 0:
        return 6
    i: i64 = 0
    while i < 3:
        if pcc_metal_device_buffer_create(ctx, load_i64(h, 16 + i * 8), ptr_add(state, i * 8)) != 0:
            return 7
        address = pcc_metal_device_buffer_contents(ctx, load_ptr(state, i * 8))
        if ptr_is_null(address):
            return 8
        store_ptr(state, 24 + i * 8, address)
        i = i + 1
    if receive(src, load_i64(h, 40)) != 0:
        return 9
    # After 9 state words and 64 pipelines, each mapping owns a pages
    # pointer, a byte length, a borrowing Metal buffer and a dispatch group.
    # Schedule in file order so pipeline compilation and later layers' page
    # faults overlap. No later layer can delay the current region's fence.
    get_queue = darwin_libsystem_symbol(cstr("dispatch_get_global_queue"))
    create = darwin_libsystem_symbol(cstr("dispatch_group_create"))
    submit = darwin_libsystem_symbol(cstr("dispatch_group_async_f"))
    if ptr_is_null(get_queue) or ptr_is_null(create) or ptr_is_null(submit):
        return 5
    if ptr_is_null(darwin_libsystem_symbol(cstr("dispatch_group_wait"))):
        return 5
    if ptr_is_null(darwin_libsystem_symbol(cstr("dispatch_release"))):
        return 5
    queue = stack_alloc(8)
    call_c_abi(get_queue, "ptr", ("i64", "i64"), (0, 0), queue)
    if ptr_is_null(load_ptr(queue, 0)):
        return 5
    i = 0
    while i < load_i64(h, 56):
        if receive(plan, 16) != 0:
            return 17
        record = ptr_add(state, 584 + i * 32)
        if _map_descriptor(ctx, load_i64(h, 0), load_i64(plan, 0), load_i64(plan, 8),
                           record, ptr_add(record, 8)) != 0:
            return 18
        if pcc_metal_device_buffer_wrap(ctx, load_ptr(record, 0), load_i64(record, 8),
                                        ptr_add(record, 16)) != 0:
            return 19
        if lazy == 0:
            call_c_abi(create, "ptr", (), (), ptr_add(record, 24))
            if ptr_is_null(load_ptr(record, 24)):
                return 5
            call_c_abi(submit, "void", ("ptr", "ptr", "ptr", "ptr"),
                       (load_ptr(record, 24), load_ptr(queue, 0), record, function_addr("flash_prefault")), None)
        i = i + 1
    name = stack_alloc(33)
    diag = stack_alloc(4096)
    memset(name, 0, 33)
    i = 0
    while i < load_i64(h, 48):
        if receive(name, 32) != 0:
            return 10
        memset(diag, 0, 4096)
        if pcc_metal_device_pipeline_create(ctx, src, name, ptr_add(state, 72 + 8 * i), diag, 4096) != 0:
            write(2, diag, 4096)
            return 11
        i = i + 1
    command = stack_alloc(56)
    arena = load_ptr(state, 40)
    cap: i64 = load_i64(h, 32)
    while send(h, 8) == 0:
        if receive(command, 56) != 0:
            return 0
        n: i64 = load_i64(command, 0)
        ops: i64 = load_i64(command, 8)
        begin: i64 = load_i64(command, 16)
        size: i64 = load_i64(command, 24)
        out: i64 = load_i64(command, 32)
        length: i64 = load_i64(command, 40)
        early: i64 = load_i64(command, 48)
        if n < 0 or n > 100000 or ops < 0 or ops > 512 or early < 0 or early > ops:
            return 12
        if begin < 0 or size < 0 or size > cap - begin or out < 0 or length < 0 or length > cap - out:
            return 13
        if receive(plan, n * 32 + ops * 128) != 0 or receive(ptr_add(arena, begin), size) != 0:
            return 14
        status: i64 = 0
        pool = _pool_push(ctx)
        if early > 0:
            status = flash_launch(ctx, state, ptr_add(plan, n * 32), early, n)
        else:
            status = flash_fetch(state, n)
        if ops > early and status == 0:
            status = flash_launch(ctx, state, ptr_add(plan, n * 32 + early * 128), ops - early, 0)
        _pool_pop(ctx, pool)
        if status != 0:
            return status
        if send(ptr_add(arena, out), length) != 0:
            return 16
    return 0


@c_abi_export("flash_main")
def flash_main() -> i64:
    h = stack_alloc(64)
    slot = stack_alloc(8)
    if receive(h, 64) != 0:
        return 1
    size: i64 = load_i64(h, 40)
    count: i64 = load_i64(h, 48)
    if count < 1 or count > 64 or size <= 0 or size > 1048576:
        return 2
    regions: i64 = load_i64(h, 56)
    lazy: i64 = regions & 65536
    if lazy != 0:
        regions = regions - lazy
        store_i64(h, 56, regions)
    if regions < 0 or regions > 1024:
        return 2
    if pcc_metal_device_open(slot) != 0:
        return 3
    ctx = load_ptr(slot, 0)
    state = calloc(1, 584 + regions * 32 + 16)
    # One tile can request 4096 * 24 Engram rows and 384 * 3
    # expert matrices in the same independent transfer phase.
    plan = calloc(1, 100000 * 32 + 512 * 128)
    src = calloc(1, size + 1)
    status: i64 = 4
    if ptr_is_null(state) == 0 and ptr_is_null(plan) == 0 and ptr_is_null(src) == 0:
        status = flash_process(ctx, state, h, plan, src, lazy)
        lib = load_ptr(state, 584 + regions * 32)
        if ptr_is_null(lib) == 0:
            dynamic_library_close(lib)
        i: i64 = 0
        while i < count:
            pipeline = load_ptr(state, 72 + 8 * i)
            if ptr_is_null(pipeline) == 0:
                pcc_metal_device_pipeline_release(ctx, pipeline)
            i = i + 1
        i = 0
        while i < regions:
            record = ptr_add(state, 584 + i * 32)
            flash_join(record)
            if ptr_is_null(load_ptr(record, 16)) == 0:
                pcc_metal_device_buffer_release(ctx, load_ptr(record, 16))
            if ptr_is_null(load_ptr(record, 0)) == 0:
                page_free(load_ptr(record, 0), load_i64(record, 8))
            i = i + 1
        i = 0
        while i < 3:
            buffer = load_ptr(state, 8 * i)
            if ptr_is_null(buffer) == 0:
                pcc_metal_device_buffer_release(ctx, buffer)
            i = i + 1
    free(src)
    free(plan)
    free(state)
    pcc_metal_device_close(ctx)
    return status
