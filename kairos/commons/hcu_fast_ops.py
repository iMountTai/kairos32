"""HCU (ROCm/HIP) fast tensor and DeepSpeed ZeRO-1/2 overlap ops."""

from __future__ import annotations

from collections import deque

import torch
import torch.distributed as dist

_ORIG_C_FLATTEN = None
_ORIG_GET_GRAD_NORM_DIRECT = None
_ORIG_ALLREDUCE_AND_COPY = None
_ORIG_REDUCE_IPG_GRADS = None
_ORIG_IPG_EPILOGUE = None
_ORIG_HAS_OVERFLOW = None
_ORIG_ALL_GATHER_DP_GROUPS = None
_ORIG_BACKWARD_PROLOGUE = None
_ORIG_COUNT_USED_PARAMS = None
_ORIG_ZERO_STEP = None
_USED_PARAM_COUNT_CACHE = {}
_INSTALLED = False

_CPU_GLOO_GROUP = None
_ACTIVE_REDUCTION_STREAM = None
_PENDING_ALLGATHER_EVENT = None
_PENDING_ALLGATHER_STREAM = None
_PENDING_STEP_FINITE = None
_PENDING_EMA_D2H_EVENT = None


def is_hcu() -> bool:
    """Return True only on ROCm/HIP (HCU) runtimes; always False on NVIDIA CUDA/CPU."""
    return getattr(torch.version, "hip", None) is not None


def stripe_trainable_params_for_zero(params, world_size: int, named_params=None):
    """Interleave trainable parameters into world_size balanced stripes on HCU (layer-grouped).

    Grouping video+action parameters of the same transformer layer and assigning largest
    tensors first ensures every backward IPG window is evenly balanced across all ranks
    so exact-slice dist.reduce_scatter_tensor runs at 100% packing efficiency with minimal
    residual buffering. Strict no-op outside HCU.
    """
    params = list(params)
    if not is_hcu() or world_size <= 1 or len(params) < world_size * 2:
        return params
    if any(isinstance(p, dict) for p in params):
        return params
    import re
    id_to_name = {}
    if named_params is not None:
        for name, p in named_params:
            id_to_name[id(p)] = name

    def _sort_key(item):
        idx, p = item
        name = id_to_name.get(id(p), "")
        m = re.search(r"blocks\.(\d+)\.", name)
        if m:
            return (1, int(m.group(1)), -p.numel(), idx)
        grp = 2 if "head" in name else 0
        return (grp, 0, -p.numel(), idx)

    ordered = [p for _, p in sorted(enumerate(params), key=_sort_key)]
    stripes = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for p in ordered:
        r = min(range(world_size), key=loads.__getitem__)
        stripes[r].append(p)
        loads[r] += p.numel()
    out = []
    for st in stripes:
        out.extend(st)
    return out


def cpu_allreduce_sum_scalar(val: float) -> float:
    """All-reduce a scalar on a CPU Gloo group without synchronizing GPU streams."""
    global _CPU_GLOO_GROUP
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return float(val)
    if _CPU_GLOO_GROUP is None:
        _CPU_GLOO_GROUP = dist.new_group(backend="gloo")
    t = torch.tensor([float(val)], dtype=torch.float64, device="cpu")
    dist.all_reduce(t, op=dist.ReduceOp.SUM, group=_CPU_GLOO_GROUP)
    return float(t.item())


def cpu_allreduce_sum_scalar_async(val: float):
    """Launch an async CPU Gloo scalar all-reduce."""
    global _CPU_GLOO_GROUP
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return (None, float(val))
    if _CPU_GLOO_GROUP is None:
        _CPU_GLOO_GROUP = dist.new_group(backend="gloo")
    t = torch.tensor([float(val)], dtype=torch.float64, device="cpu")
    work = dist.all_reduce(t, op=dist.ReduceOp.SUM, group=_CPU_GLOO_GROUP, async_op=True)
    return (work, t)


def wait_cpu_allreduce_sum_scalar(handle) -> float:
    work, t = handle
    if work is not None:
        work.wait()
        return float(t.item())
    return float(t)


def set_pending_step_finite(flag_tensor):
    """Register deferred loss-finiteness bool tensor to fold into fast_has_overflow's all_reduce."""
    global _PENDING_STEP_FINITE
    _PENDING_STEP_FINITE = flag_tensor


def register_reduction_stream(stream):
    global _ACTIVE_REDUCTION_STREAM
    _ACTIVE_REDUCTION_STREAM = stream


def get_reduction_stream():
    return _ACTIVE_REDUCTION_STREAM


def get_pending_allgather_event():
    return _PENDING_ALLGATHER_EVENT


def set_pending_ema_d2h_event(ev):
    global _PENDING_EMA_D2H_EVENT
    _PENDING_EMA_D2H_EVENT = ev


def wait_pending_ema_d2h():
    global _PENDING_EMA_D2H_EVENT
    ev = _PENDING_EMA_D2H_EVENT
    if ev is not None:
        torch.cuda.current_stream().wait_event(ev)
        _PENDING_EMA_D2H_EVENT = None


def wait_pending_allgather():
    """Make current GPU stream wait for any in-flight async step-end AllGather/EMA."""
    global _PENDING_ALLGATHER_EVENT, _PENDING_ALLGATHER_STREAM
    ev = _PENDING_ALLGATHER_EVENT
    if ev is not None:
        torch.cuda.current_stream().wait_event(ev)
        _PENDING_ALLGATHER_EVENT = None
        _PENDING_ALLGATHER_STREAM = None


def run_on_async_allgather_stream(fn):
    """Run fn (e.g. sharded EMA update) on the async AllGather stream if active, else inline."""
    global _PENDING_ALLGATHER_EVENT, _PENDING_ALLGATHER_STREAM
    if (is_hcu()) and _PENDING_ALLGATHER_STREAM is not None:
        stream = _PENDING_ALLGATHER_STREAM
        with torch.cuda.stream(stream):
            fn()
        ev = torch.cuda.Event()
        ev.record(stream)
        _PENDING_ALLGATHER_EVENT = ev
    else:
        fn()


def fast_all_gather_dp_groups(
    groups_flat,
    partitioned_param_groups,
    dp_process_group,
    start_alignment_factor,
    allgather_bucket_size,
):
    """Overlap step-end parameter AllGather on reduction_stream with next-step VAE/VLM forward."""
    global _PENDING_ALLGATHER_EVENT, _PENDING_ALLGATHER_STREAM
    stream = _ACTIVE_REDUCTION_STREAM
    if not (is_hcu()) or stream is None or not torch.cuda.is_available():
        return _ORIG_ALL_GATHER_DP_GROUPS(
            groups_flat,
            partitioned_param_groups,
            dp_process_group,
            start_alignment_factor,
            allgather_bucket_size,
        )

    compute_stream = torch.cuda.current_stream()
    stream.wait_stream(compute_stream)
    with torch.cuda.stream(stream):
        res = _ORIG_ALL_GATHER_DP_GROUPS(
            groups_flat,
            partitioned_param_groups,
            dp_process_group,
            start_alignment_factor,
            allgather_bucket_size,
        )
        ev = torch.cuda.Event()
        ev.record(stream)
    _PENDING_ALLGATHER_EVENT = ev
    _PENDING_ALLGATHER_STREAM = stream
    return res


def fast_allreduce_and_copy(
    self,
    small_bucket,
    communication_data_type,
    rank=None,
    log=None,
    divide=True,
    process_group=None,
):
    """Order non-contiguous ZeRO-1 buckets on reduction_stream without device sync."""
    stream = getattr(self, "reduction_stream", None)
    if (
        not (is_hcu())
        or not getattr(self, "overlap_comm", False)
        or getattr(self, "partition_gradients", False)
        or getattr(self, "contiguous_gradients", False)
        or stream is None
        or rank is not None
        or not small_bucket
        or getattr(self, "sequence_parallel_size", 1) > 1
    ):
        return _ORIG_ALLREDUCE_AND_COPY(
            self,
            small_bucket,
            communication_data_type,
            rank=rank,
            log=log,
            divide=divide,
            process_group=process_group,
        )

    stream.wait_stream(torch.cuda.current_stream())
    self._clear_previous_reduced_grads()
    with torch.cuda.stream(stream):
        for tensor in small_bucket:
            tensor.record_stream(stream)
        reduced = self.allreduce_bucket(
            small_bucket,
            communication_data_type,
            rank=None,
            log=log,
            divide=divide,
            process_group=self.dp_process_group if process_group is None else process_group,
        )
        for buf, synced in zip(small_bucket, self.unflatten(reduced, small_bucket)):
            buf.copy_(synced)


def _hcu_get_rs_buf(self, tag, ring_slot, tot_numel, dtype, dev, min_alloc=0):
    ring_evs = self._hcu_ring_evs
    key = (tag, ring_slot, dtype, dev)
    cache = getattr(self, "_hcu_static_flat_bufs", None)
    if cache is None:
        cache = {}
        self._hcu_static_flat_bufs = cache
    buf = cache.get(key)
    if buf is None or buf.numel() < tot_numel:
        prev_ev = ring_evs[ring_slot]
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()
        alloc_size = max(tot_numel, min_alloc)
        buf = torch.zeros(alloc_size, dtype=dtype, device=dev)
        cache[key] = buf
    return buf.narrow(0, 0, tot_numel)


def _hcu_dispatch_rs_chunk(self, dt, dev, chunk, flush_all=False):
    """Dispatch one exact-slice symmetric dist.reduce_scatter_tensor of size chunk per rank."""
    stream = self.reduction_stream
    compute_stream = torch.cuda.current_stream()
    pg = self.dp_process_group
    my_rank = dist.get_rank(group=pg)
    world_size = dist.get_world_size(group=pg)
    grad_avg = getattr(self, "gradient_average", True)
    inv_world = 1.0 / float(world_size)

    ring = 2
    max_inflight = 8
    ring_evs = getattr(self, "_hcu_ring_evs", None)
    if ring_evs is None or len(ring_evs) != ring:
        ring_evs = [None] * ring
        self._hcu_ring_evs = ring_evs
    ring_slot = getattr(self, "_hcu_ring_slot", 0) % ring
    self._hcu_ring_slot = (ring_slot + 1) % ring

    inflight = getattr(self, "_hcu_inflight_buckets", None)
    if inflight is None:
        inflight = deque()
        self._hcu_inflight_buckets = inflight
    while inflight and inflight[0][0].query():
        _, old_params = inflight.popleft()
        for item in old_params:
            param = item[0] if isinstance(item, tuple) else item
            self.clear_grad_attribute(param)
    while len(inflight) >= max_inflight:
        old_ev, old_params = inflight.popleft()
        if not old_ev.query():
            old_ev.synchronize()
        for item in old_params:
            param = item[0] if isinstance(item, tuple) else item
            self.clear_grad_attribute(param)

    # Pre-size static buffers on compute_stream (zero cross-stream allocator fragmentation)
    in_buf = _hcu_get_rs_buf(self, "rs_in", ring_slot, world_size * chunk, dt, dev, min_alloc=world_size * 40_000_000)
    out_chunk = _hcu_get_rs_buf(self, "rs_out", ring_slot, chunk, dt, dev, min_alloc=40_000_000)

    queues = self._hcu_rs_queues[dt]
    qlen = self._hcu_rs_qlen[dt]
    cur_nonowned = []
    use_raw_bf16 = (dt == torch.bfloat16)

    if use_raw_bf16:
        in_base = in_buf.data_ptr()
        out_base = out_chunk.data_ptr()
        p_srcs, p_dsts, p_nums = [], [], []
        u_srcs, u_dsts, u_nums = [], [], []
        for dst in range(world_size):
            q = queues[dst]
            need = qlen[dst] if flush_all else chunk
            buf_off = dst * chunk
            out_off = 0
            while need > 0 and q:
                entry = q[0]
                param_obj, g_flat, g_ptr, g_off, g_rem, dst_g_flat, dst_ptr, is_nonowned = entry
                take = g_rem if g_rem <= need else need
                p_srcs.append(g_ptr + (g_off << 1))
                p_dsts.append(in_base + (buf_off << 1))
                p_nums.append(take)
                if dst == my_rank and dst_ptr != 0:
                    u_srcs.append(out_base + (out_off << 1))
                    u_dsts.append(dst_ptr + (g_off << 1))
                    u_nums.append(take)
                buf_off += take
                out_off += take
                need -= take
                qlen[dst] -= take
                if take == g_rem:
                    q.popleft()
                    if is_nonowned:
                        cur_nonowned.append((param_obj, g_flat))
                else:
                    entry[3] = g_off + take
                    entry[4] = g_rem - take

        stream.wait_stream(compute_stream)
        if ring_evs[ring_slot] is not None:
            stream.wait_event(ring_evs[ring_slot])

        from kairos.commons.hcu_gfx936_kernels import fused_pack_scale_raw_bf16

        meta_slot = getattr(self, "_hcu_pack_meta_slot", 0)
        self._hcu_pack_meta_slot = (meta_slot + 1) & 31

        with torch.cuda.stream(stream):
            if p_srcs:
                fused_pack_scale_raw_bf16(p_srcs, p_dsts, p_nums, dev, inv_world=inv_world, apply_scale=grad_avg, slot=meta_slot)
            elif grad_avg:
                in_buf.mul_(inv_world)
            dist.reduce_scatter_tensor(out_chunk, in_buf, op=dist.ReduceOp.SUM, group=pg)
            if u_srcs:
                fused_pack_scale_raw_bf16(u_srcs, u_dsts, u_nums, dev, inv_world=1.0, apply_scale=False, slot=meta_slot + 32)
    else:
        pack_dsts, pack_srcs, unpack_dsts, unpack_srcs = [], [], [], []
        for dst in range(world_size):
            q = queues[dst]
            need = qlen[dst] if flush_all else chunk
            buf_off = dst * chunk
            out_off = 0
            while need > 0 and q:
                entry = q[0]
                param_obj, g_flat, _, g_off, g_rem, dst_g_flat, _, is_nonowned = entry
                take = g_rem if g_rem <= need else need
                pack_dsts.append(in_buf.narrow(0, buf_off, take))
                pack_srcs.append(g_flat.narrow(0, g_off, take))
                if dst == my_rank and dst_g_flat is not None:
                    unpack_dsts.append(dst_g_flat.narrow(0, g_off, take))
                    unpack_srcs.append(out_chunk.narrow(0, out_off, take))
                buf_off += take
                out_off += take
                need -= take
                qlen[dst] -= take
                if take == g_rem:
                    q.popleft()
                    if is_nonowned:
                        cur_nonowned.append((param_obj, g_flat))
                else:
                    entry[3] = g_off + take
                    entry[4] = g_rem - take

        stream.wait_stream(compute_stream)
        if ring_evs[ring_slot] is not None:
            stream.wait_event(ring_evs[ring_slot])

        with torch.cuda.stream(stream):
            if pack_dsts:
                torch._foreach_copy_(pack_dsts, pack_srcs)
            if grad_avg:
                in_buf.mul_(inv_world)
            dist.reduce_scatter_tensor(out_chunk, in_buf, op=dist.ReduceOp.SUM, group=pg)
            if unpack_dsts:
                torch._foreach_copy_(unpack_dsts, unpack_srcs)

    ev = torch.cuda.Event()
    ev.record(stream)
    ring_evs[ring_slot] = ev
    inflight.append((ev, cur_nonowned))


def fast_reduce_ipg_grads(self, comm_dtype=None, _skip_dispatch=False):
    """Fast ZeRO-1/2 non-contiguous IPG reduction on reduction_stream:
    - Exact-slice symmetric dist.reduce_scatter_tensor across striped parameters (100% packing efficiency)
    - Fused torch._foreach_copy_ pack/unpack eliminating per-tensor D2D dispatch bubbles on stream 0
    - Compact ring=2 static buffers + lazy non-blocking event release (zero allocator retries)
    """
    stream = getattr(self, "reduction_stream", None)
    if (
        not (is_hcu())
        or (not getattr(self, "partition_gradients", False) and not (self.is_gradient_accumulation_boundary() if callable(self.is_gradient_accumulation_boundary) else bool(self.is_gradient_accumulation_boundary)))
        or getattr(self, "contiguous_gradients", False)
        or not getattr(self, "overlap_comm", False)
        or getattr(self, "cpu_offload", False)
        or stream is None
        or getattr(self, "sequence_parallel_size", 1) > 1
    ):
        return _ORIG_REDUCE_IPG_GRADS(self) if comm_dtype is None else _ORIG_REDUCE_IPG_GRADS(self, comm_dtype=comm_dtype)

    from deepspeed.runtime.zero.stage_1_and_2 import sort_dtypes

    dtypes = sort_dtypes(self.ipg_buckets.keys()) if comm_dtype is None else [comm_dtype]
    pg = self.dp_process_group
    my_rank = dist.get_rank(group=pg)
    world_size = dist.get_world_size(group=pg)
    _use_ga_attr = getattr(self, "use_grad_accum_attribute", False)

    if not hasattr(self, "_hcu_rs_queues"):
        self._hcu_rs_queues = {}
        self._hcu_rs_qlen = {}
        self._hcu_rs_devs = {}

    if not hasattr(self, "_hcu_ring_evs") or len(self._hcu_ring_evs) != 2:
        self._hcu_ring_evs = [None, None]
        self._hcu_ring_slot = 0

    for dt in dtypes:
        bucket = self.ipg_buckets[dt]
        if not bucket.params:
            continue
        dev = bucket.grads[0].device
        g_dt = bucket.grads[0].dtype
        if dt not in self._hcu_rs_queues:
            self._hcu_rs_queues[dt] = [deque() for _ in range(world_size)]
            self._hcu_rs_qlen[dt] = [0] * world_size
        self._hcu_rs_devs[dt] = dev
        queues = self._hcu_rs_queues[dt]
        qlen = self._hcu_rs_qlen[dt]
        shared_params = []

        for (g_idx, p_idx, pid), g in zip(bucket.params, bucket.grads):
            pids = self.param_to_partition_ids[g_idx][pid]
            param_obj = self.bit16_groups[g_idx][p_idx]
            n = g.numel()
            self.params_already_reduced[pid] = True
            if n == 0:
                continue
            if len(pids) == 1 and world_size > 1:
                d = pids[0]
                g_flat = g.view(-1) if g.is_contiguous() else g.contiguous().view(-1)
                is_nonowned = not self.is_param_in_current_partition[pid]
                dst_g_flat = None
                if d == my_rank:
                    dst_g = self.get_param_gradient_attribute(param_obj) if _use_ga_attr else g
                    if dst_g is None:
                        dst_g = g
                    dst_g_flat = dst_g.view(-1) if dst_g.is_contiguous() else g_flat
                queues[d].append([param_obj, g_flat, g_flat.data_ptr(), 0, n, dst_g_flat, (dst_g_flat.data_ptr() if dst_g_flat is not None else 0), is_nonowned])
                qlen[d] += n
            else:
                shared_params.append((pids, param_obj, g, pid))
        bucket.clear()

        if shared_params:
            sh_tot = sum(g.numel() for _, _, g, _ in shared_params)
            ring_slot = self._hcu_ring_slot % 2
            buf = _hcu_get_rs_buf(self, "sh", ring_slot, sh_tot, dt, dev, min_alloc=max(sh_tot, 1_000_000))
            pack_dsts, pack_srcs = [], []
            off = 0
            for _, _, g, _ in shared_params:
                n = g.numel()
                pack_dsts.append(buf.narrow(0, off, n))
                pack_srcs.append(g.view(-1) if g.is_contiguous() else g.contiguous().view(-1))
                off += n
            stream.wait_stream(torch.cuda.current_stream())
            if self._hcu_ring_evs[ring_slot] is not None:
                stream.wait_event(self._hcu_ring_evs[ring_slot])
            with torch.cuda.stream(stream):
                if pack_dsts:
                    torch._foreach_copy_(pack_dsts, pack_srcs)
                if getattr(self, "gradient_average", True):
                    buf.mul_(1.0 / float(world_size))
                dist.all_reduce(buf, group=pg)
                unpack_dsts, unpack_srcs = [], []
                off = 0
                for pids, param_obj, g, _ in shared_params:
                    n = g.numel()
                    if my_rank in pids:
                        dst_g = self.get_param_gradient_attribute(param_obj) if _use_ga_attr else g
                        if dst_g is None:
                            dst_g = g
                        if dst_g.is_contiguous():
                            unpack_dsts.append(dst_g.view(-1))
                            unpack_srcs.append(buf.narrow(0, off, n))
                        else:
                            unpack_dsts.append(dst_g)
                            unpack_srcs.append(buf.narrow(0, off, n).view_as(dst_g))
                    off += n
                if unpack_dsts:
                    torch._foreach_copy_(unpack_dsts, unpack_srcs)
            ev = torch.cuda.Event()
            ev.record(stream)
            self._hcu_ring_evs[ring_slot] = ev
            inflight = getattr(self, "_hcu_inflight_buckets", None)
            if inflight is None:
                inflight = deque()
                self._hcu_inflight_buckets = inflight
            sh_nonowned = [(p, g) for _, p, g, pid in shared_params if not self.is_param_in_current_partition[pid]]
            inflight.append((ev, sh_nonowned))

        # Dispatch exact-slice symmetric reduce_scatter_tensor whenever all ranks have >= 16M elems ready
        chunk_min = 28_000_000
        chunk_max = 40_000_000
        while (not _skip_dispatch) and min(qlen) >= chunk_min:
            chunk = min(min(qlen), chunk_max)
            if my_rank == 0 and not getattr(self, "_hcu_logged_reduce_cfg", False):
                self._hcu_logged_reduce_cfg = True
                print(
                    f"[HCU-ZERO] mode=exact_reduce_scatter_tensor partition_grads={getattr(self, 'partition_gradients', None)} "
                    f"comm_dt={dt} g_dt={g_dt} ring=2 chunk={chunk} eff=100.0% qlen_min={min(qlen)} qlen_max={max(qlen)}",
                    flush=True,
                )
            _hcu_dispatch_rs_chunk(self, dt, dev, chunk, flush_all=False)


def fast_independent_gradient_partition_epilogue(self):
    """Flush residual exact-slice RS queues and drain reduction_stream via events."""
    stream = getattr(self, "reduction_stream", None)
    if not (is_hcu()) or not getattr(self, "overlap_comm", False) or stream is None:
        return _ORIG_IPG_EPILOGUE(self)

    fast_reduce_ipg_grads(self, _skip_dispatch=True)

    # Flush all residual queued gradients in minimal symmetric reduce_scatter_tensor calls
    rs_queues = getattr(self, "_hcu_rs_queues", None)
    if rs_queues:
        for dt in list(rs_queues.keys()):
            qlen = self._hcu_rs_qlen[dt]
            rem_max = max(qlen, default=0)
            if rem_max > 0:
                dev = self._hcu_rs_devs[dt]
                while min(qlen) >= 40_000_000:
                    _hcu_dispatch_rs_chunk(self, dt, dev, 40_000_000, flush_all=False)
                rem_max = max(qlen, default=0)
                if rem_max > 0:
                    _hcu_dispatch_rs_chunk(self, dt, dev, rem_max, flush_all=True)

    for i in range(len(self.params_already_reduced)):
        self.params_already_reduced[i] = False

    inflight = getattr(self, "_hcu_inflight_buckets", None)
    if inflight:
        last_ev = inflight[-1][0]
        torch.cuda.current_stream().wait_event(last_ev)
        if not last_ev.query():
            last_ev.synchronize()
        while inflight:
            _, done_params = inflight.popleft()
            for item in done_params:
                param = item[0] if isinstance(item, tuple) else item
                self.clear_grad_attribute(param)
    else:
        torch.cuda.current_stream().wait_stream(stream)
    self._clear_previous_reduced_grads()

    if self.cpu_offload is False:
        for i, _ in enumerate(self.bit16_groups):
            if i not in self.all_grad_tensors or self.all_grad_tensors[i] is None:
                self.all_grad_tensors[i] = self.get_all_grad_tensors(
                    self.params_in_partition[i],
                    dtype=self.gradient_accumulation_dtype,
                )
            else:
                avg_new = self.get_all_grad_tensors(
                    self.params_in_partition[i],
                    dtype=self.gradient_accumulation_dtype,
                )
                if self.all_grad_tensors[i]:
                    torch._foreach_add_(self.all_grad_tensors[i], avg_new)
            if (self.is_gradient_accumulation_boundary() if callable(self.is_gradient_accumulation_boundary) else bool(self.is_gradient_accumulation_boundary)):
                self.averaged_gradients[i] = self.get_flat_partition(
                    self.params_in_partition[i],
                    self.first_offset[i],
                    self.partition_size[i],
                    dtype=self.gradient_accumulation_dtype,
                    device=torch.cuda.current_device(),
                    param_group_idx=i,
                    return_tensor_list=True,
                )
                self.all_grad_tensors[i] = None

    self._release_ipg_buffers()
    if hasattr(self, '_clear_param_grad_only'):
        self._clear_param_grad_only()
    else:
        self.zero_grad(set_to_none=True)
    self._epilogue_ran_this_backward = True


def fast_has_overflow(self, partition_gradients=True):
    """Fused batched _foreach_norm overflow check + global L2 norm precompute."""
    self._hcu_cached_grad_norm = None
    if (
        not (is_hcu())
        or not getattr(self, "averaged_gradients", None)
        or getattr(self, "cpu_offload", False)
        or getattr(self, "has_moe_layers", False)
        or getattr(self, "model_parallel_rank", 0) != 0
        or len(self.bit16_groups) != 1
    ):
        return _ORIG_HAS_OVERFLOW(self, partition_gradients=partition_gradients)

    grads = self.averaged_gradients.get(0, None)
    if not grads:
        return _ORIG_HAS_OVERFLOW(self, partition_gradients=partition_gradients)

    valid_grads = [g.detach() for g in grads if g is not None]
    global _PENDING_STEP_FINITE
    if valid_grads:
        total_norm_sq = torch.stack(torch._foreach_norm(valid_grads, ord=2)).float().square().sum()
    else:
        total_norm_sq = torch.tensor(0.0, dtype=torch.float32, device=self.device)
    _sf = _PENDING_STEP_FINITE
    _PENDING_STEP_FINITE = None
    if _sf is not None:
        total_norm_sq = torch.where(_sf, total_norm_sq, torch.full_like(total_norm_sq, float("inf")))

    dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self.dp_process_group)
    self._model_parallel_all_reduce(tensor=total_norm_sq, op=dist.ReduceOp.SUM)
    val = float(total_norm_sq.item())
    is_overflow = not (val == val and val < float("inf"))
    if not is_overflow:
        import math
        self._hcu_cached_grad_norm = total_norm_sq.sqrt()
        self._hcu_cached_grad_norm_float = math.sqrt(val)
        self._hcu_cached_grad_count = len(valid_grads)
    else:
        self._hcu_cached_grad_norm_float = None
    return is_overflow


def fast_flatten_dense_tensors(tensors):
    """Avoid slow torch.cat on many BF16 tensors on ROCm by pre-allocating a flat buffer."""
    n_tensors = len(tensors)
    if n_tensors == 0:
        return _ORIG_C_FLATTEN(tensors)
    if n_tensors == 1:
        return tensors[0].contiguous().view(-1)

    first = tensors[0]
    dev, dtype = first.device, first.dtype
    if dev.type == "cuda" and all(t.device == dev and t.dtype == dtype for t in tensors):
        flat = torch.empty(sum(t.numel() for t in tensors), dtype=dtype, device=dev)
        offset = 0
        for t in tensors:
            numel = t.numel()
            if numel:
                flat.narrow(0, offset, numel).copy_(t.contiguous().view(-1))
                offset += numel
        return flat
    return _ORIG_C_FLATTEN(tensors)


def fast_get_grad_norm_direct(self, gradients, params, norm_type=2):
    """Batched _foreach_norm replacement; reuses norm cached by fast_has_overflow when valid."""
    cached = getattr(self, "_hcu_cached_grad_norm", None)
    if cached is not None and float(norm_type) == 2.0:
        self._hcu_cached_grad_norm = None
        if not getattr(self, "overflow", False):
            n_valid = sum(
                1
                for g, p in zip(gradients, params)
                if g is not None
                and not getattr(p, "ds_pipe_replicated", False)
                and not getattr(p, "pipe_replicated", False)
            )
            if n_valid == getattr(self, "_hcu_cached_grad_count", -1):
                return cached

    if (
        float(norm_type) != 2.0
        or getattr(self, "has_moe_layers", False)
        or getattr(self, "cpu_offload", False)
    ):
        return _ORIG_GET_GRAD_NORM_DIRECT(self, gradients, params, norm_type=norm_type)

    from deepspeed.runtime.utils import is_model_parallel_parameter

    valid_grads = [
        g.detach()
        for g, p in zip(gradients, params)
        if g is not None
        and not getattr(p, "ds_pipe_replicated", False)
        and not getattr(p, "pipe_replicated", False)
        and (self.model_parallel_rank == 0 or is_model_parallel_parameter(p))
    ]
    if valid_grads:
        total_norm = torch.stack(torch._foreach_norm(valid_grads, ord=2)).float().square().sum()
    else:
        total_norm = torch.tensor(0.0, dtype=torch.float32, device=self.device)

    dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=self.dp_process_group)
    self._model_parallel_all_reduce(tensor=total_norm, op=dist.ReduceOp.SUM)
    if getattr(self, "overflow", False):
        return torch.tensor(0.0, dtype=torch.float32, device=self.device)
    return total_norm ** 0.5


def fast_count_used_parameters_in_backward(params):
    """Cache constant used-parameter count on HCU to eliminate ~54 ms/step view_as CPU bubble in DS 0.19.x."""
    key = (id(params), len(params))
    entry = _USED_PARAM_COUNT_CACHE.get(key)
    if entry is not None and entry[1] >= 2:
        return entry[0]
    cnt = _ORIG_COUNT_USED_PARAMS(params)
    if cnt > 0:
        if entry is not None and entry[0] == cnt:
            _USED_PARAM_COUNT_CACHE[key] = (cnt, entry[1] + 1)
            if entry[1] + 1 == 2 and (not dist.is_initialized() or dist.get_rank() == 0):
                print(f"[fast-ops] cached count_used_parameters_in_backward={cnt}/{len(params)}", flush=True)
        else:
            _USED_PARAM_COUNT_CACHE[key] = (cnt, 1)
    return cnt


def _fast_backward_prologue(self, *args, **kwargs):
    # Fix upstream DeepSpeed 0.17.x ZeRO-1 + overlap_comm + GA>1 bug (dual 0.17.x / 0.19.x signature):
    opt = getattr(self, "optimizer", None)
    if opt is not None and hasattr(opt, "is_gradient_accumulation_boundary") and not callable(opt.is_gradient_accumulation_boundary):
        opt.is_gradient_accumulation_boundary = self.is_gradient_accumulation_boundary()
    return _ORIG_BACKWARD_PROLOGUE(self, *args, **kwargs)



def fast_zero_step(self, closure=None):
    if (
        not is_hcu()
        or closure is not None
        or getattr(self, "cpu_offload", False)
        or getattr(self, "zenflow", False)
        or getattr(self, "torch_autocast_gradscaler", None)
        or len(getattr(self, "bit16_groups", ())) != 1
        or not isinstance(getattr(self, "optimizer", None), torch.optim.AdamW)
        or len(self.optimizer.param_groups) != 1
    ):
        return _ORIG_ZERO_STEP(self, closure=closure)

    pg = self.optimizer.param_groups[0]
    if pg.get("amsgrad", False) or pg.get("maximize", False) or pg.get("capturable", False):
        return _ORIG_ZERO_STEP(self, closure=closure)

    fp32_partition = self.single_partition_of_fp32_groups[0]
    if (
        fp32_partition.dtype != torch.float32
        or self._get_preflattened_grad_partition(0) is not None
    ):
        return _ORIG_ZERO_STEP(self, closure=closure)

    opt_state = self.optimizer.state[fp32_partition]
    _need_lazy_link = False
    if len(opt_state) == 0:
        _step_dev = fp32_partition.device if pg.get("fused", False) else torch.device("cpu")
        opt_state["step"] = torch.zeros((), dtype=torch.float32, device=_step_dev)
        opt_state["exp_avg"] = torch.zeros_like(fp32_partition, memory_format=torch.preserve_format)
        opt_state["exp_avg_sq"] = torch.zeros_like(fp32_partition, memory_format=torch.preserve_format)
        _need_lazy_link = True
    elif "exp_avg" not in opt_state or "exp_avg_sq" not in opt_state or "step" not in opt_state:
        return _ORIG_ZERO_STEP(self, closure=closure)

    grads = self.averaged_gradients.get(0, None)
    partition_id = dist.get_rank(group=self.real_dp_process_group[0])
    bit16_partition = self.parallel_partitioned_bit16_groups[0][partition_id]
    if not grads or bit16_partition.dtype != torch.bfloat16:
        return _ORIG_ZERO_STEP(self, closure=closure)

    from deepspeed.runtime.zero.stage_1_and_2 import (
        INITIAL_MICRO_STEP_ID,
        OPTIMIZER_TIMERS,
        OPTIMIZER_GRADIENTS_TIMER,
        OPTIMIZER_STEP_TIMER,
        OPTIMIZER_ALLGATHER_TIMER,
        all_gather_dp_groups,
    )
    from kairos.commons.hcu_gfx936_kernels import fused_zero_adamw_bf16

    self.micro_step_id = INITIAL_MICRO_STEP_ID
    if not self.compute_grad_norm:
        self._global_grad_norm = None

    if self.check_grad_overflow:
        self.check_overflow(partition_gradients=self.partition_gradients)

    prev_scale = self.loss_scale
    self._update_scale(self.overflow)
    if not self.overflow and hasattr(self, "_commit_muon_momentum"):
        self._commit_muon_momentum()
    if self.overflow:
        self.zero_grad(set_to_none=True)
        self._release_preflattened_grad_buffers()
        for k in self.averaged_gradients.keys():
            self.averaged_gradients[k] = None
            self.all_grad_tensors[k] = None
        for timer in OPTIMIZER_TIMERS:
            self.timers(timer).start()
            self.timers(timer).stop()
        return

    scaled_global_grad_norm = None
    gnorm_float = getattr(self, "_hcu_cached_grad_norm_float", None)
    if self.compute_grad_norm:
        scaled_global_grad_norm = self.scaled_global_norm()
        self._global_grad_norm = scaled_global_grad_norm / prev_scale

    self.timers(OPTIMIZER_GRADIENTS_TIMER).start()
    self.free_grad_in_param_list(self.params_not_in_partition[0])

    loss_scale_f = float(self.loss_scale)
    combined_scale = loss_scale_f
    if self.clip_grad > 0.0:
        gn = float(gnorm_float) if gnorm_float is not None else float(scaled_global_grad_norm.item())
        clip = ((gn / loss_scale_f) + 1e-6) / float(self.clip_grad)
        if clip < 1.0:
            clip = 1.0
        combined_scale = clip * loss_scale_f
    inv_scale = 1.0 / combined_scale

    step_tensor = opt_state["step"]
    py_step = getattr(self, "_hcu_adamw_step", None)
    if py_step is None:
        py_step = int(step_tensor.item())
    py_step += 1
    self._hcu_adamw_step = py_step
    step_tensor.add_(1.0)

    lr = float(pg["lr"].item() if torch.is_tensor(pg["lr"]) else pg["lr"])
    beta1, beta2 = pg["betas"]
    eps = float(pg["eps"])
    wd = float(pg["weight_decay"])

    self.timers(OPTIMIZER_GRADIENTS_TIMER).stop()
    self.timers(OPTIMIZER_STEP_TIMER).start()

    wait_pending_ema_d2h()
    slot = py_step & 1
    ok = fused_zero_adamw_bf16(
        grads=grads,
        p32=fp32_partition.data,
        exp_avg=opt_state["exp_avg"],
        exp_avg_sq=opt_state["exp_avg_sq"],
        p16=bit16_partition.data,
        inv_scale=inv_scale,
        lr=lr,
        beta1=float(beta1),
        beta2=float(beta2),
        eps=eps,
        weight_decay=wd,
        step_t=py_step,
        slot=slot,
    )
    if not ok:
        self._hcu_adamw_step = py_step - 1
        step_tensor.sub_(1.0)
        return _ORIG_ZERO_STEP(self, closure=closure)

    if not getattr(self, "_hcu_logged_fused_adamw", False):
        self._hcu_logged_fused_adamw = True
        if partition_id == 0:
            print(
                f"[HCU-OPT] zero-copy direct-ptrs fused Triton AdamW active "
                f"(part_size={fp32_partition.numel():,}, n_grads={len(grads)}, step={py_step})",
                flush=True,
            )

    if _need_lazy_link and hasattr(self, "_lazy_init_hp_params_optimizer_state"):
        self._lazy_init_hp_params_optimizer_state()
    self.free_grad_in_param_list(self.params_in_partition[0])
    self._release_preflattened_grad_buffers(0)
    self.averaged_gradients[0] = None
    self.all_grad_tensors[0] = None
    self.timers(OPTIMIZER_STEP_TIMER).stop()

    self.timers(OPTIMIZER_ALLGATHER_TIMER).start()
    all_gather_dp_groups(
        groups_flat=self.bit16_groups_flat,
        partitioned_param_groups=self.parallel_partitioned_bit16_groups,
        dp_process_group=self.real_dp_process_group,
        start_alignment_factor=self.nccl_start_alignment_factor,
        allgather_bucket_size=self.allgather_bucket_size,
    )
    self.timers(OPTIMIZER_ALLGATHER_TIMER).stop()

    self._update_model_bit16_weights(0)
    self.timers.log(OPTIMIZER_TIMERS)
    return


def install():
    """Install HCU-specific runtime patches; strict no-op on NVIDIA CUDA / CPU."""
    global _ORIG_C_FLATTEN, _ORIG_GET_GRAD_NORM_DIRECT, _ORIG_ALLREDUCE_AND_COPY
    global _ORIG_REDUCE_IPG_GRADS, _ORIG_IPG_EPILOGUE, _ORIG_HAS_OVERFLOW, _ORIG_ALL_GATHER_DP_GROUPS, _ORIG_BACKWARD_PROLOGUE, _ORIG_COUNT_USED_PARAMS, _ORIG_ZERO_STEP
    global _INSTALLED
    if _INSTALLED or not is_hcu():
        return
    import os as _os
    _os.environ.setdefault("TORCH_NCCL_HIGH_PRIORITY", "1")
    try:
        import datetime as _dt
        import torch.distributed.constants as _dist_const
        _t1800 = _dt.timedelta(seconds=1800)
        if getattr(_dist_const, 'default_pg_timeout', _t1800) < _t1800:
            _dist_const.default_pg_timeout = _t1800
        if hasattr(_dist_const, 'default_pg_nccl_timeout') and _dist_const.default_pg_nccl_timeout < _t1800:
            _dist_const.default_pg_nccl_timeout = _t1800
    except Exception:
        pass
    _ORIG_C_FLATTEN = torch._C._nn.flatten_dense_tensors
    torch._utils._flatten_dense_tensors = fast_flatten_dense_tensors
    try:
        torch._C._nn.flatten_dense_tensors = fast_flatten_dense_tensors
    except Exception:
        pass
    try:
        import deepspeed.runtime.zero.stage_1_and_2 as ds_z12

        ds_z12._flatten_dense_tensors = fast_flatten_dense_tensors
        _ORIG_GET_GRAD_NORM_DIRECT = ds_z12.DeepSpeedZeroOptimizer.get_grad_norm_direct
        ds_z12.DeepSpeedZeroOptimizer.get_grad_norm_direct = fast_get_grad_norm_direct
        _ORIG_ALLREDUCE_AND_COPY = ds_z12.DeepSpeedZeroOptimizer.allreduce_and_copy
        ds_z12.DeepSpeedZeroOptimizer.allreduce_and_copy = fast_allreduce_and_copy
        _ORIG_REDUCE_IPG_GRADS = ds_z12.DeepSpeedZeroOptimizer.reduce_ipg_grads
        ds_z12.DeepSpeedZeroOptimizer.reduce_ipg_grads = fast_reduce_ipg_grads
        _ORIG_IPG_EPILOGUE = ds_z12.DeepSpeedZeroOptimizer.independent_gradient_partition_epilogue
        ds_z12.DeepSpeedZeroOptimizer.independent_gradient_partition_epilogue = (
            fast_independent_gradient_partition_epilogue
        )
        _ORIG_HAS_OVERFLOW = ds_z12.DeepSpeedZeroOptimizer.has_overflow
        ds_z12.DeepSpeedZeroOptimizer.has_overflow = fast_has_overflow
        _ORIG_ALL_GATHER_DP_GROUPS = ds_z12.all_gather_dp_groups
        ds_z12.all_gather_dp_groups = fast_all_gather_dp_groups
        _ORIG_ZERO_STEP = ds_z12.DeepSpeedZeroOptimizer.step
        ds_z12.DeepSpeedZeroOptimizer.step = fast_zero_step
        if hasattr(ds_z12, 'count_used_parameters_in_backward'):
            _ORIG_COUNT_USED_PARAMS = ds_z12.count_used_parameters_in_backward
            ds_z12.count_used_parameters_in_backward = fast_count_used_parameters_in_backward
        import deepspeed.runtime.engine as ds_eng
        if hasattr(ds_eng.DeepSpeedEngine, '_backward_prologue'):
            _ORIG_BACKWARD_PROLOGUE = ds_eng.DeepSpeedEngine._backward_prologue
            ds_eng.DeepSpeedEngine._backward_prologue = _fast_backward_prologue
    except Exception:
        pass
    _INSTALLED = True
