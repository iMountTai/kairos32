"""HCU (ROCm/HIP) fast tensor and DeepSpeed ZeRO-1/2 overlap ops."""

from __future__ import annotations

import os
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
_INSTALLED = False

_CPU_GLOO_GROUP = None
_ACTIVE_REDUCTION_STREAM = None
_PENDING_ALLGATHER_EVENT = None
_PENDING_ALLGATHER_STREAM = None


def is_hcu() -> bool:
    """Return True only on ROCm/HIP (HCU) runtimes; always False on NVIDIA CUDA/CPU."""
    return getattr(torch.version, "hip", None) is not None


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


def register_reduction_stream(stream):
    global _ACTIVE_REDUCTION_STREAM
    _ACTIVE_REDUCTION_STREAM = stream


def get_reduction_stream():
    return _ACTIVE_REDUCTION_STREAM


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


def fast_reduce_ipg_grads(self, comm_dtype=None):
    """Fast ZeRO-2 non-contiguous IPG reduction on reduction_stream:
    - Uses stream.wait_stream instead of device sync
    - Per-partition dist.reduce copying back only the owned shard
    - Default-stream static flat buffer + 1-bucket event release (zero allocator pool fragmentation)
    """
    stream = getattr(self, "reduction_stream", None)
    if (
        not (is_hcu())
        or not getattr(self, "partition_gradients", False)
        or getattr(self, "contiguous_gradients", False)
        or not getattr(self, "overlap_comm", False)
        or getattr(self, "cpu_offload", False)
        or stream is None
        or getattr(self, "sequence_parallel_size", 1) > 1
    ):
        return _ORIG_REDUCE_IPG_GRADS(self, comm_dtype=comm_dtype)

    from deepspeed.runtime.zero.stage_1_and_2 import sort_dtypes

    dtypes = sort_dtypes(self.ipg_buckets.keys()) if comm_dtype is None else [comm_dtype]
    compute_stream = torch.cuda.current_stream()
    pg = self.dp_process_group
    my_rank = dist.get_rank(group=pg)
    world_size = dist.get_world_size(group=pg)

    def _get_static_buf(tot_numel, dtype, dev):
        key = (dtype, dev)
        cache = getattr(self, "_hcu_static_flat_bufs", None)
        if cache is None:
            cache = {}
            self._hcu_static_flat_bufs = cache
        buf = cache.get(key)
        if buf is None or buf.numel() < tot_numel:
            alloc_size = max(tot_numel, int(getattr(self, "reduce_bucket_size", 100_000_000)))
            buf = torch.empty(alloc_size, dtype=dtype, device=dev)
            cache[key] = buf
        return buf.narrow(0, 0, tot_numel)

    def _pack_into(grads_list, dst_buf):
        offset = 0
        for g in grads_list:
            n = g.numel()
            if n:
                dst_buf.narrow(0, offset, n).copy_(g.contiguous().view(-1))
                offset += n
        return dst_buf

    inflight = getattr(self, "_hcu_inflight_buckets", None)
    if inflight is None:
        inflight = deque()
        self._hcu_inflight_buckets = inflight
    while inflight:
        old_ev, old_params = inflight.popleft()
        if not old_ev.query():
            old_ev.synchronize()
        for param in old_params:
            self.clear_grad_attribute(param)

    # Pre-size static buffers on compute_stream before entering reduction_stream
    for dt in dtypes:
        bucket = self.ipg_buckets[dt]
        if bucket.params:
            tot_n = sum(g.numel() for g in bucket.grads)
            dev = bucket.grads[0].device
            g_dt = bucket.grads[0].dtype
            _get_static_buf(tot_n, g_dt, dev)
            if dt != g_dt:
                _get_static_buf(tot_n, dt, dev)

    stream.wait_stream(compute_stream)

    cur_nonowned = []
    with torch.cuda.stream(stream):
        for dt in dtypes:
            bucket = self.ipg_buckets[dt]
            if not bucket.params:
                continue

            g_dt = bucket.grads[0].dtype
            dev = bucket.grads[0].device
            by_dst = {}
            shared_params = []
            for (g_idx, p_idx, pid), g in zip(bucket.params, bucket.grads):
                pids = self.param_to_partition_ids[g_idx][pid]
                if len(pids) == 1:
                    by_dst.setdefault(pids[0], []).append((pid, g))
                else:
                    shared_params.append((pids, pid, g))

            for dst in sorted(by_dst.keys()):
                items = by_dst[dst]
                grads_list = [g for _, g in items]
                tot_n = sum(g.numel() for g in grads_list)
                flat = _pack_into(grads_list, _get_static_buf(tot_n, g_dt, dev))
                buf = _get_static_buf(tot_n, dt, dev) if dt != g_dt else flat
                if dt != g_dt:
                    buf.copy_(flat)
                if self.gradient_average:
                    buf.div_(float(world_size))
                dist.reduce(buf, dst=dist.get_global_rank(pg, dst), group=pg)
                if my_rank == dst:
                    if dt != g_dt:
                        flat.copy_(buf)
                    offset = 0
                    for _, g in items:
                        numel = g.numel()
                        g.copy_(flat.narrow(0, offset, numel).view_as(g))
                        offset += numel

            if shared_params:
                grads_list = [g for _, _, g in shared_params]
                tot_n = sum(g.numel() for g in grads_list)
                flat = _pack_into(grads_list, _get_static_buf(tot_n, g_dt, dev))
                buf = _get_static_buf(tot_n, dt, dev) if dt != g_dt else flat
                if dt != g_dt:
                    buf.copy_(flat)
                if self.gradient_average:
                    buf.div_(float(world_size))
                dist.all_reduce(buf, group=pg)
                if any(my_rank in pids for pids, _, _ in shared_params):
                    if dt != g_dt:
                        flat.copy_(buf)
                    offset = 0
                    for pids, _, g in shared_params:
                        numel = g.numel()
                        if my_rank in pids:
                            g.copy_(flat.narrow(0, offset, numel).view_as(g))
                        offset += numel

            for g_idx, p_idx, pid in bucket.params:
                param = self.bit16_groups[g_idx][p_idx]
                self.params_already_reduced[pid] = True
                if not self.is_param_in_current_partition[pid]:
                    cur_nonowned.append(param)
            bucket.clear()

    ev = torch.cuda.Event()
    ev.record(stream)
    inflight.append((ev, cur_nonowned))


def fast_independent_gradient_partition_epilogue(self):
    """Avoid device sync at backward end; drain reduction_stream via events."""
    stream = getattr(self, "reduction_stream", None)
    if not (is_hcu()) or not getattr(self, "overlap_comm", False) or stream is None:
        return _ORIG_IPG_EPILOGUE(self)

    self.reduce_ipg_grads()
    for i in range(len(self.params_already_reduced)):
        self.params_already_reduced[i] = False

    inflight = getattr(self, "_hcu_inflight_buckets", None)
    if inflight:
        while inflight:
            ev, done_params = inflight.popleft()
            if len(inflight) == 0:
                torch.cuda.current_stream().wait_event(ev)
                ev.synchronize()
            for param in done_params:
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
            if self.is_gradient_accumulation_boundary():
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
    self._clear_param_grad_only()
    self._epilogue_ran_this_backward = True


def fast_has_overflow(self, partition_gradients=True):
    """Fused batched _foreach_norm overflow check + global L2 norm precompute."""
    self._hcu_cached_grad_norm = None
    if (
        not (is_hcu())
        or not partition_gradients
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
    if valid_grads:
        total_norm_sq = torch.stack(torch._foreach_norm(valid_grads, ord=2)).float().square().sum()
    else:
        total_norm_sq = torch.tensor(0.0, dtype=torch.float32, device=self.device)

    dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self.dp_process_group)
    self._model_parallel_all_reduce(tensor=total_norm_sq, op=dist.ReduceOp.SUM)
    val = float(total_norm_sq.item())
    is_overflow = not (val == val and val < float("inf"))
    if not is_overflow:
        self._hcu_cached_grad_norm = total_norm_sq.sqrt()
        self._hcu_cached_grad_count = len(valid_grads)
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


def install():
    """Install HCU-specific runtime patches; strict no-op on NVIDIA CUDA / CPU."""
    global _ORIG_C_FLATTEN, _ORIG_GET_GRAD_NORM_DIRECT, _ORIG_ALLREDUCE_AND_COPY
    global _ORIG_REDUCE_IPG_GRADS, _ORIG_IPG_EPILOGUE, _ORIG_HAS_OVERFLOW, _ORIG_ALL_GATHER_DP_GROUPS
    global _INSTALLED
    if _INSTALLED or not is_hcu():
        return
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
    except Exception:
        pass
    _INSTALLED = True
