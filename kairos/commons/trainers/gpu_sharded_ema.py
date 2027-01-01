# SPDX-License-Identifier: Apache-2.0
"""FP32 EMA sharded across the data-parallel ranks and updated on the GPU.

The plain EMA keeps a full FP32 copy on rank 0's CPU and copies every trainable parameter GPU -> CPU at
each update (5.3B parameters, several seconds every ``ema_update_step`` steps). Here the flattened FP32
shadow is split evenly over all ranks; at an update each rank only reads its own slice of the replicated
(ZeRO-0/1/2) parameters on the GPU:

    shadow = decay * shadow + (1 - decay) * param.float()       (same FP32 arithmetic as the CPU EMA)

An update needs no GPU -> CPU copy and no communication. At a save every rank writes its slice to
``<work_dir>/.ema-shards/<token>/<rank>.bin``; rank 0 streams them into one standard FP32 safetensors file
(``step-N-ema.safetensors``, same name, keys and metadata as the CPU EMA), checks it and publishes it with
``os.replace``. Saving therefore needs about one extra EMA size of temporary disk space, and each GPU holds
4 bytes x trainable parameters / number of ranks (about 2.6 GB with 8 GPUs, 1.3 GB with 16).

Resuming reads this rank's slice of an existing EMA file, so an EMA written by either implementation can
be resumed by either one, with any number of ranks.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import threading
import queue
import uuid
from pathlib import Path

import torch
import torch.distributed as dist


def _world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def _collective_error(error):
    rank, count = _world()
    messages = [None] * count
    if dist.is_initialized():
        dist.all_gather_object(messages, error)
    else:
        messages = [error]
    failures = [f'rank {i}: {m}' for i, m in enumerate(messages) if m]
    if failures:
        raise RuntimeError('GPU sharded EMA failed: ' + '; '.join(failures))


def schema_from_file(path):
    """(name, shape) list in data order, data start offset and metadata of a contiguous FP32 safetensors file."""
    with open(path, 'rb') as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError('truncated safetensors header')
        size = struct.unpack('<Q', raw)[0]
        if not 0 < size < 64 * 1024 * 1024:
            raise ValueError('invalid safetensors header size')
        header = json.loads(f.read(size))
    entries = []
    for name, item in header.items():
        if name == '__metadata__':
            continue
        if item['dtype'] != 'F32':
            raise ValueError(f'expected an FP32 EMA, {name} is {item["dtype"]}')
        a, b = item['data_offsets']
        if a % 4 or b - a != math.prod(item['shape']) * 4:
            raise ValueError(f'invalid tensor span: {name}')
        entries.append((a, name, item['shape'], b))
    entries.sort()
    offset, schema = 0, []
    for a, name, shape, b in entries:
        if a != offset:
            raise ValueError('non-contiguous safetensors data')
        schema.append((name, list(shape)))
        offset = b
    if os.path.getsize(path) != 8 + size + offset:
        raise ValueError('incomplete safetensors file')
    return schema, 8 + size, header.get('__metadata__', {})


def _bounds(total, rank, count):
    return total * rank // count, total * (rank + 1) // count


def _portions(schema, rank, count):
    total = sum(math.prod(shape) for _, shape in schema)
    lo, hi = _bounds(total, rank, count)
    offset, out = 0, []
    for name, shape in schema:
        n = math.prod(shape)
        a, b = max(lo, offset), min(hi, offset + n)
        if a < b:
            out.append((name, a - offset, b - offset, a - lo, b - lo))
        offset += n
    return lo, hi, out


def _all_finite(t):
    flat = t.reshape(-1)
    return all(torch.isfinite(c).all().item() for c in flat.split(1 << 20))


class GpuShardedEMA:
    def __init__(self, accelerator, model, remove_prefix=None, decay=0.999):
        if getattr(model, 'zero3_training', False):
            raise ValueError('GPU sharded EMA needs replicated parameters (ZeRO-0/1/2); ZeRO-3 is not supported')
        self.decay = float(decay)
        self.rank, self.count = _world()
        unwrapped = accelerator.unwrap_model(model)
        self.params = {}
        for name, p in unwrapped.named_parameters():
            if not p.requires_grad:
                continue
            key = name[len(remove_prefix):] if remove_prefix and name.startswith(remove_prefix) else name
            if key in self.params:
                raise ValueError(f'duplicate EMA key {key}')
            if not p.is_contiguous():
                raise ValueError(f'non-contiguous parameter {key}')
            self.params[key] = p
        if not self.params:
            raise ValueError('no trainable parameters')
        self.device = next(iter(self.params.values())).device
        if self.device.type != 'cuda':
            raise ValueError('GPU sharded EMA needs CUDA parameters')
        self.updates = 0

    @torch.no_grad()
    def setup(self, path=None):
        """Seed the local shard from an EMA file (resume) or from the current parameters (fresh). Collective."""
        error = digest = None
        try:
            if path:
                self.schema, data_start, self.metadata = schema_from_file(path)
            else:
                self.schema = [(k, list(p.shape)) for k, p in sorted(self.params.items())]
                self.metadata = {}
            shapes = dict(self.schema)
            missing = [k for k, p in self.params.items() if shapes.get(k) != list(p.shape)]
            if missing:
                raise ValueError(f'EMA keys/shapes differ from the model: {missing[:5]}')
            lo, hi, self.parts = _portions(self.schema, self.rank, self.count)
            self._cpu_offload = (getattr(torch.version, 'hip', None) is not None and self.count > 1 and os.environ.get('KAIROS_EMA_CPU_OFFLOAD', '0') == '1')
            self._bg_queue = None
            self._bg_thread = None
            self._bg_err = None
            self._ema_d2h_stream = None
            self._ema_d2h_ev = None
            self._cpu_stage_bf16 = None
            if self._cpu_offload:
                self.shadow = torch.empty(hi - lo, device='cpu', dtype=torch.float32)
                self._cpu_stage_bf16 = torch.empty(hi - lo, device='cpu', dtype=torch.bfloat16, pin_memory=True)
                self._ema_d2h_stream = torch.cuda.Stream(device=self.device)
                self._bg_queue = queue.Queue(maxsize=1)
                def _ema_bg_worker():
                    import time as _time
                    torch.cuda.set_device(self.device)
                    while True:
                        item = self._bg_queue.get()
                        if item is None:
                            self._bg_queue.task_done()
                            break
                        ev_d2h, dec = item
                        try:
                            while not ev_d2h.query():
                                _time.sleep(0.002)
                            one_m = 1.0 - dec
                            n_tot = self.shadow.numel()
                            chunk = 16_000_000
                            for off in range(0, n_tot, chunk):
                                end = min(n_tot, off + chunk)
                                sh = self.shadow.narrow(0, off, end - off)
                                st = self._cpu_stage_bf16.narrow(0, off, end - off)
                                sh.mul_(dec).add_(st.float(), alpha=one_m)
                        except Exception as exc:
                            self._bg_err = exc
                        finally:
                            self._bg_queue.task_done()
                self._bg_thread = threading.Thread(target=_ema_bg_worker, daemon=True)
                self._bg_thread.start()
            else:
                self.shadow = torch.empty(hi - lo, device=self.device, dtype=torch.float32)
            if path:
                with open(path, 'rb') as f:
                    f.seek(data_start + 4 * lo)
                    data = bytearray(f.read(4 * (hi - lo)))
                if len(data) != 4 * (hi - lo):
                    raise ValueError('short EMA shard read')
                if hi > lo:
                    self.shadow.copy_(torch.frombuffer(data, dtype=torch.float32))
            else:
                for name, a, b, x, y in self.parts:
                    src_t = self.params[name].detach().view(-1)[a:b]
                    if self._cpu_offload:
                        self.shadow[x:y].copy_(src_t.float().cpu())
                    else:
                        self.shadow[x:y].copy_(src_t)
            if not _all_finite(self.shadow):
                raise ValueError('non-finite initial EMA')
            self.targets, self.sources = [], []
            for name, a, b, x, y in self.parts:
                if name in self.params:   # tensors of the file the model does not train are carried as they are
                    self.targets.append(self.shadow[x:y])
                    self.sources.append((self.params[name], a, b))
            digest = hashlib.sha256(json.dumps([self.schema, sorted(self.params), self.decay]).encode()).hexdigest()
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)
        _collective_error(error)
        digests = [None] * self.count
        if dist.is_initialized():
            dist.all_gather_object(digests, digest)
        else:
            digests = [digest]
        if len(set(digests)) != 1:
            raise RuntimeError('ranks disagree on the EMA layout')
        self.total = sum(math.prod(s) for _, s in self.schema)
        return dict(rank=self.rank, ranks=self.count, shard_bytes=self.shadow.numel() * 4, resumed_from=path)

    @torch.no_grad()
    def update(self):
        """One EMA step on the local shard (no communication). Call on every rank after the optimizer step."""
        if getattr(self, '_cpu_offload', False):
            self.wait_bg()
            if self.targets:
                from kairos.commons.hcu_fast_ops import get_pending_allgather_event, set_pending_ema_d2h_event
                ema_s = self._ema_d2h_stream
                ag_ev = get_pending_allgather_event()
                if ag_ev is not None:
                    ema_s.wait_event(ag_ev)
                else:
                    ema_s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(ema_s):
                    for t_e, (p, a, b) in zip(self.targets, self.sources):
                        off = t_e.storage_offset()
                        n_e = b - a
                        self._cpu_stage_bf16.narrow(0, off, n_e).copy_(
                            p.detach().view(-1)[a:b], non_blocking=True
                        )
                    ev_d2h = torch.cuda.Event()
                    ev_d2h.record(ema_s)
                self._ema_d2h_ev = ev_d2h
                set_pending_ema_d2h_event(ev_d2h)
                self._bg_queue.put((ev_d2h, self.decay))
            self.updates += 1
            return
        if self.targets:
            if getattr(torch.version, 'hip', None) is None:
                values = [p.detach().view(-1)[a:b].float() for p, a, b in self.sources]
                torch._foreach_mul_(self.targets, self.decay)
                torch._foreach_add_(self.targets, values, alpha=1.0 - self.decay)
                self.updates += 1
                return
            # Zero-allocation chunked FP32 update on HCU using a single pre-allocated 64 MiB scratch buffer:
            # avoids per-call cross-stream HIPCachingAllocator allocations when overlapped on reduction_stream.
            decay = self.decay
            one_minus = 1.0 - decay
            max_slice = max((b - a for _, a, b in self.sources), default=0)
            buf_sz = max(16_000_000, max_slice)
            scratch = getattr(self, '_hcu_ema_scratch', None)
            if scratch is None or scratch.numel() < buf_sz:
                scratch = torch.empty(buf_sz, device=self.device, dtype=torch.float32)
                self._hcu_ema_scratch = scratch
            idx = 0
            nt = len(self.targets)
            while idx < nt:
                cur_base = self.targets[idx].storage_offset()
                batch_len = 0
                end_idx = idx
                while end_idx < nt:
                    t_e = self.targets[end_idx]
                    n_e = t_e.numel()
                    if end_idx > idx and (t_e.storage_offset() != cur_base + batch_len or batch_len + n_e > buf_sz):
                        break
                    batch_len += n_e
                    end_idx += 1
                dst_views = []
                src_views = []
                off = 0
                for j in range(idx, end_idx):
                    p, a, b = self.sources[j]
                    nj = b - a
                    dst_views.append(scratch.narrow(0, off, nj))
                    src_views.append(p.detach().view(-1)[a:b])
                    off += nj
                if dst_views:
                    torch._foreach_copy_(dst_views, src_views)
                    sh_slice = self.shadow.narrow(0, cur_base, batch_len)
                    sh_slice.mul_(decay).add_(scratch.narrow(0, 0, batch_len), alpha=one_minus)
                idx = end_idx
        self.updates += 1

    def wait_bg(self):
        if getattr(self, "_bg_queue", None) is not None:
            self._bg_queue.join()
            if self._bg_err is not None:
                err = self._bg_err
                self._bg_err = None
                raise RuntimeError(f"Async CPU EMA thread failed: {err!r}") from err

    def save(self, target, metadata=None):
        """Write the full EMA as one FP32 safetensors file at ``target``. Collective; returns the path on rank 0."""
        self.wait_bg()
        target = Path(target)
        token = [uuid.uuid4().hex if self.rank == 0 else None]
        if dist.is_initialized():
            dist.broadcast_object_list(token, src=0)
        scratch = target.parent / '.ema-shards' / f'{target.stem}-{token[0]}'
        error = None
        try:
            scratch.mkdir(parents=True, exist_ok=True)
            cpu = self.shadow.detach().cpu()
            if not _all_finite(cpu):
                raise ValueError('non-finite EMA at save')
            with (scratch / f'{self.rank}.bin').open('wb') as f:
                f.write(cpu.numpy().tobytes())
                f.flush()
                os.fsync(f.fileno())
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)
        _collective_error(error)
        error = None
        if self.rank == 0:
            temp = target.parent / f'.{target.name}.{token[0]}.tmp'
            try:
                header, offset = {}, 0
                for name, shape in self.schema:
                    n = math.prod(shape) * 4
                    header[name] = dict(dtype='F32', shape=shape, data_offsets=[offset, offset + n])
                    offset += n
                meta = {k: v for k, v in dict(self.metadata).items() if k != 'format'}
                meta.update(metadata or {})
                header['__metadata__'] = dict(meta, format='pt')
                raw = json.dumps(header, separators=(',', ':')).encode()
                raw += b' ' * ((-len(raw)) % 8)
                with temp.open('wb') as f:
                    f.write(struct.pack('<Q', len(raw)))
                    f.write(raw)
                    for rank in range(self.count):
                        lo, hi = _bounds(self.total, rank, self.count)
                        part = scratch / f'{rank}.bin'
                        if part.stat().st_size != 4 * (hi - lo):
                            raise ValueError(f'invalid shard size from rank {rank}')
                        with part.open('rb') as src:
                            shutil.copyfileobj(src, f, 8 << 20)
                    f.flush()
                    os.fsync(f.fileno())
                schema_from_file(temp)
                os.replace(temp, target)
                shutil.rmtree(scratch)
            except Exception as exc:  # noqa: BLE001
                error = repr(exc)
                temp.unlink(missing_ok=True)
        _collective_error(error)
        return str(target) if self.rank == 0 else None
