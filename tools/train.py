# SPDX-License-Identifier: Apache-2.0
"""Kairos post-training (multi-node, accelerate + DeepSpeed ZeRO-1).

    accelerate launch --config_file configs/accelerate/zero1.yaml \
        --num_processes 16 --num_machines 2 --machine_rank $RANK \
        --main_process_ip $MASTER_ADDR --main_process_port $MASTER_PORT \
        tools/train.py --config configs/posttrain/example_lerobot.py --work_dir work/my_run

Every ``save_steps`` it writes ``step-N.safetensors`` (training weights) and
``step-N-ema.safetensors`` (EMA, use this one for evaluation); every ``save_steps_opt`` also
the full training state ``step-N/`` used to resume. Re-running the same command resumes from
the newest ``step-N/`` in the work dir.

The EMA is kept in FP32, sharded over the GPUs and updated in place
(kairos/commons/trainers/gpu_sharded_ema.py); ``trainer_cfg.ema_impl = 'cpu'`` keeps it on rank 0's CPU.
"""
from __future__ import annotations

import argparse
import gc
import os
import re
import shutil
import time
from collections import deque
from copy import deepcopy
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
from kairos.commons.hcu_fast_ops import install as _install_hcu_fast_ops
_install_hcu_fast_ops()
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from megatron.core import parallel_state
from mmengine.config import Config
from mmengine.dist import get_dist_info, init_dist
from torch.utils.data import DataLoader, DistributedSampler

from kairos.commons.trainers.action_collation import canonicalize_action_batch, prepare_action_collation
from kairos.commons.trainers.gpu_sharded_ema import GpuShardedEMA
from kairos.commons.trainers.metric_logger import TensorboardMetricLogger
from kairos.commons.trainers.samplers.distributed_weighted_sampler import DistributedWeightedSampler
from kairos.datasets import build_dataset
from kairos.pipelines import build_model_pipeline
from kairos.pipelines.diffsynth._impl.trainers.utils import (
    ModelLogger, init_ema_state_dict_from_model, load_ema_state_dict, update_ema_state_dict_from_model_params)
from kairos.pipelines.diffsynth._impl.wam_checkpoint_meta import META_KEY, checkpoint_switches


# ----------------------------------------------------------------------------- collation
def _collate_value(values, key):
    values = [torch.as_tensor(v) if isinstance(v, np.ndarray) else v for v in values]
    try:
        return torch.utils.data.default_collate(values)
    except Exception as exc:
        shapes = [getattr(v, 'shape', type(v).__name__) for v in values[:8]]
        raise RuntimeError(f'cannot collate key {key!r}; first values: {shapes}') from exc


def _dataloader_worker_init(worker_id):
    try:
        os.nice(10)
    except Exception:
        pass
    torch.set_num_threads(1)


def collate_samples(samples):
    """Batch a list of samples. Videos (lists of PIL images) and prompts stay lists."""
    samples, action_bucket_key = prepare_action_collation(samples)
    keys = list(samples[0].keys())
    res = {k: [s.get(k) for s in samples] for k in keys}
    passthrough = {'video', 'prompt', 'filename'}
    if action_bucket_key is not None:
        passthrough.update(canonicalize_action_batch(res, action_bucket_key))
    for key in ('num_frames', 'width', 'height', 'condition_type'):
        if key in res:
            if len(set(res[key])) != 1:
                raise ValueError(f'{key} differs inside one batch')
            res[key] = res[key][0]
            passthrough.add(key)
    if getattr(torch.version, 'hip', None) is not None and 'video' in res:
        from kairos.commons.hcu_vlm_fast import try_stack_video_u8
        try_stack_video_u8(res)
        if 'video_u8' in res:
            passthrough.add('video_u8')
    for key in list(res):
        if key in passthrough:
            continue
        if any(v is None for v in res[key]):
            raise RuntimeError(f'missing {key!r} in some samples of the batch')
        res[key] = _collate_value(res[key], key)
    return res


# ----------------------------------------------------------------------------- schedule
def warmup_lr_fn(step, warmup_steps=1000, min_alpha=0.01):
    """Linear warm-up from ``min_alpha`` to 1, then constant. ``step`` counts scheduler calls."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return 1.0
    return min_alpha + (1.0 - min_alpha) * step / warmup_steps


def latest_state_step(work_dir):
    """Step of the newest full training state ``step-N/`` in the work dir, or None."""
    steps = [int(m.group(1)) for name in os.listdir(work_dir)
             if (m := re.fullmatch(r'step-(\d+)', name)) and os.path.isdir(os.path.join(work_dir, name))]
    return max(steps) if steps else None


def _prune_old_opt_dirs(work_dir, accelerator, keep_latest: int):
    """Keep only the newest ``keep_latest`` optimizer state directories ``step-N/``."""
    if keep_latest <= 0:
        return
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        opt_steps = sorted(
            (int(m.group(1)), os.path.join(work_dir, name))
            for name in os.listdir(work_dir)
            if (m := re.fullmatch(r'step-(\d+)', name)) and os.path.isdir(os.path.join(work_dir, name))
        )
        for step_num, path in opt_steps[:-keep_latest]:
            shutil.rmtree(path, ignore_errors=False)
            print(f'[disk-guard] pruned old optimizer state dir step-{step_num}/', flush=True)
    accelerator.wait_for_everyone()


def _ensure_free_disk_before_save(work_dir, accelerator, min_free_gb: float, milestone_mod: int = 5000):
    """Before writing a checkpoint, prune oldest non-milestone weights if free space is below ``min_free_gb``."""
    if min_free_gb <= 0:
        return
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
        if free_gb < min_free_gb:
            steps = sorted({
                int(m.group(1))
                for name in os.listdir(work_dir)
                if (m := re.fullmatch(r'step-(\d+)(?:-ema(?:-gpu)?)?\.safetensors', name))
            })
            # Always keep newest step, milestones, and any step with a saved optimizer state dir
            keep_recent = set(steps[-1:])
            for step_num in steps:
                if free_gb >= min_free_gb:
                    break
                if step_num in keep_recent or (milestone_mod > 0 and step_num % milestone_mod == 0):
                    continue
                if os.path.isdir(os.path.join(work_dir, f'step-{step_num}')):
                    continue
                removed = []
                for fname in (f'step-{step_num}.safetensors', f'step-{step_num}-ema.safetensors', f'step-{step_num}-ema-gpu.safetensors'):
                    fpath = os.path.join(work_dir, fname)
                    if os.path.isfile(fpath):
                        os.remove(fpath)
                        removed.append(fname)
                free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
                if removed:
                    print(f'[disk-guard] pruned {removed} -> free={free_gb:.1f} GiB', flush=True)
    accelerator.wait_for_everyone()


def parse_args():
    p = argparse.ArgumentParser(description='Kairos post-training')
    p.add_argument('--config', required=True)
    p.add_argument('--work_dir', required=True)
    return p.parse_args()


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    init_dist(launcher='pytorch', timeout=1800)
    rank, world_size = get_dist_info()
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    from transformers import set_seed
    set_seed(42)

    cfg = Config.fromfile(args.config, lazy_import=False)   # also works in venv / uv environments
    work_dir = args.work_dir
    os.makedirs(work_dir, exist_ok=True)
    tcfg = cfg.trainer_cfg
    parallel_state.initialize_model_parallel(context_parallel_size=1)

    accelerator = Accelerator(
        project_dir=work_dir,
        gradient_accumulation_steps=tcfg.get('gradient_accumulation_steps', 1),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=tcfg.get('find_unused_parameters', False))],
    )
    metric_logger = TensorboardMetricLogger(output_dir=work_dir, enabled=accelerator.is_main_process)

    # ------------------------------------------------------------------ data
    dataset = build_dataset(cfg.data.train)
    accelerator.print(f'dataset: {type(dataset).__name__}, {len(dataset)} windows')
    dl_cfg = deepcopy(cfg.data_loader.train)
    dl_cfg.pop('type', None)
    dl_cfg.pop('collate_fn', None)
    sampler_cfg = dict(dl_cfg.pop('sampler', None) or dict(type='DistributedSampler', shuffle=True))
    sampler_type = sampler_cfg.pop('type')
    samplers = dict(DistributedSampler=DistributedSampler, DistributedWeightedSampler=DistributedWeightedSampler)
    if sampler_type not in samplers:
        raise ValueError(f'unsupported sampler {sampler_type}; use one of {sorted(samplers)}')
    sampler = samplers[sampler_type](dataset=dataset, num_replicas=world_size, rank=rank, **sampler_cfg)
    _worker_init = None
    if getattr(torch.version, 'hip', None) is not None:
        dl_cfg['pin_memory'] = False
        _worker_init = _dataloader_worker_init
    dataloader = DataLoader(dataset, sampler=sampler, collate_fn=collate_samples, worker_init_fn=_worker_init, **dl_cfg)

    # ------------------------------------------------------------------ model
    if getattr(torch.version, 'hip', None) is not None:
        _hcu_mbs = int(tcfg.get('overide_train_micro_batch_size_per_gpu', 0) or dl_cfg.get('batch_size', 0))
        if _hcu_mbs >= 8:
            os.environ.setdefault('KAIROS_VLM_KEEP_LAYERS', '12')
            os.environ.setdefault('KAIROS_VLM_SHARD_GROUPS', '4')
            os.environ.setdefault('KAIROS_EMA_CPU_OFFLOAD', '0')
            os.environ.setdefault('KAIROS_TIMESTEP_GROUP_SIZE', '2')
    pipeline = build_model_pipeline(cfg.pipeline)
    model = pipeline.model
    optim_cfg = dict(tcfg.optimizer)
    if optim_cfg.pop('type', 'AdamW') != 'AdamW':
        raise ValueError('only AdamW is supported')
    if getattr(torch.version, 'hip', None) is not None and torch.cuda.is_available() and 'fused' not in optim_cfg:
        optim_cfg['fused'] = True
    trainable = model.trainable_modules()
    if getattr(torch.version, 'hip', None) is not None and world_size > 1:
        from kairos.commons.hcu_fast_ops import stripe_trainable_params_for_zero
        trainable = stripe_trainable_params_for_zero(trainable, world_size, named_params=model.named_parameters())
    optimizer = torch.optim.AdamW(trainable, **optim_cfg)
    # A scheduler prepared by accelerate advances num_processes times per optimizer step,
    # so the warm-up length (given in optimizer steps) is scaled the same way.
    warmup = int(dict(tcfg.scheduler).get('warmup_optimizer_steps', 0)) * accelerator.num_processes
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: warmup_lr_fn(s, warmup))

    micro = tcfg.get('overide_train_micro_batch_size_per_gpu', 0)
    ds_plugin = accelerator.state.deepspeed_plugin
    if ds_plugin is not None:
        if micro:
            ds_plugin.deepspeed_config['train_micro_batch_size_per_gpu'] = micro
        zo = ds_plugin.deepspeed_config.setdefault('zero_optimization', {})
        zero_stage_env = os.environ.get('KAIROS_ZERO_STAGE', '').strip()
        if zero_stage_env:
            if zero_stage_env not in ('1', '2'):
                raise ValueError('KAIROS_ZERO_STAGE must be 1 or 2')
            zo['stage'] = ds_plugin.zero_stage = int(zero_stage_env)
        else:
            zo['stage'] = zo.get('stage', 1) or 1
        if int(zo['stage']) >= 2:
            accelerator.gradient_state.plugin_kwargs['sync_each_batch'] = True
        if getattr(torch.version, 'hip', None) is not None:
            zo['overlap_comm'] = True
            zo['contiguous_gradients'] = False
            zo['reduce_scatter'] = True
            zo['allgather_partitions'] = True
            zo['reduce_bucket_size'] = 250_000_000
            ds_plugin.deepspeed_config['communication_data_type'] = 'bf16'
            zo['allgather_bucket_size'] = 5_000_000_000
    if model.zero3_training:
        raise ValueError('ZeRO-3 is not supported by this trainer; use configs/accelerate/zero1.yaml')
    if getattr(torch.version, 'hip', None) is not None and hasattr(model, 'pipe'):
        model.pipe._defer_loss_print = True
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    zero_stage_val = (
        int(ds_plugin.deepspeed_config.get('zero_optimization', {}).get('stage', 1))
        if ds_plugin is not None
        else 1
    )
    opt_inner = getattr(optimizer, 'optimizer', optimizer)
    if hasattr(opt_inner, 'overlap_comm'):
        accelerator.print(
            f'[ZeRO-{zero_stage_val}] overlap_comm={opt_inner.overlap_comm} '
            f'contiguous_gradients={opt_inner.contiguous_gradients} '
            f'reduce_scatter={opt_inner.reduce_scatter} '
            f'reduce_bucket_size={opt_inner.reduce_bucket_size} '
            f'allgather_bucket_size={opt_inner.allgather_bucket_size} '
            f'reduction_stream={opt_inner.reduction_stream} '
            f'comm_dtype={getattr(opt_inner, "communication_data_type", None)}'
        )
    if hasattr(opt_inner, 'reduction_stream') and opt_inner.reduction_stream is not None:
        from kairos.commons.hcu_fast_ops import register_reduction_stream
        register_reduction_stream(opt_inner.reduction_stream)
    if getattr(torch.version, 'hip', None) is not None:
        _ds_eng = getattr(model, 'tput_timer', None)
        if _ds_eng is not None and hasattr(_ds_eng, 'config') and hasattr(_ds_eng.config, 'synchronized'):
            _ds_eng.config.synchronized = False

    use_ema = tcfg.get('use_ema', True)
    ema_decay = tcfg.get('ema_decay', 0.999)
    ema_update_step = tcfg.get('ema_update_step', 5)
    model_logger = ModelLogger(output_path=work_dir, use_ema=use_ema, ema_decay=ema_decay,
                               ema_update_step=ema_update_step, **tcfg.get('model_logger', {}))
    save_steps = tcfg.save_steps
    save_steps_opt = tcfg.get('save_steps_opt', save_steps)
    if save_steps_opt % save_steps:
        raise ValueError('save_steps_opt must be a multiple of save_steps')
    max_steps = tcfg.max_steps

    # ------------------------------------------------------------------ resume
    grad_accum = max(1, int(accelerator.gradient_accumulation_steps or tcfg.get('gradient_accumulation_steps', 1)))
    keep_latest_opt = int(os.environ.get('KAIROS_KEEP_LATEST_OPT_DIRS', '0'))
    min_free_gb = float(os.environ.get('KAIROS_MIN_FREE_GB', '0'))
    start_epoch, skip_batches = 0, 0
    resume_step = latest_state_step(work_dir)
    if resume_step is not None:
        accelerator.print(f'resuming from {work_dir}/step-{resume_step}')
        accelerator.load_state(os.path.join(work_dir, f'step-{resume_step}'))
        model_logger.num_steps = resume_step
        start_epoch, skip_batches = divmod(resume_step * grad_accum, len(dataloader))
    ema_impl = tcfg.get('ema_impl', 'gpu_sharded')
    if ema_impl not in ('gpu_sharded', 'cpu'):
        raise ValueError(f"trainer_cfg.ema_impl must be 'gpu_sharded' or 'cpu', got {ema_impl!r}")
    ema_check = os.environ.get('KAIROS_EMA_CHECK', '0') == '1'   # testing: keep both, GPU one as -ema-gpu
    gpu_ema = None
    if use_ema and ema_impl == 'gpu_sharded':
        resume_ema = os.path.join(work_dir, f'step-{resume_step}-ema.safetensors') if resume_step is not None else None
        gpu_ema = GpuShardedEMA(accelerator, model, model_logger.remove_prefix_in_ckpt, ema_decay)
        info = gpu_ema.setup(resume_ema if resume_ema and os.path.isfile(resume_ema) else None)
        accelerator.print(f'EMA: decay {ema_decay}, every {ema_update_step} steps, FP32 sharded over '
                          f'{info["ranks"]} GPUs ({info["shard_bytes"] / 2 ** 30:.2f} GiB each), '
                          f'resumed from {info["resumed_from"]}')
    if use_ema and (ema_impl == 'cpu' or ema_check):
        if accelerator.is_main_process:
            ema = None
            if resume_step is not None:
                ema = load_ema_state_dict(os.path.join(work_dir, f'step-{resume_step}-ema.safetensors'))
            if ema is None:
                ema = init_ema_state_dict_from_model(accelerator, model, model_logger)
            model_logger.ema_state_dict = ema
            print(f'EMA: decay {ema_decay}, every {ema_update_step} steps, {len(ema)} tensors (CPU)')
        dist.barrier()

    # ------------------------------------------------------------------ loop
    defer_finite_check = (getattr(torch.version, 'hip', None) is not None)
    accelerator.print(f'start training (grad_accum={grad_accum}, defer_finite_check={defer_finite_check})')
    losses = deque(maxlen=1000)
    accum_losses = []
    step_finite = None
    step_t0 = None
    step_data_time = 0.0
    async_step_log = getattr(torch.version, 'hip', None) is not None and torch.cuda.is_available()
    _log_slots = (
        [
            (
                torch.empty(2, dtype=torch.float32, pin_memory=True),
                torch.empty(6, dtype=torch.float32, pin_memory=True),
                torch.cuda.Event(),
            )
            for _ in range(2)
        ]
        if async_step_log else None
    )
    _log_slot_idx = 0
    _pending_step_log = None

    def _flush_pending_step_log():
        nonlocal _pending_step_log
        if _pending_step_log is None:
            return
        slot_i, s_num, s_lr, s_wall, s_data, p_mode, p_meta = _pending_step_log
        _pending_step_log = None
        pin_main, pin_pipe, ev_log = _log_slots[slot_i]
        ev_log.synchronize()
        from kairos.commons.hcu_fast_ops import cpu_allreduce_sum_scalar
        local_loss = float(pin_main[0].item())
        gnorm_val = float(pin_main[1].item())
        loss_mean_v = cpu_allreduce_sum_scalar(local_loss) / world_size
        losses.append(loss_mean_v)
        avg_loss_v = sum(losses) / len(losses)
        if accelerator.is_main_process:
            if p_mode == 1:
                a = pin_pipe.tolist()
                v_alpha, a_alpha, has_co = p_meta
                print(
                    f'loss_total: {a[0]:0.4f} loss_video: {a[1]:0.4f} loss_action: {a[2]:0.4f} '
                    f'loss_video_alpha: {v_alpha} loss_action_alpha: {a_alpha} '
                    f'raw_action_loss_per_sample: {a[3]:0.4f} raw_action_weight: {a[4]:0.4f}'
                    + (f' loss_co_latent: {a[5]:0.4f}' if has_co else '')
                )
            elif p_mode == 2:
                a = pin_pipe.tolist()
                print(
                    f'loss_total: {a[0]:0.4f} loss_video: {a[1]:0.4f} mode2_weight: {p_meta[0]:0.2f} '
                    f'action_loss: disabled (mode2/video-only)'
                )
            print(
                f"[{datetime.now():%Y-%m-%d %H:%M:%S}] step {s_num}/{max_steps} "
                f"loss {loss_mean_v:.4f} (avg {avg_loss_v:.4f}) gnorm {gnorm_val:.2f} lr {s_lr:.2e} "
                f"step {s_wall:.2f}s data {s_data:.2f}s",
                flush=True,
            )
            metric_logger.log_scalars(
                {'train/loss': loss_mean_v, 'train/loss_smooth': float(avg_loss_v),
                 'train/grad_norm': gnorm_val, 'train/lr': s_lr},
                step=s_num,
            )
    for epoch in range(start_epoch, 10 ** 9):
        if model_logger.num_steps >= max_steps:
            break
        sampler.set_epoch(epoch)
        loader = dataloader
        if epoch == start_epoch and skip_batches:
            loader = accelerator.skip_first_batches(dataloader, num_batches=skip_batches)
        _iter_loader = _HcuAsyncBatchPrefetcher(loader) if getattr(torch.version, 'hip', None) is not None else loader
        t_data = time.time()
        for data in _iter_loader:
            if step_t0 is None:
                step_t0 = t_data
            step_data_time += time.time() - t_data
            with accelerator.accumulate(model):
                out, loss = model(data)
                loss_det = loss.detach()
                finite = torch.isfinite(loss_det).all()
                step_finite = finite if step_finite is None else (step_finite & finite)
                if defer_finite_check:
                    if accelerator.sync_gradients:
                        from kairos.commons.hcu_fast_ops import set_pending_step_finite
                        set_pending_step_finite(step_finite)
                else:
                    valid = step_finite.to(dtype=torch.int32)
                    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
                    if not valid.item():
                        if zero_stage_val >= 2:
                            raise FloatingPointError('non-finite loss on at least one rank')
                        accelerator.print('non-finite loss on at least one rank; all ranks skip this batch')
                        optimizer.zero_grad(set_to_none=True)
                        step_t0, step_data_time, step_finite = None, 0.0, None
                        accum_losses.clear()
                        t_data = time.time()
                        continue
                accelerator.backward(loss)
                accum_losses.append(loss_det)
                if accelerator.sync_gradients:
                    if async_step_log:
                        _flush_pending_step_log()
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_norm=float('inf'))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if use_ema and ema_update_step > 0 and model_logger.num_steps % ema_update_step == 0:
                        if gpu_ema is not None:
                            if getattr(gpu_ema, '_cpu_offload', False):
                                gpu_ema.update()
                            else:
                                from kairos.commons.hcu_fast_ops import run_on_async_allgather_stream
                                run_on_async_allgather_stream(gpu_ema.update)
                        if accelerator.is_main_process and model_logger.ema_state_dict is not None:
                            from kairos.commons.hcu_fast_ops import wait_pending_allgather
                            wait_pending_allgather()
                            update_ema_state_dict_from_model_params(
                                accelerator, model, model_logger, model_logger.ema_state_dict, decay=ema_decay)
                    next_step = model_logger.num_steps + 1
                    will_save_opt = save_steps_opt is not None and next_step % save_steps_opt == 0
                    will_save_ckpt = will_save_opt or (save_steps is not None and next_step % save_steps == 0)
                    if will_save_ckpt:
                        from kairos.commons.hcu_fast_ops import wait_pending_allgather
                        wait_pending_allgather()
                    if will_save_ckpt and min_free_gb > 0:
                        _ensure_free_disk_before_save(work_dir, accelerator, min_free_gb)
                    model_logger.on_step_end(accelerator, model, save_steps, save_steps_opt)
                    if gpu_ema is not None and model_logger.num_steps % save_steps == 0:
                        save_gpu_ema(gpu_ema, accelerator, work_dir, model_logger.num_steps, ema_check)
                    if will_save_opt and keep_latest_opt > 0:
                        _prune_old_opt_dirs(work_dir, accelerator, keep_latest_opt)
                    loss_t = torch.stack(accum_losses).float().mean()
                    accum_losses.clear()
                    step_finite = None
                    lr = scheduler.get_last_lr()[0]
                    scheduler.step()
                    if async_step_log:
                        slot_i = _log_slot_idx & 1
                        _log_slot_idx += 1
                        pin_main, pin_pipe, ev_log = _log_slots[slot_i]
                        gn_t = grad_norm.detach().float() if isinstance(grad_norm, torch.Tensor) else loss_t.new_tensor(float(grad_norm))
                        pin_main.copy_(torch.stack([loss_t, gn_t]), non_blocking=True)
                        p_mode, p_meta = 0, None
                        if accelerator.is_main_process:
                            _raw_pipe = getattr(accelerator.unwrap_model(model), 'pipe', None)
                            if _raw_pipe is not None:
                                _pt = getattr(_raw_pipe, '_pending_loss_tensors', None)
                                if _pt is not None:
                                    _raw_pipe._pending_loss_tensors = None
                                    p_mode, p_vec, p_meta = _pt
                                    pin_pipe[:p_vec.numel()].copy_(p_vec, non_blocking=True)
                        ev_log.record(torch.cuda.current_stream())
                        _pending_step_log = (slot_i, model_logger.num_steps, lr, time.time() - step_t0, step_data_time, p_mode, p_meta)
                        if will_save_ckpt or model_logger.num_steps >= max_steps:
                            _flush_pending_step_log()
                    else:
                        dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
                        loss_mean = loss_t.item() / world_size
                        losses.append(loss_mean)
                        avg_loss = sum(losses) / len(losses)
                        if accelerator.is_main_process:
                            _raw_pipe = getattr(accelerator.unwrap_model(model), 'pipe', None)
                            if _raw_pipe is not None:
                                _fn = getattr(_raw_pipe, '_pending_loss_log', None)
                                if _fn is not None:
                                    _raw_pipe._pending_loss_log = None
                                    _fn()
                            print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] step {model_logger.num_steps}/{max_steps} "
                                  f"loss {loss_mean:.4f} (avg {avg_loss:.4f}) gnorm {float(grad_norm):.2f} lr {lr:.2e} "
                                  f"step {time.time() - step_t0:.2f}s data {step_data_time:.2f}s", flush=True)
                            metric_logger.log_scalars({'train/loss': loss_mean, 'train/loss_smooth': float(avg_loss),
                                                       'train/grad_norm': float(grad_norm), 'train/lr': lr},
                                                      step=model_logger.num_steps)
                    step_t0 = None
                    step_data_time = 0.0
            if model_logger.num_steps >= max_steps:
                break
            t_data = time.time()
    if async_step_log:
        _flush_pending_step_log()
    from kairos.commons.hcu_fast_ops import wait_pending_allgather
    wait_pending_allgather()
    if os.environ.get('KAIROS_SKIP_END_SAVE', '0') != '1':
        model_logger.on_training_end(accelerator, model, save_steps)
        if gpu_ema is not None and model_logger.num_steps % save_steps != 0:
            save_gpu_ema(gpu_ema, accelerator, work_dir, model_logger.num_steps, ema_check)
    if torch.cuda.is_available():
        vram_info = dict(
            rank=rank,
            alloc_gib=torch.cuda.max_memory_allocated() / (1024 ** 3),
            reserved_gib=torch.cuda.max_memory_reserved() / (1024 ** 3),
            retries=torch.cuda.memory_stats().get('num_alloc_retries', 0),
        )
        gathered = [None] * world_size if rank == 0 else None
        torch.cuda.empty_cache()
        dist.gather_object(vram_info, gathered, dst=0)
        if rank == 0:
            for item in gathered:
                print(f"[VRAM] rank {item['rank']}: peak_alloc={item['alloc_gib']:.2f} GiB, "
                      f"peak_reserved={item['reserved_gib']:.2f} GiB, retries={item.get('retries', 0)}", flush=True)
    metric_logger.close()



class _HcuAsyncBatchPrefetcher:
    """1-batch background DataLoader prefetcher with 2-slot pinned uint8 video staging on HCU."""
    def __init__(self, loader):
        self._loader = loader
        self._pin_slots = [None, None, None, None]
        self._slot = 0

    def __iter__(self):
        import queue, threading
        q = queue.Queue(maxsize=1)
        stop = threading.Event()
        sentinel = object()

        def _worker():
            try:
                for batch in self._loader:
                    if stop.is_set():
                        break
                    if isinstance(batch, dict):
                        vu8 = batch.get('video_u8', None)
                        if isinstance(vu8, torch.Tensor) and vu8.device.type == 'cpu' and vu8.dtype == torch.uint8:
                            s = self._slot
                            self._slot = (self._slot + 1) & 3
                            buf = self._pin_slots[s]
                            if buf is None or buf.shape != vu8.shape:
                                buf = torch.empty(vu8.shape, dtype=torch.uint8, pin_memory=True)
                                self._pin_slots[s] = buf
                            buf.copy_(vu8)
                            batch['video_u8'] = buf
                    while not stop.is_set():
                        try:
                            q.put((batch, None), timeout=0.1)
                            break
                        except queue.Full:
                            continue
                if not stop.is_set():
                    q.put((sentinel, None))
            except BaseException as exc:
                q.put((None, exc))

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        try:
            while True:
                item, exc = q.get()
                if exc is not None:
                    raise exc
                if item is sentinel:
                    break
                yield item
        finally:
            stop.set()
            try:
                while not q.empty():
                    q.get_nowait()
            except Exception:
                pass

def save_gpu_ema(gpu_ema, accelerator, work_dir, step, check=False):
    """Write step-N-ema.safetensors from the GPU shards (collective; same keys, FP32 and metadata as the CPU EMA)."""
    switches = checkpoint_switches()
    name = f'step-{step}-ema-gpu.safetensors' if check else f'step-{step}-ema.safetensors'
    path = gpu_ema.save(os.path.join(work_dir, name), {META_KEY: switches} if switches else None)
    if accelerator.is_main_process:
        print(f'Saved EMA checkpoint {path} [GPU sharded]', flush=True)


if __name__ == '__main__':
    main()
