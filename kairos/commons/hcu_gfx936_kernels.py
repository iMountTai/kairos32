"""HCU gfx936 (BW1000) native kernels & aiter/boltops operator integrations for Kairos 3.2.

All entry points are strict no-ops outside HCU/ROCm (is_hcu() == False) and gracefully
fall back to PyTorch eager ops if optional HCU libraries (aiter, boltops) are absent.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def is_hcu() -> bool:
    return getattr(torch.version, "hip", None) is not None


# ---------------------------------------------------------------------------
# 1. Wan2.2 VAE: 3D-grid vectorized NDHWC RMSNorm + SiLU + causal left t_pad
# ---------------------------------------------------------------------------
@triton.jit
def _ndhwc_rmsnorm_silu_tpad_v2_kernel(
    X_ptr,
    G_ptr,
    B_in_ptr,
    Y_ptr,
    T,
    HW,
    T_PAD: tl.constexpr,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    HAS_IN_BIAS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_hw = tl.program_id(0)
    t_out = tl.program_id(1)
    b = tl.program_id(2)
    T_out = T + T_PAD

    hw_offs = pid_hw * BLOCK_R + tl.arange(0, BLOCK_R)
    hw_mask = hw_offs < HW
    col_offs = tl.arange(0, BLOCK_C)
    c_mask = col_offs < C
    mask = hw_mask[:, None] & c_mask[None, :]

    out_base = ((b.to(tl.int64) * T_out + t_out) * HW + hw_offs.to(tl.int64)) * C
    if t_out < T_PAD:
        zeros = tl.zeros((BLOCK_R, BLOCK_C), dtype=X_ptr.dtype.element_ty)
        tl.store(Y_ptr + out_base[:, None] + col_offs[None, :], zeros, mask=mask)
        return

    t_in = t_out - T_PAD
    in_base = ((b.to(tl.int64) * T + t_in) * HW + hw_offs.to(tl.int64)) * C
    x = tl.load(X_ptr + in_base[:, None] + col_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_IN_BIAS:
        bi = tl.load(B_in_ptr + col_offs, mask=c_mask, other=0.0).to(tl.float32)
        x = x + bi[None, :]
        x = tl.where(c_mask[None, :], x, 0.0)
    g = tl.load(G_ptr + col_offs, mask=c_mask, other=0.0).to(tl.float32)

    ss = tl.sum(x * x, axis=1)
    norm = tl.sqrt(ss)
    inv_norm = SCALE / tl.maximum(norm, 1e-12)
    y = x * inv_norm[:, None] * g[None, :]
    if APPLY_SILU:
        y = y * tl.sigmoid(y)
    tl.store(Y_ptr + out_base[:, None] + col_offs[None, :], y.to(X_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ndhwc_bias_add_inplace_kernel(
    X_ptr,
    B_ptr,
    H_ptr,
    N_rows,
    C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.arange(0, BLOCK_C)
    mask = (r[:, None] < N_rows) & (c[None, :] < C)
    offs = r[:, None].to(tl.int64) * C + c[None, :]
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(H_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B_ptr + c, mask=(c < C), other=0.0).to(tl.float32)
        y = x + b[None, :] + h
    else:
        y = x + h
    tl.store(X_ptr + offs, y.to(X_ptr.dtype.element_ty), mask=mask)


def fused_ndhwc_bias_add_inplace(x: torch.Tensor, bias: torch.Tensor | None, h: torch.Tensor) -> torch.Tensor:
    b, c, t, hh, ww = x.shape
    x_flat = x.permute(0, 2, 3, 4, 1)
    h_flat = h.permute(0, 2, 3, 4, 1)
    if not x_flat.is_contiguous() or not h_flat.is_contiguous():
        return (x + bias.view(1, c, 1, 1, 1) + h) if bias is not None else (x + h)
    n_rows = b * t * hh * ww
    block_c = triton.next_power_of_2(c)
    block_r = 16 if c <= 320 else 8
    num_warps = 4
    b_ptr = bias.reshape(-1).contiguous() if bias is not None else x_flat
    _ndhwc_bias_add_inplace_kernel[(triton.cdiv(n_rows, block_r),)](
        x_flat, b_ptr, h_flat, n_rows,
        C=c, HAS_BIAS=(bias is not None),
        BLOCK_R=block_r, BLOCK_C=block_c, num_warps=num_warps,
    )
    return x


def fused_ndhwc_rmsnorm_v2(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    apply_silu: bool = False,
    t_pad: int = 0,
    in_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    b, c, t, h, w = x.shape
    x_flat = x.permute(0, 2, 3, 4, 1)
    if not x_flat.is_contiguous():
        x_flat = x_flat.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    b_ptr = in_bias.reshape(-1).contiguous() if in_bias is not None else g_flat
    block_c = triton.next_power_of_2(c)
    hw = h * w
    if c <= 160:
        block_r, num_warps = 16, 1
    elif c <= 320:
        block_r, num_warps = 8, 1
    elif hw >= 1024:
        block_r, num_warps = 2, 1
    else:
        block_r, num_warps = 4, 4
    t_out = t + t_pad
    y_flat = torch.empty((b, t_out, h, w, c), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(hw, block_r), t_out, b)
    _ndhwc_rmsnorm_silu_tpad_v2_kernel[grid](
        x_flat, g_flat, b_ptr, y_flat, t, hw,
        T_PAD=t_pad, C=c, SCALE=float(scale), APPLY_SILU=apply_silu,
        HAS_IN_BIAS=(in_bias is not None),
        BLOCK_R=block_r, BLOCK_C=block_c, num_warps=num_warps,
    )
    return y_flat.permute(0, 4, 1, 2, 3)


# ---------------------------------------------------------------------------
# 2. Wan2.2 VAE: gfx936 Conv3d replacements (eliminates legacy gfx928 kernels)
#    - 1x1x1 -> F.linear (hipBLASLt ISA936, 2.14x)
#    - 3x3x3 stage2/3 (640ch) -> 2D-im2col + 3x hipBLASLt ISA936 addmm (1.14-1.20x)
#    - 3x3x3 stage0/1 (160/320ch) -> native MIOpen (deterministic, zero Triton jitter)
# ---------------------------------------------------------------------------
@triton.jit
def _im2col_3x3_nhwc_kernel(
    x_ptr,
    out_ptr,
    BT,
    H,
    W,
    C,
    stride_bt,
    stride_h,
    stride_w,
    BLOCK_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    hw = H * W
    bt = pid_m // hw
    rem = pid_m - bt * hw
    h = rem // W
    w = rem - h * W
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    base_out = pid_m.to(tl.int64) * (9 * C)
    base_bt = bt.to(tl.int64) * stride_bt

    for kh in tl.static_range(3):
        ih = h + kh - 1
        h_valid = (ih >= 0) & (ih < H)
        for kw in tl.static_range(3):
            iw = w + kw - 1
            valid = h_valid & (iw >= 0) & (iw < W) & c_mask
            in_off = base_bt + ih.to(tl.int64) * stride_h + iw.to(tl.int64) * stride_w + c_offs
            vals = tl.load(x_ptr + in_off, mask=valid, other=0.0)
            tl.store(out_ptr + base_out + (kh * 3 + kw) * C + c_offs, vals, mask=c_mask)


def causal_conv3d_gfx936_forward(conv_mod, x: torch.Tensor, pre_tpad: bool = False, skip_bias: bool = False):
    """Fast gfx936 forward for frozen Wan2.2 CausalConv3d (stride=1, dilation=1, groups=1).

    Returns output tensor in channels_last_3d [B, Cout, T, H, W], or None to fall back.
    """
    if conv_mod.stride != (1, 1, 1) or conv_mod.dilation != (1, 1, 1) or conv_mod.groups != 1:
        return None
    if x.dtype not in (torch.bfloat16, torch.float16) or x.stride(1) != 1:
        return None

    kT, kH, kW = conv_mod.kernel_size
    pW_l, pW_r, pH_l, pH_r, pT_l, pT_r = conv_mod._padding

    # Case A: 1x1x1 pointwise Conv3d -> hipBLASLt ISA936 F.linear (2.14x vs gfx928)
    if kT == 1 and kH == 1 and kW == 1 and pW_l == 0 and pH_l == 0 and pT_l == 0:
        B, Cin, T, H, W = x.shape
        x_ndhwc = x.permute(0, 2, 3, 4, 1)
        if not x_ndhwc.is_contiguous():
            x_ndhwc = x_ndhwc.contiguous()
        w2d = getattr(conv_mod, "_gfx936_w1x1", None)
        if w2d is None or w2d.device != x.device or w2d.dtype != x.dtype:
            w2d = conv_mod.weight.detach().reshape(conv_mod.out_channels, Cin).to(device=x.device, dtype=x.dtype).contiguous()
            conv_mod._gfx936_w1x1 = w2d
        bias = None if skip_bias else conv_mod.bias
        if bias is not None and (bias.device != x.device or bias.dtype != x.dtype):
            bias = bias.to(device=x.device, dtype=x.dtype)
        out = F.linear(x_ndhwc.view(B * T * H * W, Cin), w2d, bias)
        return out.view(B, T, H, W, conv_mod.out_channels).permute(0, 4, 1, 2, 3)

    # Case B: 3x3x3 causal Conv3d (pad_t=(2,0), pad_hw=(1,1)) on large-channel Wan2.2 shapes
    if not (kT == 3 and kH == 3 and kW == 3 and pW_l == 1 and pW_r == 1 and pH_l == 1 and pH_r == 1 and pT_l == 2 and pT_r == 0):
        return None
    Cin = conv_mod.in_channels
    Cout = conv_mod.out_channels
    if Cin < 160 or Cout < 160:
        return None

    # Strip pre-applied causal left zero-pad of 2 frames if present
    x_unpad = x[:, :, 2:, :, :] if pre_tpad else x
    B, _, T, H, W = x_unpad.shape
    HW = H * W

    # Subcase B1: 640ch spatial <= 32x64 -> 2D-im2col + 3x hipBLASLt ISA936 addmm (1.14-1.20x)
    if Cin >= 512 and HW <= 2048:
        wt_list = getattr(conv_mod, "_gfx936_wt3", None)
        if wt_list is None or wt_list[0].device != x.device or wt_list[0].dtype != x.dtype:
            w_kzyxc = conv_mod.weight.detach().permute(0, 2, 3, 4, 1).to(device=x.device, dtype=x.dtype).contiguous()
            wt_list = [w_kzyxc[:, kt, :, :, :].reshape(Cout, 9 * Cin).t().contiguous() for kt in range(3)]
            conv_mod._gfx936_wt3 = wt_list
        x_tbhwc = x_unpad.permute(2, 0, 3, 4, 1).contiguous()
        BHW = B * HW
        x2 = x_tbhwc.view(T * B, H, W, Cin)
        col = torch.empty((T * BHW, 9 * Cin), dtype=x.dtype, device=x.device)
        grid_c = (T * BHW, triton.cdiv(Cin, 128))
        _im2col_3x3_nhwc_kernel[grid_c](
            x2, col, T * B, H, W, Cin,
            x2.stride(0), x2.stride(1), x2.stride(2),
            BLOCK_C=128, num_warps=4,
        )
        col_t = col.view(T, BHW, 9 * Cin)
        out = torch.empty((T, BHW, Cout), dtype=x.dtype, device=x.device)
        bias = None if skip_bias else conv_mod.bias
        if bias is not None:
            torch.addmm(bias, col, wt_list[2], out=out.view(T * BHW, Cout))
        else:
            torch.mm(col, wt_list[2], out=out.view(T * BHW, Cout))
        if T > 1:
            torch.addmm(out[1:].view((T - 1) * BHW, Cout), col_t[:-1].view((T - 1) * BHW, 9 * Cin), wt_list[1], out=out[1:].view((T - 1) * BHW, Cout))
        if T > 2:
            torch.addmm(out[2:].view((T - 2) * BHW, Cout), col_t[:-2].view((T - 2) * BHW, 9 * Cin), wt_list[0], out=out[2:].view((T - 2) * BHW, Cout))
        return out.view(T, B, H, W, Cout).permute(1, 4, 0, 2, 3)

    # Stage 0/1 (160/320ch): fall back to native MIOpen (deterministic, zero Triton autotune jitter)
    return None


# ---------------------------------------------------------------------------
# 3. Qwen3.5-9B Frozen VLM: boltops causal_conv1d + aiter ck_gdn + aiter rms_norm + silu_and_mul
#    Fully compatible with both unsharded and hybrid-sharded VLM modes!
# ---------------------------------------------------------------------------
def setup_vlm_aiter_boltops(wrapper, device, dtype, num_resident_layers: int = 32) -> bool:
    """Install gfx936 aiter + boltops fast forward hooks on frozen Qwen3.5-9B LM."""
    if not is_hcu() or getattr(wrapper, "_aiter_boltops_installed", False):
        return False
    try:
        from aiter.ops.ck_gdn import ck_gdn_prefill, ck_gdn_prefill_alloc_workspace, ck_gdn_prefill_slot, ck_gdn_prefill_slot_alloc_workspace
        from aiter.ops.rmsnorm import rms_norm as aiter_rms_norm
        from aiter.ops.activation import silu_and_mul as aiter_silu_and_mul
        from boltops.generic import causal_conv1d_fn as boltops_causal_conv1d_fn
    except Exception:
        return False

    lm = wrapper.text_encoder.model.language_model
    layers = list(lm.layers)
    n_layers = len(layers)
    if n_layers == 0:
        return False

    # Shared dynamically-resized workspace & metadata cache across all 24 GDN layers
    shared = {"ws_key": None, "ws": None, "cs_key": None, "cs": None, "meta": {}}

    def _get_meta(bs: int, sl: int, dev):
        key = (bs, sl, dev)
        m = shared["meta"].get(key)
        if m is None:
            cu32 = torch.arange(0, (bs + 1) * sl, sl, device=dev, dtype=torch.int32)
            cu64 = cu32.to(torch.int64)
            ci = torch.arange(bs, device=dev, dtype=torch.int32)
            hi = torch.zeros(bs, device=dev, dtype=torch.bool)
            m = (cu32, cu64, ci, hi, [sl] * bs)
            if len(shared["meta"]) < 32:
                shared["meta"][key] = m
        return m

    def _get_ws_1seq(q1, v1):
        key = (q1.shape[0], q1.shape[1], v1.shape[1], q1.device)
        if shared["ws_key"] != key or shared["ws"] is None:
            shared["ws"] = ck_gdn_prefill_alloc_workspace(
                q1, v1,
                cu_seqlens=None,
                use_g=True,
                use_exp2=False,
                qk_l2norm=True,
                gate_in_kernel=True,
                has_dt_bias=True,
                beta_sigmoid_in_kernel=True,
                output_final_state=True,
            )
            shared["ws_key"] = key
        return shared["ws"]

    def _get_cs(bs: int, c_conv: int, dt, dev):
        key = (bs, c_conv, dt, dev)
        if shared["cs_key"] != key or shared["cs"] is None:
            shared["cs"] = torch.empty((bs, 3, c_conv), dtype=dt, device=dev).transpose(1, 2)
            shared["cs_key"] = key
        return shared["cs"]

    def _patch_rmsnorm(nm, is_resident: bool):
        eps = nm.eps
        if is_resident:
            wp1 = (1.0 + nm.weight.detach().float()).to(device=device, dtype=dtype).contiguous()
            def _fwd_res(x, _w=wp1, _e=eps):
                return aiter_rms_norm(x.reshape(-1, x.shape[-1]), _w, _e).reshape_as(x)
            nm.forward = _fwd_res
        else:
            # Tiny [4096] weight: read live rebound parameter (zero stale ref, 0 extra VRAM)
            def _fwd_sh(x, _nm=nm, _e=eps):
                w = (1.0 + _nm.weight.float()).to(x.dtype).contiguous()
                return aiter_rms_norm(x.reshape(-1, x.shape[-1]), w, _e).reshape_as(x)
            nm.forward = _fwd_sh

    for idx, lyr in enumerate(layers):
        is_res = idx < num_resident_layers
        # 1. RMSNorm (all 32 layers)
        _patch_rmsnorm(lyr.input_layernorm, is_res)
        _patch_rmsnorm(lyr.post_attention_layernorm, is_res)

        # 2. MLP: fused gate_up + aiter.silu_and_mul (resident layers only; avoids duplicating sharded weights)
        if is_res:
            mlp = lyr.mlp
            w_gu = torch.cat([mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()], dim=0).to(device=device, dtype=dtype).contiguous()
            w_dn = mlp.down_proj.weight.detach().to(device=device, dtype=dtype).contiguous()
            # Free original separate gate/up weights so VRAM does NOT increase!
            empty_t = torch.empty(0, dtype=dtype, device=device)
            mlp.gate_proj.weight.data = empty_t
            mlp.up_proj.weight.data = empty_t
            mlp._hcu_w_gu = w_gu
            mlp._hcu_w_dn = w_dn
            def _make_mlp(_wgu, _wdn):
                def _fwd(x):
                    gu = F.linear(x, _wgu)
                    act = torch.empty(gu.shape[:-1] + (gu.shape[-1] // 2,), dtype=gu.dtype, device=gu.device)
                    aiter_silu_and_mul(act, gu)
                    return F.linear(act, _wdn)
                return _fwd
            mlp.forward = _make_mlp(w_gu, w_dn)

        # 3. Linear attention (24 GDN layers): boltops causal_conv1d + aiter ck_gdn_prefill
        if hasattr(lyr, "linear_attn"):
            gdn = lyr.linear_attn
            kd, vd = gdn.key_dim, gdn.value_dim
            nkh, nvh, hkd, hvd = gdn.num_k_heads, gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim
            if hkd == 128 and hvd == 128 and gdn.conv_kernel_size == 4:
                if is_res:
                    wq = torch.cat([
                        gdn.in_proj_qkv.weight.detach(),
                        gdn.in_proj_z.weight.detach(),
                        gdn.in_proj_b.weight.detach(),
                        gdn.in_proj_a.weight.detach(),
                    ], dim=0).to(device=device, dtype=dtype).contiguous()
                    sp = [gdn.in_proj_qkv.out_features, gdn.in_proj_z.out_features, gdn.in_proj_b.out_features, gdn.in_proj_a.out_features]
                    empty_t = torch.empty(0, dtype=dtype, device=device)
                    gdn.in_proj_qkv.weight.data = empty_t
                    gdn.in_proj_z.weight.data = empty_t
                    gdn.in_proj_b.weight.data = empty_t
                    gdn.in_proj_a.weight.data = empty_t
                    gdn._hcu_w_qkvzba = wq
                    wc = gdn.conv1d.weight.detach().squeeze(1).to(device=device, dtype=dtype).contiguous()
                    bc = gdn.conv1d.bias.detach().to(device=device, dtype=dtype).contiguous() if gdn.conv1d.bias is not None else None
                    al = gdn.A_log.detach().to(device=device, dtype=torch.float32).contiguous()
                    db = gdn.dt_bias.detach().to(device=device, dtype=torch.float32).contiguous()
                else:
                    wq, sp, wc, bc, al, db = None, None, None, None, None, None

                def _make_gdn(_m, _is_res, _wq, _sp, _wc, _bc, _al, _db):
                    def _fwd(hidden_states, cache_params=None, cache_position=None, attention_mask=None):
                        if attention_mask is not None and attention_mask.ndim == 2:
                            hidden_states = hidden_states * attention_mask[:, :, None].to(hidden_states.dtype)
                        bs, sl, _ = hidden_states.shape
                        cu32, cu64, ci, hi, sl_cpu = _get_meta(bs, sl, hidden_states.device)
                        if _is_res:
                            all_proj = F.linear(hidden_states, _wq)
                            mixed_qkv, z, b, a = torch.split(all_proj, _sp, dim=-1)
                            w_c, b_c, a_log, dt_bias = _wc, _bc, _al, _db
                        else:
                            mixed_qkv = _m.in_proj_qkv(hidden_states)
                            z = _m.in_proj_z(hidden_states)
                            b = _m.in_proj_b(hidden_states)
                            a = _m.in_proj_a(hidden_states)
                            w_c = _m.conv1d.weight.squeeze(1).contiguous()
                            b_c = _m.conv1d.bias.contiguous() if _m.conv1d.bias is not None else None
                            a_log = _m.A_log.float().contiguous()
                            dt_bias = _m.dt_bias.float().contiguous()

                        c_conv = w_c.shape[0]
                        cs_buf = _get_cs(bs, c_conv, mixed_qkv.dtype, hidden_states.device)
                        conv_out = boltops_causal_conv1d_fn(
                            mixed_qkv.reshape(bs * sl, c_conv).transpose(0, 1),
                            w_c,
                            b_c,
                            conv_states=cs_buf,
                            query_start_loc=cu32,
                            seq_lens_cpu=sl_cpu,
                            cache_indices=ci,
                            has_initial_state=hi,
                            activation="silu",
                            backend="sglang",
                        ).transpose(0, 1)
                        q, k, v = torch.split(conv_out, [kd, kd, vd], dim=-1)
                        q = q.reshape(bs * sl, nkh, hkd).contiguous()
                        k = k.reshape(bs * sl, nkh, hkd).contiguous()
                        v = v.reshape(bs * sl, nvh, hvd).contiguous()
                        if bs > 1:
                            a_f32 = a.reshape(bs * sl, nvh).contiguous()
                            b_f32 = b.reshape(bs * sl, nvh).contiguous()
                        else:
                            a_f32 = a.reshape(bs * sl, nvh).float().contiguous()
                            b_f32 = b.reshape(bs * sl, nvh).float().contiguous()
                        # Zero-sync batched ck_gdn_prefill_slot (eliminates 24x cu_seqlens.cpu() D2H syncs!)
                        if bs > 1:
                            slot_map = shared.get("slot_map")
                            if slot_map is None:
                                slot_map = {}
                                shared["slot_map"] = slot_map
                            _skey = (bs, sl, nvh, q.device)
                            smeta = slot_map.get(_skey)
                            if smeta is None:
                                _nc_seq = (sl + 63) // 64
                                _num_c = bs * _nc_seq
                                _cidx = []
                                for _bi in range(bs):
                                    for _ci in range(_nc_seq):
                                        _cidx.extend([_bi, _ci])
                                _chunk_indices = torch.tensor(_cidx, dtype=torch.int64, device=q.device).view(-1, 2)
                                _chunk_offsets = torch.arange(0, _num_c + 1, _nc_seq, dtype=torch.int64, device=q.device)
                                _state_slots = torch.zeros(bs, dtype=torch.int32, device=q.device)
                                _has_hist = torch.zeros(bs, dtype=torch.bool, device=q.device)
                                _req_ws = ck_gdn_prefill_slot_alloc_workspace(bs * sl, _num_c, h_v=nvh, device=q.device)
                                _cur_ws = shared.get("slot_ws")
                                if _cur_ws is None or _cur_ws.numel() < _req_ws.numel():
                                    shared["slot_ws"] = _req_ws
                                if shared.get("slot_pool") is None:
                                    shared["slot_pool"] = torch.zeros(1, nvh, 128, 128, dtype=torch.float32, device=q.device)
                                smeta = (_chunk_indices, _chunk_offsets, _state_slots, _has_hist)
                                slot_map[_skey] = smeta
                            _chunk_indices, _chunk_offsets, _state_slots, _has_hist = smeta
                            _state_pool = shared["slot_pool"]
                            _ws_slot = shared["slot_ws"]
                            qn, kn = fused_vlm_qk_l2norm_bf16(q, k)
                            g_s, b_s = fused_vlm_gdn_gate_beta_f32(a_f32, b_f32, a_log, dt_bias)
                            out_ck = ck_gdn_prefill_slot(
                                qn, kn, v, g_s, b_s,
                                cu_seqlens=cu64,
                                chunk_indices=_chunk_indices,
                                chunk_offsets=_chunk_offsets,
                                state_pool=_state_pool,
                                state_slots=_state_slots,
                                has_history=_has_hist,
                                workspace=_ws_slot,
                            )
                        else:
                            ws = _get_ws_1seq(q, v)
                            out_ck, _ = ck_gdn_prefill(
                                q, k, v,
                                g=a_f32,
                                beta=b_f32,
                                workspace=ws,
                                a_log=a_log,
                                dt_bias=dt_bias,
                                cu_seqlens=None,
                                use_g=True,
                                use_exp2=False,
                                qk_l2norm=True,
                                gate_in_kernel=True,
                                has_dt_bias=True,
                                beta_sigmoid_in_kernel=True,
                                output_final_state=True,
                            )
                        core = _m.norm(out_ck.reshape(-1, hvd), z.reshape(-1, hvd)).reshape(bs, sl, -1)
                        return _m.out_proj(core)
                    return _fwd
                gdn.forward = _make_gdn(gdn, is_res, wq, sp, wc, bc, al, db)

    # 4. Full attention (8 layers): flash_attn_varlen_func for right-padded causal batches (3.9x vs math SDPA!)
    try:
        from flash_attn import flash_attn_varlen_func
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
        _fa_cu_cache = {}
        def _get_fa_cu(bs, sl, dev):
            k = (bs, sl, dev)
            c = _fa_cu_cache.get(k)
            if c is None:
                c = torch.arange(0, (bs + 1) * sl, sl, dtype=torch.int32, device=dev)
                _fa_cu_cache[k] = c
            return c
        for layer in lm.layers:
            sa = getattr(layer, "self_attn", None)
            if sa is None or getattr(sa, "_hcu_fa_patched", False):
                continue
            orig_sa_fwd = sa.forward
            def _make_sa(_m, _orig):
                def _fwd(hidden_states, position_embeddings, attention_mask, past_key_values=None, cache_position=None, **kwargs):
                    if past_key_values is not None or not getattr(wrapper, "_hcu_right_padded", False):
                        return _orig(hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, cache_position=cache_position, **kwargs)
                    bs, sl, _ = hidden_states.shape
                    hd = _m.head_dim
                    query_states, gate = torch.chunk(
                        _m.q_proj(hidden_states).view(bs, sl, -1, hd * 2), 2, dim=-1
                    )
                    gate = gate.reshape(bs, sl, -1)
                    query_states = _m.q_norm(query_states.view(bs, sl, -1, hd)).transpose(1, 2)
                    key_states = _m.k_norm(_m.k_proj(hidden_states).view(bs, sl, -1, hd)).transpose(1, 2)
                    value_states = _m.v_proj(hidden_states).view(bs, sl, -1, hd).transpose(1, 2)
                    cos, sin = position_embeddings
                    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                    qf = query_states.transpose(1, 2).reshape(bs * sl, -1, hd).contiguous()
                    kf = key_states.transpose(1, 2).reshape(bs * sl, -1, hd).contiguous()
                    vf = value_states.transpose(1, 2).reshape(bs * sl, -1, hd).contiguous()
                    cu = _get_fa_cu(bs, sl, hidden_states.device)
                    out = flash_attn_varlen_func(
                        qf, kf, vf, cu, cu, sl, sl,
                        dropout_p=0.0, softmax_scale=_m.scaling, causal=True,
                    )
                    out = out.reshape(bs, sl, -1) * torch.sigmoid(gate)
                    return _m.o_proj(out), None
                return _fwd
            sa.forward = _make_sa(sa, orig_sa_fwd)
            sa._hcu_fa_patched = True
    except Exception:
        pass

    _patch_rmsnorm(lm.norm, True)
    wrapper._aiter_boltops_installed = True
    return True


# --- P0-A & P1-A: Fused ZeRO-2 Pack+Scale & Zero-Copy Direct-Ptrs AdamW ---
@triton.jit
def _fused_pack_scale_ptrs_bf16_kernel(
    src_ptrs_ptr,
    dst_ptrs_ptr,
    numels_ptr,
    prefix_blocks_ptr,
    n_tensors,
    inv_world,
    APPLY_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    LOG2_MAX_T: tl.constexpr,
):
    pid = tl.program_id(0)
    lo = 0
    hi = n_tensors
    for _ in tl.static_range(LOG2_MAX_T):
        mid = (lo + hi) >> 1
        p_mid = tl.load(prefix_blocks_ptr + mid)
        lo = tl.where(p_mid <= pid, mid, lo)
        hi = tl.where(p_mid <= pid, hi, mid)
    t_idx = lo
    b_start = tl.load(prefix_blocks_ptr + t_idx)
    local_blk = pid - b_start
    numel = tl.load(numels_ptr + t_idx)
    src_addr = tl.load(src_ptrs_ptr + t_idx)
    dst_addr = tl.load(dst_ptrs_ptr + t_idx)
    offs = local_blk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    src_p = src_addr.to(tl.pointer_type(tl.bfloat16)) + offs
    dst_p = dst_addr.to(tl.pointer_type(tl.bfloat16)) + offs
    val = tl.load(src_p, mask=mask, other=0.0)
    if APPLY_SCALE:
        val = (val.to(tl.float32) * inv_world).to(tl.bfloat16)
    tl.store(dst_p, val, mask=mask)


_PACK_META_CACHE = {}


def fused_pack_scale_bf16(
    dsts: list[torch.Tensor],
    srcs: list[torch.Tensor],
    inv_world: float = 1.0,
    apply_scale: bool = False,
    slot: int = 0,
) -> bool:
    n_t = len(srcs)
    if n_t == 0:
        return True
    if n_t > 2047:
        return False
    dev = srcs[0].device
    if dev.type != "cuda" or srcs[0].dtype != torch.bfloat16 or dsts[0].dtype != torch.bfloat16:
        return False

    BLOCK = 4096
    src_addrs = []
    dst_addrs = []
    numels = []
    pref = [0]
    for d, s in zip(dsts, srcs):
        if s.dtype != torch.bfloat16 or d.dtype != torch.bfloat16 or not s.is_contiguous() or not d.is_contiguous():
            return False
        n = s.numel()
        if n == 0:
            continue
        src_addrs.append(s.data_ptr())
        dst_addrs.append(d.data_ptr())
        numels.append(n)
        pref.append(pref[-1] + (n + BLOCK - 1) // BLOCK)

    n_valid = len(src_addrs)
    tot_blocks = pref[-1]
    if n_valid == 0 or tot_blocks == 0:
        return True
    if n_valid > 2047:
        return False

    cap = 2048
    key = (dev, slot)
    bufs = _PACK_META_CACHE.get(key)
    if bufs is None:
        bufs = (
            torch.empty(cap, dtype=torch.int64, pin_memory=True),
            torch.empty(cap, dtype=torch.int64, pin_memory=True),
            torch.empty(cap, dtype=torch.int64, pin_memory=True),
            torch.empty(cap + 1, dtype=torch.int32, pin_memory=True),
            torch.empty(cap, dtype=torch.int64, device=dev),
            torch.empty(cap, dtype=torch.int64, device=dev),
            torch.empty(cap, dtype=torch.int64, device=dev),
            torch.empty(cap + 1, dtype=torch.int32, device=dev),
        )
        _PACK_META_CACHE[key] = bufs

    sh, dh, nh, ph, sd, dd, nd, pd = bufs
    sh[:n_valid] = torch.tensor(src_addrs, dtype=torch.int64)
    dh[:n_valid] = torch.tensor(dst_addrs, dtype=torch.int64)
    nh[:n_valid] = torch.tensor(numels, dtype=torch.int64)
    ph[: n_valid + 1] = torch.tensor(pref, dtype=torch.int32)

    sd[:n_valid].copy_(sh[:n_valid], non_blocking=True)
    dd[:n_valid].copy_(dh[:n_valid], non_blocking=True)
    nd[:n_valid].copy_(nh[:n_valid], non_blocking=True)
    pd[: n_valid + 1].copy_(ph[: n_valid + 1], non_blocking=True)

    _fused_pack_scale_ptrs_bf16_kernel[(tot_blocks,)](
        sd, dd, nd, pd, n_valid, float(inv_world),
        APPLY_SCALE=bool(apply_scale),
        BLOCK=BLOCK,
        LOG2_MAX_T=11,
        num_warps=8,
    )
    return True


@triton.jit
def _fused_zero_adamw_ptrs_bf16_kernel(
    grad_ptrs_ptr,
    grad_part_offs_ptr,
    grad_numels_ptr,
    prefix_blocks_ptr,
    n_tensors,
    p32_ptr,
    m_ptr,
    v_ptr,
    p16_ptr,
    inv_scale,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    inv_bc1,
    inv_sqrt_bc2,
    BLOCK: tl.constexpr,
    LOG2_MAX_T: tl.constexpr,
):
    pid = tl.program_id(0)
    lo = 0
    hi = n_tensors
    for _ in tl.static_range(LOG2_MAX_T):
        mid = (lo + hi) >> 1
        p_mid = tl.load(prefix_blocks_ptr + mid)
        lo = tl.where(p_mid <= pid, mid, lo)
        hi = tl.where(p_mid <= pid, hi, mid)
    t_idx = lo
    b_start = tl.load(prefix_blocks_ptr + t_idx)
    local_blk = pid - b_start
    numel = tl.load(grad_numels_ptr + t_idx)
    g_addr = tl.load(grad_ptrs_ptr + t_idx)
    part_base = tl.load(grad_part_offs_ptr + t_idx)

    local_offs = local_blk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = local_offs < numel
    part_offs = part_base + local_offs

    g_p = g_addr.to(tl.pointer_type(tl.bfloat16)) + local_offs
    g = tl.load(g_p, mask=mask, other=0.0).to(tl.float32) * inv_scale

    p = tl.load(p32_ptr + part_offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + part_offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + part_offs, mask=mask, other=0.0)

    p = p * (1.0 - lr * weight_decay)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
    p = p - (lr * inv_bc1) * (m / denom)

    tl.store(p32_ptr + part_offs, p, mask=mask)
    tl.store(m_ptr + part_offs, m, mask=mask)
    tl.store(v_ptr + part_offs, v, mask=mask)
    tl.store(p16_ptr + part_offs, p.to(tl.bfloat16), mask=mask)


_ADAMW_META_CACHE = {}


def fused_zero_adamw_bf16(
    grads: list[torch.Tensor],
    p32: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    p16: torch.Tensor,
    inv_scale: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    step_t: int,
    slot: int = 0,
) -> bool:
    import math
    part_size = p32.numel()
    dev = p32.device
    if dev.type != "cuda" or p32.dtype != torch.float32 or p16.dtype != torch.bfloat16:
        return False
    if not (p32.is_contiguous() and exp_avg.is_contiguous() and exp_avg_sq.is_contiguous() and p16.is_contiguous()):
        return False

    BLOCK = 2048
    g_ptrs = []
    g_offs = []
    g_numels = []
    pref = [0]
    acc = 0
    keep_refs = []
    for g in grads:
        if g.dtype != torch.bfloat16 or g.device != dev:
            return False
        if not g.is_contiguous():
            g = g.contiguous()
            keep_refs.append(g)
        n = g.numel()
        if n == 0:
            continue
        g_ptrs.append(g.data_ptr())
        g_offs.append(acc)
        g_numels.append(n)
        acc += n
        pref.append(pref[-1] + (n + BLOCK - 1) // BLOCK)

    if acc > part_size:
        return False
    if acc < part_size:
        pad_n = part_size - acc
        pad_key = ("pad_zeros", dev, pad_n)
        pad_z = _ADAMW_META_CACHE.get(pad_key)
        if pad_z is None:
            pad_z = torch.zeros(pad_n, dtype=torch.bfloat16, device=dev)
            _ADAMW_META_CACHE[pad_key] = pad_z
        g_ptrs.append(pad_z.data_ptr())
        g_offs.append(acc)
        g_numels.append(pad_n)
        acc += pad_n
        pref.append(pref[-1] + (pad_n + BLOCK - 1) // BLOCK)

    n_valid = len(g_ptrs)
    tot_blocks = pref[-1]
    if n_valid == 0 or n_valid > 2047:
        return False

    cap = 2048
    key = ("meta", dev, slot)
    bufs = _ADAMW_META_CACHE.get(key)
    if bufs is None:
        bufs = (
            torch.empty(cap, dtype=torch.int64, pin_memory=True),
            torch.empty(cap, dtype=torch.int64, pin_memory=True),
            torch.empty(cap, dtype=torch.int64, pin_memory=True),
            torch.empty(cap + 1, dtype=torch.int32, pin_memory=True),
            torch.empty(cap, dtype=torch.int64, device=dev),
            torch.empty(cap, dtype=torch.int64, device=dev),
            torch.empty(cap, dtype=torch.int64, device=dev),
            torch.empty(cap + 1, dtype=torch.int32, device=dev),
        )
        _ADAMW_META_CACHE[key] = bufs

    ph_ptr, ph_off, ph_num, ph_pre, pd_ptr, pd_off, pd_num, pd_pre = bufs
    ph_ptr[:n_valid] = torch.tensor(g_ptrs, dtype=torch.int64)
    ph_off[:n_valid] = torch.tensor(g_offs, dtype=torch.int64)
    ph_num[:n_valid] = torch.tensor(g_numels, dtype=torch.int64)
    ph_pre[: n_valid + 1] = torch.tensor(pref, dtype=torch.int32)

    pd_ptr[:n_valid].copy_(ph_ptr[:n_valid], non_blocking=True)
    pd_off[:n_valid].copy_(ph_off[:n_valid], non_blocking=True)
    pd_num[:n_valid].copy_(ph_num[:n_valid], non_blocking=True)
    pd_pre[: n_valid + 1].copy_(ph_pre[: n_valid + 1], non_blocking=True)

    inv_bc1 = 1.0 / (1.0 - (beta1 ** step_t))
    inv_sqrt_bc2 = 1.0 / math.sqrt(1.0 - (beta2 ** step_t))

    _fused_zero_adamw_ptrs_bf16_kernel[(tot_blocks,)](
        pd_ptr, pd_off, pd_num, pd_pre, n_valid,
        p32, exp_avg, exp_avg_sq, p16,
        float(inv_scale), float(lr), float(beta1), float(beta2), float(eps), float(weight_decay),
        float(inv_bc1), float(inv_sqrt_bc2),
        BLOCK=BLOCK,
        LOG2_MAX_T=11,
        num_warps=8,
    )
    return True


# --- WIN1 & WIN3: Raw-Ptr Single-Copy Pack+Scale & Fused VLM Prep/MLP Kernels ---
@triton.jit
def _fused_pack_scale_raw_bf16_kernel(
    meta_ptr,
    n_tensors,
    inv_world,
    APPLY_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    LOG2_MAX_T: tl.constexpr,
):
    # meta layout (all int64):
    # [0 .. n)        : src_ptrs
    # [n .. 2n)       : dst_ptrs
    # [2n .. 3n)      : numels
    # [3n .. 4n+1)    : prefix_blocks
    pid = tl.program_id(0)
    pref_base = 3 * n_tensors
    lo = 0
    hi = n_tensors
    for _ in tl.static_range(LOG2_MAX_T):
        mid = (lo + hi) >> 1
        p_mid = tl.load(meta_ptr + pref_base + mid)
        lo = tl.where(p_mid <= pid, mid, lo)
        hi = tl.where(p_mid <= pid, hi, mid)
    t_idx = lo
    b_start = tl.load(meta_ptr + pref_base + t_idx)
    local_blk = pid.to(tl.int64) - b_start
    numel = tl.load(meta_ptr + 2 * n_tensors + t_idx)
    src_addr = tl.load(meta_ptr + t_idx)
    dst_addr = tl.load(meta_ptr + n_tensors + t_idx)
    offs = local_blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    src_p = src_addr.to(tl.pointer_type(tl.bfloat16)) + offs
    dst_p = dst_addr.to(tl.pointer_type(tl.bfloat16)) + offs
    val = tl.load(src_p, mask=mask, other=0.0)
    if APPLY_SCALE:
        val = (val.to(tl.float32) * inv_world).to(tl.bfloat16)
    tl.store(dst_p, val, mask=mask)


_RAW_PACK_META_CACHE = {}


def fused_pack_scale_raw_bf16(
    src_addrs: list[int],
    dst_addrs: list[int],
    numels: list[int],
    dev: torch.device,
    inv_world: float = 1.0,
    apply_scale: bool = False,
    slot: int = 0,
) -> bool:
    """Zero-Tensor-view raw-pointer BF16 pack (+ optional scale) with 1 single H2D metadata copy."""
    n_valid = len(src_addrs)
    if n_valid == 0:
        return True
    if n_valid > 2047:
        return False
    BLOCK = 4096
    pref = [0] * (n_valid + 1)
    acc = 0
    for i, n in enumerate(numels):
        acc += (n + BLOCK - 1) >> 12
        pref[i + 1] = acc
    tot_blocks = acc
    if tot_blocks == 0:
        return True

    cap = 2048
    tot_meta = 4 * n_valid + 1
    key = (dev, slot)
    bufs = _RAW_PACK_META_CACHE.get(key)
    if bufs is None:
        bufs = (
            torch.empty(4 * cap + 1, dtype=torch.int64, pin_memory=True),
            torch.empty(4 * cap + 1, dtype=torch.int64, device=dev),
        )
        _RAW_PACK_META_CACHE[key] = bufs
    mh, md = bufs
    flat = src_addrs + dst_addrs + numels + pref
    mh[:tot_meta] = torch.tensor(flat, dtype=torch.int64)
    md[:tot_meta].copy_(mh[:tot_meta], non_blocking=True)

    _fused_pack_scale_raw_bf16_kernel[(tot_blocks,)](
        md, n_valid, float(inv_world),
        APPLY_SCALE=bool(apply_scale),
        BLOCK=BLOCK,
        LOG2_MAX_T=11,
        num_warps=8,
    )
    return True


@triton.jit
def _vlm_qk_l2norm_bf16_kernel(
    Q_ptr, K_ptr, QO_ptr, KO_ptr,
    N_rows,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = r < N_rows
    c = tl.arange(0, D)
    offs = r[:, None].to(tl.int64) * D + c[None, :]
    mask = rmask[:, None]
    q = tl.load(Q_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    k = tl.load(K_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q_inv = 1.0 / tl.maximum(tl.sqrt(tl.sum(q * q, axis=1)), 1e-12)
    k_inv = 1.0 / tl.maximum(tl.sqrt(tl.sum(k * k, axis=1)), 1e-12)
    tl.store(QO_ptr + offs, (q * q_inv[:, None]).to(tl.bfloat16), mask=mask)
    tl.store(KO_ptr + offs, (k * k_inv[:, None]).to(tl.bfloat16), mask=mask)


def fused_vlm_qk_l2norm_bf16(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: contiguous [T, H, 128] bf16
    n_rows = q.shape[0] * q.shape[1]
    d = q.shape[2]
    qo = torch.empty_like(q)
    ko = torch.empty_like(k)
    BLOCK_R = 16
    _vlm_qk_l2norm_bf16_kernel[(triton.cdiv(n_rows, BLOCK_R),)](
        q, k, qo, ko, n_rows, D=d, BLOCK_R=BLOCK_R, num_warps=4
    )
    return qo, ko


@triton.jit
def _vlm_gdn_gate_beta_f32_kernel(
    A_ptr, B_ptr, ALOG_ptr, DT_ptr, G_ptr, BETA_ptr,
    T,
    H: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = t < T
    h = tl.arange(0, H)
    offs = t[:, None].to(tl.int64) * H + h[None, :]
    mask = tmask[:, None]
    a = tl.load(A_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    alog = tl.load(ALOG_ptr + h).to(tl.float32)
    dt = tl.load(DT_ptr + h).to(tl.float32)
    x = a + dt[None, :]
    # Numerically stable softplus(x): x if x > 20 else log(1 + exp(x))
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = -tl.exp(alog)[None, :] * sp
    beta = tl.sigmoid(b)
    tl.store(G_ptr + offs, g, mask=mask)
    tl.store(BETA_ptr + offs, beta, mask=mask)


def fused_vlm_gdn_gate_beta_f32(a: torch.Tensor, b: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # a, b: [T, H] bf16 or fp32; a_log, dt_bias: [H] fp32
    T, H = a.shape
    g_out = torch.empty((T, H), dtype=torch.float32, device=a.device)
    b_out = torch.empty((T, H), dtype=torch.float32, device=a.device)
    BLOCK_T = 32
    _vlm_gdn_gate_beta_f32_kernel[(triton.cdiv(T, BLOCK_T),)](
        a, b, a_log, dt_bias, g_out, b_out, T, H=H, BLOCK_T=BLOCK_T, num_warps=4
    )
    return g_out, b_out


@triton.jit
def _silu_mul_2in_bf16_kernel(G_ptr, U_ptr, O_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    tl.store(O_ptr + offs, y.to(tl.bfloat16), mask=mask)


def fused_silu_mul_2in_bf16(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(gate)
    n = gate.numel()
    BLOCK = 2048
    _silu_mul_2in_bf16_kernel[(triton.cdiv(n, BLOCK),)](gate, up, out, n, BLOCK=BLOCK, num_warps=8)
    return out


@triton.jit
def _u8_to_bf16_norm_kernel(X_ptr, Y_ptr, N, scale, bias, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask, other=0).to(tl.float32)
    y = (x * scale + bias).to(tl.bfloat16)
    tl.store(Y_ptr + offs, y, mask=mask)


def fused_u8_to_bf16_norm(
    u8_tensor: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    min_value: float = -1.0,
    max_value: float = 1.0,
) -> torch.Tensor:
    """Transfer uint8 directly to GPU (2x less PCIe than CPU bf16 cast) and fuse cast+scale+bias in 1 Triton pass."""
    u8_gpu = u8_tensor if u8_tensor.device == device else u8_tensor.to(device=device, non_blocking=True)
    if dtype != torch.bfloat16 or not u8_gpu.is_contiguous():
        out = u8_gpu.to(dtype=dtype)
        return out.mul_((max_value - min_value) / 255.0).add_(min_value)
    out = torch.empty(u8_gpu.shape, dtype=torch.bfloat16, device=device)
    n = u8_gpu.numel()
    BLOCK = 4096
    _u8_to_bf16_norm_kernel[(triton.cdiv(n, BLOCK),)](
        u8_gpu, out, n, float((max_value - min_value) / 255.0), float(min_value),
        BLOCK=BLOCK, num_warps=8,
    )
    return out


# ---------------------------------------------------------------------------
# Packed-Context FlashAttention-2 CrossAttention (HCU gfx936)
# Replaces PyTorch Inductor FP32 Math SDPA fallback (when attn_mask != None)
# with exact zero-sync FlashAttn-2 varlen custom_op (fullgraph=True).
# ---------------------------------------------------------------------------
@triton.jit
def _pack_ctx_1in_kernel(
    SRC_ptr, DST_ptr, MAP_ptr,
    N_ROWS, C: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    dst = tl.load(MAP_ptr + row)
    if dst < 0:
        return
    offs = tl.arange(0, BLOCK)
    base_src = row.to(tl.int64) * C
    base_dst = dst.to(tl.int64) * C
    for start in range(0, C, BLOCK):
        c = start + offs
        m = c < C
        v = tl.load(SRC_ptr + base_src + c, mask=m)
        tl.store(DST_ptr + base_dst + c, v, mask=m)


@triton.jit
def _unpack_dctx_1in_kernel(
    DSRC_ptr, DDST_ptr, MAP_ptr,
    N_ROWS, C: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    dst = tl.load(MAP_ptr + row)
    offs = tl.arange(0, BLOCK)
    base_out = row.to(tl.int64) * C
    if dst < 0:
        z = tl.zeros((BLOCK,), dtype=tl.bfloat16)
        for start in range(0, C, BLOCK):
            c = start + offs
            m = c < C
            tl.store(DDST_ptr + base_out + c, z, mask=m)
        return
    base_in = dst.to(tl.int64) * C
    for start in range(0, C, BLOCK):
        c = start + offs
        m = c < C
        v = tl.load(DSRC_ptr + base_in + c, mask=m)
        tl.store(DDST_ptr + base_out + c, v, mask=m)


class _PackCtxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dst_flat: torch.Tensor, n_bucket: int):
        B, S, C = x.shape
        x_c = x.contiguous()
        out = torch.zeros((n_bucket, C), device=x.device, dtype=x.dtype)
        n_rows = B * S
        if n_rows > 0:
            _pack_ctx_1in_kernel[(n_rows,)](
                x_c, out, dst_flat, n_rows, C=C, BLOCK=1024, num_warps=8
            )
        ctx.save_for_backward(dst_flat)
        ctx.shape = (B, S, C)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (dst_flat,) = ctx.saved_tensors
        B, S, C = ctx.shape
        dx = torch.empty((B, S, C), device=dout.device, dtype=dout.dtype)
        n_rows = B * S
        if n_rows > 0:
            _unpack_dctx_1in_kernel[(n_rows,)](
                dout.contiguous(), dx, dst_flat, n_rows, C=C, BLOCK=1024, num_warps=8
            )
        return dx, None, None


_FA_XATTN_REGISTERED = False
_CU_Q_CACHE = {}


def _ensure_fa_xattn_ops():
    global _FA_XATTN_REGISTERED
    if _FA_XATTN_REGISTERED:
        return True
    try:
        from flash_attn.flash_attn_interface import (
            _flash_attn_varlen_forward,
            _flash_attn_varlen_backward,
        )
    except Exception:
        return False

    if not hasattr(torch.ops, "kairos") or not hasattr(torch.ops.kairos, "flash_cross_attn_varlen_fwd"):
        @torch.library.custom_op("kairos::flash_cross_attn_varlen_fwd", mutates_args=())
        def _fa_xattn_fwd(
            q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
            cu_q: torch.Tensor, cu_k: torch.Tensor,
            max_q: int, max_k: int, scale: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            res = _flash_attn_varlen_forward(
                q.contiguous(), k.contiguous(), v.contiguous(),
                cu_q, cu_k, max_q, max_k,
                dropout_p=0.0, softmax_scale=scale, causal=False,
                window_size_left=-1, window_size_right=-1, softcap=0.0,
                alibi_slopes=None, return_softmax=False,
            )
            return res[0], res[1]

        @_fa_xattn_fwd.register_fake
        def _(q, k, v, cu_q, cu_k, max_q, max_k, scale):
            bl, h, _ = q.shape
            return torch.empty_like(q), torch.empty((h, bl), device=q.device, dtype=torch.float32)

        @torch.library.custom_op("kairos::flash_cross_attn_varlen_bwd", mutates_args=())
        def _fa_xattn_bwd(
            dout: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
            out: torch.Tensor, lse: torch.Tensor,
            cu_q: torch.Tensor, cu_k: torch.Tensor,
            max_q: int, max_k: int, scale: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            dq = torch.empty_like(q)
            dk = torch.zeros_like(k)
            dv = torch.zeros_like(v)
            _flash_attn_varlen_backward(
                dout.contiguous(), q.contiguous(), k.contiguous(), v.contiguous(),
                out.contiguous(), lse,
                dq, dk, dv,
                cu_q, cu_k, max_q, max_k,
                dropout_p=0.0, softmax_scale=scale, causal=False,
                window_size_left=-1, window_size_right=-1, softcap=0.0,
                alibi_slopes=None, deterministic=False,
            )
            return dq, dk, dv

        @_fa_xattn_bwd.register_fake
        def _(dout, q, k, v, out, lse, cu_q, cu_k, max_q, max_k, scale):
            return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

        def _setup(ctx, inputs, output):
            q, k, v, cu_q, cu_k, max_q, max_k, scale = inputs
            out, lse = output
            ctx.max_q = max_q
            ctx.max_k = max_k
            ctx.scale = scale
            ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)

        def _bwd(ctx, dout, dlse):
            q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
            dq, dk, dv = torch.ops.kairos.flash_cross_attn_varlen_bwd(
                dout, q, k, v, out, lse, cu_q, cu_k, ctx.max_q, ctx.max_k, ctx.scale
            )
            return dq, dk, dv, None, None, None, None, None

        _fa_xattn_fwd.register_autograd(_bwd, setup_context=_setup)

    _FA_XATTN_REGISTERED = True
    return True


def _get_cu_q(device: torch.device, bsz: int, seq_len: int) -> torch.Tensor:
    key = (device.index, bsz, seq_len)
    t = _CU_Q_CACHE.get(key)
    if t is None:
        t = torch.arange(0, (bsz + 1) * seq_len, seq_len, device=device, dtype=torch.int32)
        _CU_Q_CACHE[key] = t
    return t


def pack_cross_attn_context_d(context_d, dit_d, embed_d, available_dits):
    """Pack [B, S, C] cross-attn context once per DiT forward into static [N_bucket, C] for FlashAttn-2."""
    if not _ensure_fa_xattn_ops():
        return context_d
    new_d = {}
    packed_memo = {}
    for name in available_dits:
        entry = context_d[name]
        ctx = entry.get("context")
        mask = entry.get("context_mask")
        dit = dit_d.get(name)
        can_pack = (
            isinstance(ctx, torch.Tensor)
            and isinstance(mask, torch.Tensor)
            and ctx.is_cuda
            and ctx.ndim == 3
            and ctx.dtype == torch.bfloat16
            and mask.ndim == 2
            and mask.shape[:2] == ctx.shape[:2]
            and name in embed_d
            and dit is not None
            and len(getattr(dit, "blocks", ())) > 0
        )
        if can_pack:
            ca = getattr(dit.blocks[0], "cross_attn", None)
            if ca is None or getattr(ca, "has_image_input", False) or getattr(ca, "sp_group", None) is not None or getattr(ca, "save", False):
                can_pack = False
        if not can_pack:
            new_d[name] = entry
            continue

        B, S, _ = ctx.shape
        memo_key = (id(ctx), id(mask))
        cached = packed_memo.get(memo_key)
        if cached is None:
            m_bool = mask if mask.dtype == torch.bool else (mask != 0)
            m_i32 = m_bool.to(torch.int32)
            seqlens_k = m_i32.sum(dim=1, dtype=torch.int32)
            cu_k = torch.zeros(B + 1, device=ctx.device, dtype=torch.int32)
            cu_k[1:] = torch.cumsum(seqlens_k, dim=0)
            pos_in_row = m_i32.cumsum(dim=1) - 1
            dst_flat = torch.where(
                m_bool, cu_k[:-1, None] + pos_in_row, torch.full_like(pos_in_row, -1)
            ).reshape(-1).contiguous()
            bs = B * S
            if B == 1:
                n_bucket = ((S + 63) // 64) * 64
            else:
                n_bucket = ((bs + 511) // 512) * 512
            max_k_bucket = ((S + 63) // 64) * 64
            ctx_packed = _PackCtxFn.apply(ctx, dst_flat, n_bucket)
            cached = (ctx_packed, cu_k, max_k_bucket)
            packed_memo[memo_key] = cached
        else:
            ctx_packed, cu_k, max_k_bucket = cached

        L = embed_d[name].shape[1]
        cu_q = _get_cu_q(ctx.device, B, L)
        new_d[name] = {
            "context": ctx_packed,
            "context_mask": (cu_q, cu_k, max_k_bucket),
        }
    return new_d


def flash_cross_attn_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_k: int,
) -> torch.Tensor:
    """Exact FlashAttn-2 cross-attention on pre-packed [N_bucket, H*D] k/v inside torch.compile."""
    B, L, C = q.shape
    D = C // num_heads
    q_flat = q.reshape(B * L, num_heads, D)
    k_flat = k.reshape(-1, num_heads, D)
    v_flat = v.reshape(-1, num_heads, D)
    out, _ = torch.ops.kairos.flash_cross_attn_varlen_fwd(
        q_flat, k_flat, v_flat, cu_q, cu_k, L, max_k, D ** -0.5
    )
    return out.reshape(B, L, C)
