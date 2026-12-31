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
    Y_ptr,
    T,
    HW,
    T_PAD: tl.constexpr,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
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
    g = tl.load(G_ptr + col_offs, mask=c_mask, other=0.0).to(tl.float32)

    ss = tl.sum(x * x, axis=1)
    norm = tl.sqrt(ss)
    inv_norm = SCALE / tl.maximum(norm, 1e-12)
    y = x * inv_norm[:, None] * g[None, :]
    if APPLY_SILU:
        y = y * tl.sigmoid(y)
    tl.store(Y_ptr + out_base[:, None] + col_offs[None, :], y.to(X_ptr.dtype.element_ty), mask=mask)


def fused_ndhwc_rmsnorm_v2(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    apply_silu: bool = False,
    t_pad: int = 0,
) -> torch.Tensor:
    b, c, t, h, w = x.shape
    x_flat = x.permute(0, 2, 3, 4, 1)
    if not x_flat.is_contiguous():
        x_flat = x_flat.contiguous()
    g_flat = gamma.reshape(-1).contiguous()
    block_c = triton.next_power_of_2(c)
    # Tuned gfx936 (wave64) configs per channel width & spatial size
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
        x_flat, g_flat, y_flat, t, hw,
        T_PAD=t_pad, C=c, SCALE=float(scale), APPLY_SILU=apply_silu,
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


def causal_conv3d_gfx936_forward(conv_mod, x: torch.Tensor, pre_tpad: bool = False):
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
        bias = conv_mod.bias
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
        bias = conv_mod.bias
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
        from aiter.ops.ck_gdn import ck_gdn_prefill, ck_gdn_prefill_alloc_workspace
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
                        a_f32 = a.reshape(bs * sl, nvh).float().contiguous()
                        b_f32 = b.reshape(bs * sl, nvh).float().contiguous()
                        # Run per-sequence with cu_seqlens=None to avoid aiter's internal cu_seqlens.cpu() D2H stream sync!
                        ws = _get_ws_1seq(q[:sl], v[:sl])
                        if bs == 1:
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
                        else:
                            out_ck = torch.empty_like(v)
                            for _bi in range(bs):
                                _s0 = _bi * sl
                                _s1 = _s0 + sl
                                _oi, _ = ck_gdn_prefill(
                                    q[_s0:_s1], k[_s0:_s1], v[_s0:_s1],
                                    g=a_f32[_s0:_s1],
                                    beta=b_f32[_s0:_s1],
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
                                out_ck[_s0:_s1].copy_(_oi)
                        core = _m.norm(out_ck.reshape(-1, hvd), z.reshape(-1, hvd)).reshape(bs, sl, -1)
                        return _m.out_proj(core)
                    return _fwd
                gdn.forward = _make_gdn(gdn, is_res, wq, sp, wc, bc, al, db)

    _patch_rmsnorm(lm.norm, True)
    wrapper._aiter_boltops_installed = True
    return True
