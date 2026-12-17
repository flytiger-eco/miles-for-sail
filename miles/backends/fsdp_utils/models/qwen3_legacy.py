"""Match deterministic SGLang FA3 rollout precision for legacy dense Qwen3 using its CUDA kernels."""

from types import MethodType

import torch
from sglang.srt.layers.activation import silu_and_mul
from transformers.integrations.flash_attention import flash_attention_forward
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast


def _norm_fp32(norm, x, residual):
    """Normalize the unrounded FP32 sum and return the residual in the activation dtype."""
    dtype = x.dtype
    x = x.to(torch.float32)
    if residual is not None:
        x = x + residual.to(torch.float32)
    residual = x.to(dtype)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + norm.variance_epsilon)
    w = norm.weight.to(torch.float32)
    x = w * x
    return x.to(dtype), residual


def _decoder_forward(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    use_cache=False,
    position_embeddings=None,
    residual=None,
    **kwargs,
):
    if residual is None:
        # The first decoder input follows SGLang's no-residual fused RMSNorm
        # dispatch. Subsequent norms with residuals use its native FP32 path.
        residual = hidden_states
        h = _rmsnorm_fwd(self.input_layernorm, hidden_states)
    else:
        h, residual = _norm_fp32(self.input_layernorm, hidden_states, residual)
    h, _ = self.self_attn(
        hidden_states=h,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    h, residual = _norm_fp32(self.post_attention_layernorm, h, residual)
    h = self.mlp(h)
    return h, residual


def _model_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    use_cache=None,
    **kwargs,
):
    if past_key_values is not None or use_cache:
        raise NotImplementedError("Legacy training does not support the HF KV cache; SGLang handles rollout")
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Provide exactly one of input_ids and inputs_embeds")
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    if position_ids is None:
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

    mask_kwargs = {
        "config": self.config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
    }
    causal_mask = create_causal_mask(**mask_kwargs)

    hidden_states = inputs_embeds
    residual = None
    position_embeddings = self.rotary_emb(hidden_states, position_ids)
    for decoder_layer in self.layers[: self.config.num_hidden_layers]:
        hidden_states, residual = decoder_layer(
            hidden_states,
            attention_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            residual=residual,
            **kwargs,
        )
    hidden_states, _ = _norm_fp32(self.norm, hidden_states, residual)
    return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=None)


def _rotary_forward(self, x, position_ids, **kwargs):
    """Compute FP32 frequencies, cosines, and sines on the activation device using the supplied positions."""
    params = self.config.rope_parameters
    if params["rope_type"] != "default":
        raise NotImplementedError("Legacy alignment supports only default RoPE")
    dim = self.config.head_dim
    inv_freq = 1.0 / (params["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.float32, device=x.device) / dim))
    freqs = torch.einsum("bi,j->bij", position_ids.to(device=x.device, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Match fused rollout RoPE by rounding the sine product in FP32 before fusing the cosine multiply-add."""
    half = q.shape[-1] // 2
    c = cos[..., :half].float().unsqueeze(unsqueeze_dim)
    s = sin[..., :half].float().unsqueeze(unsqueeze_dim)

    def rotate(x):
        a, b = x.float().chunk(2, dim=-1)
        first = torch.addcmul(-(b * s), a, c)
        second = torch.addcmul(a * s, b, c)
        return torch.cat((first, second), dim=-1).to(x.dtype)

    return rotate(q), rotate(k)


class _FusedRMSNorm(torch.autograd.Function):
    """Use the rollout RMSNorm kernel in forward and compute input and weight gradients analytically."""

    @staticmethod
    def forward(ctx, x, weight, eps):
        from sglang.srt.batch_invariant_ops import rms_norm_batch_invariant

        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        return rms_norm_batch_invariant(x.contiguous(), weight.contiguous(), eps)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + ctx.eps)
        normalized = xf * rstd
        g = grad_output.float()
        gw = g * weight.float()
        dx = rstd * (gw - normalized * (gw * normalized).mean(-1, keepdim=True))
        dw = (g * normalized).sum(dim=0)
        return dx.to(x.dtype), dw.to(weight.dtype), None


def _rmsnorm_fwd(self, hidden_states):
    shape = hidden_states.shape
    x = hidden_states.reshape(-1, shape[-1])
    return _FusedRMSNorm.apply(x, self.weight, self.variance_epsilon).reshape(shape)


class _FusedSwiGLU(torch.autograd.Function):
    """Use the rollout SwiGLU kernel and compute gate and up gradients in FP32."""

    @staticmethod
    def forward(ctx, gate, up):
        ctx.save_for_backward(gate, up)
        return silu_and_mul(torch.cat((gate, up), dim=-1))

    @staticmethod
    def backward(ctx, grad_output):
        gate, up = ctx.saved_tensors
        x, y, g = gate.float(), up.float(), grad_output.float()
        s = torch.sigmoid(x)
        dg = g * y * s * (1 + x * (1 - s))
        du = g * x * s
        return dg.to(gate.dtype), du.to(up.dtype)


def _mlp_forward(self, x):
    gate = self.gate_proj(x)
    up = self.up_proj(x)
    return self.down_proj(_FusedSwiGLU.apply(gate, up))


def _attention_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    """Match rollout RoPE rounding, then delegate packed attention to Transformers."""
    if past_key_values is not None:
        raise NotImplementedError("Legacy training does not support the HF KV cache")
    shape = hidden_states.shape[:-1]
    heads = (*shape, -1, self.head_dim)
    q = self.q_norm(self.q_proj(hidden_states).view(heads)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(heads)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(heads).transpose(1, 2)
    q, k = _apply_rotary_pos_emb(q, k, *position_embeddings)
    out, weights = flash_attention_forward(
        self,
        q,
        k,
        v,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    return self.o_proj(out.reshape(*shape, -1).contiguous()), weights


def apply_legacy_qwen3_precision_alignment(model, args) -> None:
    """Adapt this legacy Qwen3 FSDP instance while preserving global HF classes and the formal contract."""
    if model.config.model_type != "qwen3":
        raise ValueError("Legacy alignment requires dense Qwen3")
    if model.config.rope_parameters["rope_type"] != "default":
        raise NotImplementedError("Legacy alignment supports only default RoPE")
    if model.config.head_dim != 128 or model.config.hidden_act != "silu" or model.config.attention_dropout:
        raise ValueError("Legacy Qwen3 precision alignment requires head_dim=128, SwiGLU and zero attention dropout")
    if any(layer.self_attn.sliding_window is not None for layer in model.model.layers):
        raise ValueError("Legacy Qwen3 precision alignment requires full causal attention")
    if (
        not args.true_on_policy_mode
        or not args.backend.bf16
        or args.backend.fp16
        or args.backend.attn_implementation != "flash_attention_3"
        or args.sglang.common_value("attention_backend") != "fa3"
        or args.sglang.common_value("rl_on_policy_target") != "fsdp"
        or args.sglang.common_value("true_on_policy_contract") is not None
        or not args.sglang.common_value("enable_deterministic_inference")
        or args.log_probs_backend != "torch"
    ):
        raise ValueError(
            "--legacy-qwen3-precision-alignment requires legacy BF16 true-on-policy with HF flash_attention_3, "
            "torch log-probs and deterministic SGLang fa3 targeting fsdp"
        )
    base = model.model
    base.forward = MethodType(_model_forward, base)
    base.rotary_emb.forward = MethodType(_rotary_forward, base.rotary_emb)
    for layer in base.layers:
        # Keep parameters in BF16 and preserve the shared FP32 cosine and sine inputs in FSDP.
        layer._fsdp_preserve_input_dtypes = True
        layer.forward = MethodType(_decoder_forward, layer)
        layer.mlp.forward = MethodType(_mlp_forward, layer.mlp)
        layer.self_attn.forward = MethodType(_attention_forward, layer.self_attn)
        for norm in (layer.self_attn.q_norm, layer.self_attn.k_norm):
            norm.forward = MethodType(_rmsnorm_fwd, norm)
