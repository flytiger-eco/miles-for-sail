from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config
from transformers.models.qwen3 import modeling_qwen3
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from miles.backends.fsdp_utils.adaptations.precision import apply_fp32_master, default_precision_policy
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.backends.fsdp_utils.models.qwen3 import (
    Qwen3FinalRMSNorm,
    apply_qwen3_dense_true_on_policy_patch,
    resolve_qwen3_dense_sync_dtype,
)
from miles.true_on_policy.contracts import QWEN3_DENSE_TRUE_ON_POLICY_V1


def resolve_precision_policy(hf_config, args):
    return resolve_arch_adapter(hf_config).resolve_precision(default_precision_policy(args), args)


def test_qwen3_patch_changes_only_final_norm_and_is_idempotent():
    config = _tiny_config()
    model = modeling_qwen3.Qwen3ForCausalLM(config)
    final_norm = model.model.norm
    final_norm_weight = final_norm.weight

    assert apply_qwen3_dense_true_on_policy_patch(model)
    assert not apply_qwen3_dense_true_on_policy_patch(model)

    assert model.model.norm is final_norm
    assert model.model.norm.weight is final_norm_weight
    assert isinstance(model.model.norm, Qwen3FinalRMSNorm)
    assert type(model.model.layers[0].input_layernorm) is modeling_qwen3.Qwen3RMSNorm
    assert type(model.model.layers[0].post_attention_layernorm) is modeling_qwen3.Qwen3RMSNorm
    assert type(model.model.layers[0].self_attn.q_norm) is modeling_qwen3.Qwen3RMSNorm
    assert "model.norm.weight" in model.state_dict()

    later_nonformal_model = modeling_qwen3.Qwen3ForCausalLM(config)
    assert type(later_nonformal_model.model.norm) is modeling_qwen3.Qwen3RMSNorm


def _tiny_config(num_layers=1, head_dim=8):
    return Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=head_dim,
    )


def test_qwen3_model_patch_is_contract_gated(monkeypatch):
    from miles.backends.fsdp_utils.models import qwen3 as qwen3_model

    calls = []
    monkeypatch.setattr(
        qwen3_model,
        "apply_qwen3_dense_true_on_policy_patch",
        lambda model: calls.append(model),
    )
    model = object()
    formal_contract = QWEN3_DENSE_TRUE_ON_POLICY_V1.name

    for model_type, true_on_policy_mode, contract, fp16 in [
        ("qwen3", False, formal_contract, False),
        ("qwen3", True, None, False),
        ("qwen3_moe", True, formal_contract, False),
        ("qwen3", True, formal_contract, True),
    ]:
        resolve_arch_adapter(SimpleNamespace(model_type=model_type)).patch_model(
            model,
            SimpleNamespace(
                backend=SimpleNamespace(fp16=fp16),
                true_on_policy_mode=true_on_policy_mode,
                sglang=make_sglang_config(true_on_policy_contract=contract),
            ),
        )
    assert calls == []

    args = SimpleNamespace(
        backend=SimpleNamespace(fp16=False),
        true_on_policy_mode=True,
        sglang=make_sglang_config(true_on_policy_contract=formal_contract),
    )
    resolve_arch_adapter(SimpleNamespace(model_type="qwen3")).patch_model(model, args)
    assert calls == [model]


def test_qwen3_final_norm_uses_contract_rounding_order():
    norm = Qwen3FinalRMSNorm(16, eps=1e-6).to(torch.float32)
    torch.manual_seed(1)
    norm.weight.data.copy_(torch.randn_like(norm.weight))
    hidden_states = torch.randn(4, 16, dtype=torch.float32)

    output = norm(hidden_states)

    normalized = hidden_states * torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
    expected = norm.weight.to(torch.bfloat16) * normalized.to(torch.bfloat16)
    cast_after_fp32_multiply = (norm.weight * normalized).to(torch.bfloat16)
    assert output.dtype is torch.bfloat16
    assert torch.equal(output, expected)
    assert not torch.equal(output, cast_after_fp32_multiply)


@pytest.mark.parametrize(
    "name",
    [
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight",
    ],
)
def test_qwen3_formal_sync_preserves_fp32_contract_parameters(name):
    assert resolve_qwen3_dense_sync_dtype(name, torch.bfloat16) is torch.float32


@pytest.mark.parametrize(
    "name",
    [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.norm.weight",
        "lm_head.weight",
    ],
)
def test_qwen3_formal_sync_keeps_bf16_math_parameters_at_checkpoint_dtype(name):
    assert resolve_qwen3_dense_sync_dtype(name, torch.bfloat16) is torch.bfloat16


def test_qwen3_formal_sync_preserves_post_update_fp32_values():
    model = modeling_qwen3.Qwen3ForCausalLM(_tiny_config()).to(torch.bfloat16)
    policy = resolve_precision_policy(
        model.config,
        SimpleNamespace(
            backend=SimpleNamespace(fp16=False, keep_fp32_master=True),
            true_on_policy_mode=True,
            sglang=make_sglang_config(true_on_policy_contract=QWEN3_DENSE_TRUE_ON_POLICY_V1.name),
        ),
    )
    model = apply_fp32_master(model, policy.sync_dtype_resolver)

    fp32_name = "model.layers.0.input_layernorm.weight"
    bf16_name = "model.norm.weight"
    params = dict(model.named_parameters())
    with torch.no_grad():
        params[fp32_name].add_(1e-6)
        params[bf16_name].add_(1e-6)

    sync_dtypes = model._fsdp_sync_dtypes
    fp32_synced = params[fp32_name].to(sync_dtypes[fp32_name])
    bf16_synced = params[bf16_name].to(sync_dtypes[bf16_name])

    assert torch.equal(fp32_synced, params[fp32_name])
    assert not torch.equal(bf16_synced.to(torch.float32), params[bf16_name])


def test_qwen3_ref_model_uses_fp32_master_storage(monkeypatch):
    from miles.backends.fsdp_utils import actor as actor_module

    config = _tiny_config()
    args = SimpleNamespace(
        backend=SimpleNamespace(
            attn_implementation="eager", fp16=False, keep_fp32_master=True, legacy_qwen3_precision_alignment=False
        ),
        true_on_policy_mode=True,
        sglang=make_sglang_config(true_on_policy_contract=QWEN3_DENSE_TRUE_ON_POLICY_V1.name),
    )
    actor = object.__new__(actor_module.FSDPTrainRayActor)
    actor.args = args
    actor.hf_config = config
    actor.arch_adapter = resolve_arch_adapter(config)
    actor.hub_kernels = actor_module.HubKernels()
    actor.precision_policy = resolve_precision_policy(config, args)
    actor._get_init_weight_context_manager = lambda: nullcontext
    actor._get_model_cls = lambda: SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: modeling_qwen3.Qwen3ForCausalLM(config).to(torch.bfloat16)
    )
    actor._fsdp2_load_full_state_dict = lambda model, full_state, device_mesh, cpu_offload: model

    mesh = object()
    captured = {}

    def capture_apply_fsdp2(model, **kwargs):
        captured["dtypes"] = {param.dtype for param in model.parameters()}
        captured["sync_dtypes"] = model._fsdp_sync_dtypes
        return model

    monkeypatch.setattr(actor_module.os.path, "isdir", lambda path: True)
    monkeypatch.setattr(actor_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(
        actor_module,
        "get_parallel_state",
        lambda: SimpleNamespace(get_mesh=lambda name: {"fsdp": mesh}[name]),
    )
    monkeypatch.setattr(actor_module, "apply_fsdp2", capture_apply_fsdp2)

    ref = actor._create_ref_model("/checkpoint")

    assert captured["dtypes"] == {torch.float32}
    assert captured["sync_dtypes"]["model.embed_tokens.weight"] is torch.float32
    assert captured["sync_dtypes"]["model.layers.0.self_attn.q_proj.weight"] is torch.bfloat16
    assert {param.dtype for param in ref.parameters()} == {torch.float32}


def _reference_norm(x, weight, eps):
    return weight * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def _reference_swiglu(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


def test_legacy_backward_matches_native_autograd(monkeypatch):
    from miles.backends.fsdp_utils.models import qwen3_legacy as legacy

    monkeypatch.setattr(legacy, "_rollout_norm", _reference_norm)
    monkeypatch.setattr(legacy, "_rollout_swiglu", _reference_swiglu)
    x = torch.randn(5, 8, requires_grad=True)
    weight = torch.randn(8, requires_grad=True)
    up = torch.randn_like(x, requires_grad=True)
    grad = torch.randn_like(x)
    actual = legacy._FusedSwiGLU.apply(legacy._FusedRMSNorm.apply(x, weight, 1e-6), up)
    expected = _reference_swiglu(torch.cat((_reference_norm(x, weight, 1e-6), up), -1))
    inputs = (x, weight, up)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad))


def test_legacy_residual_gradients_survive_reentrant_checkpointing(monkeypatch):
    from miles.backends.fsdp_utils.models import qwen3_legacy as legacy

    def attention(module, q, k, v, mask, **kwargs):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return out.transpose(1, 2), None

    monkeypatch.setattr(legacy, "_rollout_norm", _reference_norm)
    monkeypatch.setattr(legacy, "_rollout_swiglu", _reference_swiglu)
    monkeypatch.setattr(legacy, "flash_attention_forward", attention)
    config = _tiny_config(num_layers=3, head_dim=128)
    model = modeling_qwen3.Qwen3ForCausalLM(config).train()
    legacy.apply_legacy_qwen3_precision_alignment(model)

    def run():
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False).logits
        logits.square().mean().backward()
        return logits.detach(), [p.grad.clone() for p in model.parameters()]

    expected = run()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    torch.testing.assert_close(run(), expected)


@pytest.mark.parametrize(
    "options,overrides,tp,error",
    [
        ({}, {}, 1, None),
        ({"train_backend": "torchtitan"}, {}, 1, "FSDP"),
        ({"rollout_temperature": 0.7}, {}, 1, "temperature"),
        ({}, {"dtype": "float16"}, 1, "BF16"),
        ({}, {"enable_fp32_lm_head": True}, 1, "BF16"),
        ({}, {"kv_cache_dtype": "fp8_e4m3"}, 1, "BF16"),
        ({}, {"true_on_policy_contract": "formal"}, 1, "without a contract"),
        ({}, {}, 2, "TP=1"),
    ],
)
def test_legacy_actor_validation(options, overrides, tp, error):
    from miles.backends.fsdp_utils.arguments import validate_legacy_qwen3_alignment

    args = SimpleNamespace(
        train_backend=options.get("train_backend", "fsdp"),
        rollout_temperature=options.get("rollout_temperature", 1.0),
        true_on_policy_mode=True,
        deterministic_mode=True,
        bf16=True,
        fp16=False,
        attn_implementation="flash_attention_3",
        log_probs_backend="torch",
    )
    actor = make_sglang_config(
        dtype="auto",
        kv_cache_dtype="auto",
        enable_fp32_lm_head=False,
        attention_backend="fa3",
        rl_on_policy_target="fsdp",
        true_on_policy_contract=None,
        enable_deterministic_inference=True,
    )
    reward = make_sglang_config().models[0].model_copy(update={"update_weights": False})
    reward.server_groups[0].overrides["attention_backend"] = "fa2"
    actor.models.append(reward)
    groups = actor.models[0].server_groups
    groups[0] = groups[0].model_copy(update={"num_gpus_per_engine": tp, "overrides": overrides})
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        validate_legacy_qwen3_alignment(args, actor, SimpleNamespace(dtype=torch.bfloat16))
