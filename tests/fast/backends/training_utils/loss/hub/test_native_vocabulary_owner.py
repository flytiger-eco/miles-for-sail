import pytest
import torch
from tests.fast.backends.training_utils.backend_owner_fixtures import native_backend_owner_state
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args

from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy

__all__ = ["native_backend_owner_state"]


class TestNativeVocabularyOwnership:
    @pytest.mark.parametrize(
        "loss_type,legacy", [("policy_loss", False), ("score_centering", False), ("policy_loss", True)]
    )
    def test_native_scoring_uses_all_logits_without_a_megatron_vocab_field(
        self, native_backend_owner_state: None, loss_type: str, legacy: bool
    ) -> None:
        """Native scoring retains its whole vocabulary without reading Megatron-only padding metadata."""
        args = make_args(loss_type=loss_type, true_on_policy_mode=loss_type != "score_centering")
        args.train_backend = "fsdp"
        args.backend.legacy_qwen3_precision_alignment = legacy
        args.backend.bf16 = legacy
        args.log_probs_chunk_size = 1
        del args.backend.vocab_size
        logits = torch.tensor([[[0.0, 0.0, 2.0, 2.0]] * 3], requires_grad=True)

        result = get_log_probs_and_entropy(
            logits,
            args=args,
            unconcat_tokens=[torch.tensor([0, 1, 0])],
            total_lengths=[3],
            response_lengths=[2],
            with_entropy=True,
        )

        log_probs = logits[0, :2].log_softmax(dim=-1)
        expected = log_probs[[0, 1], [1, 0]]
        scores = result["log_probs"][0]
        torch.testing.assert_close(scores, expected.bfloat16() if legacy else expected)
        scores.sum().backward()
        assert logits.grad.abs().sum() > 0
        torch.testing.assert_close(result["entropy"][0], -(log_probs.exp() * log_probs).sum(dim=-1))
