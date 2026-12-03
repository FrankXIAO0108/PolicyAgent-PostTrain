"""Score the student's actual completion under a frozen, local counter GPT-2."""
from dataclasses import dataclass
from pathlib import Path

from . import sft_lm as lm
from .credit import token_prefix_hashes
from .sft_token_evidence import CODEC_SHA256
from .teacher import Observation, Prediction


@dataclass(frozen=True)
class ScoredCompletion:
    """An episode-scoped ScoreProvider. Looking up a position does no model work."""

    observations: tuple[Observation, ...]

    def observe(self, prediction: Prediction) -> Observation:
        if not isinstance(prediction, Prediction) or prediction.token_position >= len(self.observations):
            raise ValueError("Prediction position is outside the scored completion")
        result = self.observations[prediction.token_position]
        if prediction != result.binding:
            raise ValueError("Prediction differs from the scored episode, token, prefix or vocabulary")
        return result


class LocalTeacher:
    tokenizer_sha256 = CODEC_SHA256

    def __init__(self, checkpoint: Path, *, expected_model_sha256: str):
        import torch

        with torch.device("cpu"):
            model = lm.load_checkpoint(checkpoint)
        self._model_version = lm.weights_sha256(model)
        if not isinstance(expected_model_sha256, str) or self.model_version != expected_model_sha256.lower():
            raise ValueError("Local teacher weights differ from the expected checkpoint")
        self._model = model.requires_grad_(False).eval()

    @property
    def model_version(self):
        return self._model_version

    def verify_frozen(self) -> str:
        """Check live teacher state at the run boundary and return the measured hash."""
        actual = lm.weights_sha256(self._model)
        if (actual != self.model_version or any(m.training for m in self._model.modules())
                or any(p.requires_grad for p in self._model.parameters())):
            raise ValueError("Teacher weights or frozen evaluation mode changed during the run")
        return actual

    def score(self, episode_id: str, prompt_ids, completion_ids) -> ScoredCompletion:
        """Return full distributions on student-emitted positions in one causal forward."""
        import torch

        prefix, emitted = tuple(prompt_ids), tuple(completion_ids)
        if not isinstance(episode_id, str) or not episode_id.strip() or not emitted:
            raise ValueError("A named episode and nonempty student emission are required")
        if any(type(i) is not int or not 0 <= i < lm.VOCAB_SIZE for i in (*prefix, *emitted)):
            raise ValueError("Token ID outside the counter vocabulary")
        if len(prefix) < 2 or prefix[0] != lm.BOS or prefix[-1] != lm.SEP or any(i > 255 for i in prefix[1:-1]):
            raise ValueError("Prompt does not match the counter BOS/UTF-8/SEP codec")
        bytes(prefix[1:-1]).decode("utf-8")
        if lm.EOS in emitted[:-1]:
            raise ValueError("Completion continues after EOS")
        # The final emitted token is a prediction target, never part of its own prefix.
        inputs = prefix + emitted[:-1]
        if len(inputs) > self._model.config.n_positions:
            raise ValueError("Scored completion exceeds the teacher context")
        with torch.inference_mode():
            ids = torch.tensor([inputs], dtype=torch.long, device="cpu")
            output = self._model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            logits = output.logits[0, len(prefix) - 1:].tolist()

        observations = []
        for pos, (token, prefix_hash, row) in enumerate(
            zip(emitted, token_prefix_hashes(prefix, emitted), logits, strict=True)
        ):
            prediction = Prediction(episode_id, pos, token, lm.VOCAB_SIZE, self.tokenizer_sha256, prefix_hash)
            observations.append(Observation(prediction, "local", self.model_version, "full_logits", logits=tuple(row)))
        return ScoredCompletion(tuple(observations))
