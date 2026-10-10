import torch
from fakes import EOS, tiny_artifact, tiny_bundle

from lotr.generation import (
    Generation,
    Generator,
    RoutingSchedule,
    sample_next_token,
    sample_seed,
    sampling_logprob,
    seed_everything,
)
from lotr.model import ModelBundle


def test_sample_seed_matches_evaluation_records():
    # Seed stored with an archived evaluation record of the paper's runs.
    assert sample_seed("qasc:validation:3SB5N7Y3O33B3EHFY8SYFXPD6DPG06") == 1040753247


def test_greedy_and_tempered_logprobs():
    logits = torch.tensor([0.0, 2.0, 1.0])
    assert sample_next_token(logits, 0.0) == 1
    assert sampling_logprob(logits, 1, 0.0) == float(torch.log_softmax(logits, -1)[1])
    tempered = torch.log_softmax(logits / 0.5, -1)[2]
    assert abs(sampling_logprob(logits, 2, 0.5) - float(tempered)) < 1e-6


def test_sampling_is_reproducible_under_seed():
    logits = torch.zeros(50)
    seed_everything(3)
    first = [sample_next_token(logits, 0.7) for _ in range(10)]
    seed_everything(3)
    assert first == [sample_next_token(logits, 0.7) for _ in range(10)]


def test_identity_templates_reproduce_identity_tokens():
    bundle = tiny_bundle()
    prompt = bundle.tokenizer.encode("Q: think. A:")
    identity = Generator(bundle).generate(prompt, max_new_tokens=40, temperature=0.0)
    ones = tiny_artifact(bundle, templates=torch.ones(3, 4, 2))
    routed = Generator(
        bundle,
        ones,
        schedule=RoutingSchedule(minimum_sentence_tokens=2, boundary_cooldown_tokens=0),
    ).generate(prompt, max_new_tokens=40, temperature=0.0)
    assert identity.completion_ids == routed.completion_ids
    assert identity.token_logprobs == routed.token_logprobs
    assert identity.routing_updates == 0


class RecordingBundle:
    """Wraps a bundle, scripting the sampled tokens and recording position gates."""

    def __init__(self, bundle, script):
        self.inner, self.script, self.gates = bundle, list(script), []
        self.tokenizer, self.hooks = bundle.tokenizer, bundle.hooks
        self.model = self

    config = property(lambda self: self.inner.model.config)
    forward = ModelBundle.forward

    @property
    def device(self):
        return self.inner.device

    def __call__(self, input_ids, **kwargs):
        gates = self.hooks.gates
        self.gates.append(None if gates is None else gates.clone())
        output = self.inner.model(input_ids=input_ids, **kwargs)
        logits = torch.full_like(output.logits, -1e4)
        logits[0, -1, self.script[len(self.gates) - 1]] = 0.0
        output.logits = logits
        return output


def test_route_applies_from_delimiter_onward_and_respects_schedule():
    bundle = tiny_bundle()
    tokenizer = bundle.tokenizer
    text = "abcdef.gh.ijklmnop.qrstuvw.xyzabcd."
    script = tokenizer.encode(text) + [EOS]
    recording = RecordingBundle(bundle, script)
    schedule = RoutingSchedule(
        minimum_sentence_tokens=6, boundary_cooldown_tokens=2, max_routing_updates=2
    )
    generator = Generator(
        recording, tiny_artifact(bundle), probe_scale=0.5, schedule=schedule
    )
    prompt = tokenizer.encode("P:")
    result = generator.generate(prompt, max_new_tokens=60, temperature=0.0)

    assert result.completion_ids == script and result.stopped_by_eos
    # "abcdef." (7 tokens) routes; "gh." is too short; "ijklmnop." routes; budget exhausted.
    assert result.routing_updates == 2
    final_gates = recording.gates[-1]
    first_delimiter = len(prompt) + text.index(".")
    second_route = len(prompt) + text.index(".", text.index("gh.") + 3)
    assert torch.all(final_gates[:, :first_delimiter] == 1.0)
    first_route = final_gates[:, first_delimiter]
    assert not torch.all(first_route[3:] == 1.0)
    assert torch.all(first_route[:3] == 1.0)  # foundation layers stay at identity
    assert torch.equal(final_gates[:, second_route - 1], first_route)
    assert torch.equal(final_gates[:, -1], final_gates[:, second_route])
    # Earlier forwards saw the same gates at the positions they shared.
    for earlier in recording.gates[1:]:
        width = earlier.shape[1]
        assert torch.equal(earlier, final_gates[:, :width])


def test_generation_mean_logprob():
    generation = Generation([1], [2, 3], [-1.0, -3.0], False)
    assert generation.mean_logprob == -2.0 and generation.total_tokens == 3
    assert Generation([1], [], [], False).mean_logprob == float("-inf")
