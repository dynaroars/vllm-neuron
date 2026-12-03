"""Which requests the on-device sampler cannot sample exactly.

The on-device sampler (``vllm_neuron.functional.sampling.sample``) receives
three numbers per request: temperature, top-k and top-p. It draws from at most
``max_top_k`` candidates. Everything else vLLM's sampler does has no on-device
counterpart:

* repetition, presence and frequency penalties;
* min-p, logit bias, allowed tokens, bad words and min-tokens (vLLM applies
  these as logits processors or masks before sampling);
* per-request seeds (vLLM's generators are host objects);
* logprobs of the sampled token (they must describe the token that was
  actually emitted);
* sampling from more than ``max_top_k`` candidates (top-k disabled, or larger
  than the compiled cap) at a non-zero temperature.

Without a fallback these were silently ignored. The runner samples such
requests with vLLM's own host sampler instead, from the full-vocabulary logits
the decode graph already returns (see ``NeuronModelRunner._sample``), and the
decode lookahead does not run ahead of them.
"""

from __future__ import annotations

from typing import Any

# vLLM's sampling epsilon (vllm.sampling_params._SAMPLING_EPS): temperatures
# below it are greedy, penalties within it of neutral are off.
_SAMPLING_EPS = 1e-5


def host_sampling_reasons(
    params: Any,
    max_top_k: int,
    custom_logits_processors: bool = False,
    device_greedy_only: bool = False,
) -> tuple[str, ...]:
    """Names of the sampling features in ``params`` that on-device sampling ignores.

    Empty when the on-device sampler reproduces vLLM's sampler for this
    request: temperature, top-k up to ``max_top_k`` and top-p only.
    ``custom_logits_processors`` is true when the server loaded logits
    processors (``--logits-processors``): they can act on any request, so
    every request goes to the host. ``device_greedy_only`` is the on-device
    sampler's ``all_greedy`` option, which takes the argmax whatever the
    request's temperature.
    """
    if params is None:
        return ()
    reasons = []
    if custom_logits_processors:
        reasons.append("custom logits processors")
    if abs(getattr(params, "repetition_penalty", 1.0) - 1.0) > _SAMPLING_EPS:
        reasons.append("repetition_penalty")
    if abs(getattr(params, "presence_penalty", 0.0)) > _SAMPLING_EPS:
        reasons.append("presence_penalty")
    if abs(getattr(params, "frequency_penalty", 0.0)) > _SAMPLING_EPS:
        reasons.append("frequency_penalty")
    if getattr(params, "min_p", 0.0) > _SAMPLING_EPS:
        reasons.append("min_p")
    if getattr(params, "logit_bias", None):
        reasons.append("logit_bias")
    if getattr(params, "allowed_token_ids", None):
        reasons.append("allowed_token_ids")
    if getattr(params, "bad_words_token_ids", None) or getattr(params, "bad_words", None):
        reasons.append("bad_words")
    if getattr(params, "min_tokens", 0) > 0:
        reasons.append("min_tokens")
    if getattr(params, "seed", None) is not None:
        reasons.append("seed")
    if getattr(params, "logprobs", None) is not None:
        reasons.append("logprobs")
    if getattr(params, "logprob_token_ids", None):
        reasons.append("logprob_token_ids")
    temperature = getattr(params, "temperature", 1.0)
    top_k = getattr(params, "top_k", 0) or 0
    if temperature >= _SAMPLING_EPS:
        if device_greedy_only:
            reasons.append("temperature (the on-device sampler is greedy-only)")
        elif top_k <= 0 or top_k > max_top_k:
            reasons.append(f"top_k beyond the on-device candidate cap ({max_top_k})")
    return tuple(reasons)
