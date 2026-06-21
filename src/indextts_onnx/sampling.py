"""Top-p / top-k sampling in pure numpy."""

import numpy as np


def top_k_top_p_sample(
    logits: np.ndarray,
    top_k: int = 30,
    top_p: float = 0.8,
    temperature: float = 0.8,
    repetition_penalty: float = 10.0,
    generated_tokens: np.ndarray | None = None,
) -> int:
    logits = logits.astype(np.float64).copy()

    if repetition_penalty != 1.0 and generated_tokens is not None and len(generated_tokens) > 0:
        for token_id in set(generated_tokens.tolist()):
            if logits[token_id] > 0:
                logits[token_id] /= repetition_penalty
            else:
                logits[token_id] *= repetition_penalty

    if temperature > 0:
        logits = logits / temperature

    if top_k > 0:
        top_k = min(top_k, len(logits))
        indices_to_remove = np.argsort(logits)[:-top_k]
        logits[indices_to_remove] = -np.inf

    if top_p < 1.0:
        sorted_indices = np.argsort(logits)[::-1]
        sorted_logits = logits[sorted_indices]
        probs = _softmax(sorted_logits)
        cumulative_probs = np.cumsum(probs)
        cutoff = np.searchsorted(cumulative_probs, top_p) + 1
        indices_to_remove = sorted_indices[cutoff:]
        logits[indices_to_remove] = -np.inf

    probs = _softmax(logits)
    token = np.random.choice(len(probs), p=probs)
    return int(token)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()
