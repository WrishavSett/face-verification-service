"""Similarity scoring and the threshold decision for verification."""

import numpy as np

from app.core.config import settings


def compute_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    """Compute the cosine similarity of two L2-normalised embeddings.

    Args:
        embedding_a: First L2-normalised embedding.
        embedding_b: Second L2-normalised embedding.

    Returns:
        Similarity score clipped to the range 0.0 to 1.0.
    """
    score = float(np.dot(embedding_a, embedding_b))
    return float(np.clip(score, 0.0, 1.0))


def is_verified(score: float) -> bool:
    """Check a similarity score against the configured threshold.

    Args:
        score: Cosine similarity score.

    Returns:
        True if the score is at or above the threshold.
    """
    return score >= settings.SIMILARITY_THRESHOLD


def evaluate(embedding_a: np.ndarray, embedding_b: np.ndarray) -> tuple[bool, float]:
    """Score two embeddings and decide whether they match.

    Args:
        embedding_a: First L2-normalised embedding.
        embedding_b: Second L2-normalised embedding.

    Returns:
        A (verified, score) tuple.
    """
    score = compute_similarity(embedding_a, embedding_b)
    verified = is_verified(score)
    return verified, score