"""Compact, lossless BM25 posting storage and scoring."""

import math
import re
import zlib

import numpy as np


POSTING_DTYPE = np.dtype([
    ("delta", "<u4"),
    ("freq", "<u2"),
])


def tokenize(text: str) -> list[str]:
    """Preserve the existing BM25 tokenizer."""
    return re.findall(r"\w+", text.lower())


def encode_postings(doc_ids, frequencies) -> bytes:
    """Compress sorted document IDs and term frequencies."""
    ids = np.asarray(doc_ids, dtype=np.int64)
    freqs = np.asarray(frequencies, dtype=np.int64)

    if ids.ndim != 1 or ids.shape != freqs.shape:
        raise ValueError("Invalid posting dimensions")

    if np.any(ids < 0) or np.any(ids > 4294967295):
        raise ValueError("Document ID out of range")

    if np.any(np.diff(ids) <= 0):
        raise ValueError("Document IDs must be strictly increasing")

    if np.any(freqs <= 0) or np.any(freqs > 65535):
        raise ValueError("Term frequency out of range")

    data = np.empty(len(ids), dtype=POSTING_DTYPE)
    data["delta"] = np.diff(ids, prepend=0)
    data["freq"] = freqs

    return zlib.compress(data.tobytes())


def decode_postings(blob: bytes):
    """Recover document IDs and frequencies losslessly."""
    data = np.frombuffer(
        zlib.decompress(blob), dtype=POSTING_DTYPE
    )
    ids = np.cumsum(data["delta"], dtype=np.int64)
    return ids, data["freq"]


def calculate_idf(document_frequencies, corpus_size, epsilon=0.25):
    """Preserve rank_bm25.BM25Okapi IDF calculation."""
    idf = {}

    for term, freq in document_frequencies.items():
        if not 1 <= freq <= corpus_size:
            raise ValueError("Invalid document frequency")

        idf[term] = (
            math.log(corpus_size - freq + 0.5)
            - math.log(freq + 0.5)
        )

    if not idf:
        return {}

    average_idf = sum(idf.values()) / len(idf)
    floor = epsilon * average_idf

    return {
        term: floor if value < 0 else value
        for term, value in idf.items()
    }


def accumulate_scores(
    scores,
    blob,
    document_lengths,
    idf,
    avgdl,
    k1=1.5,
    b=0.75,
):
    """Accumulate vectorized BM25 scores for one query term."""
    ids, frequencies = decode_postings(blob)
    frequencies = frequencies.astype(np.float64)

    denominator = frequencies + k1 * (
        1 - b + b * document_lengths[ids] / avgdl
    )

    scores[ids] += idf * (
        frequencies * (k1 + 1) / denominator
    )
