"""Correctness tests against the validated BM25 implementation."""

import unittest
from collections import Counter, defaultdict

import numpy as np
from rank_bm25 import BM25Okapi

from src.retrieval.compact_bm25 import (
    tokenize,
    encode_postings,
    decode_postings,
    calculate_idf,
    accumulate_scores,
)


class TestCompactBM25(unittest.TestCase):

    def setUp(self):
        texts = [
            "DUNE cathode plane assembly production",
            "DUNE neutrino oscillation analysis",
            "Cathode production and cathode assembly testing",
            "Detector calibration and electron lifetime",
            "DUNE detector systematic uncertainties",
        ]

        self.corpus = [tokenize(t) for t in texts]
        self.reference = BM25Okapi(self.corpus)
        self.lengths = np.array([len(t) for t in self.corpus])
        self.postings = defaultdict(list)

        for i, tokens in enumerate(self.corpus):
            for term, freq in Counter(tokens).items():
                self.postings[term].append((i, freq))

        self.idf = calculate_idf(
            {t: len(p) for t, p in self.postings.items()},
            len(self.corpus),
        )

    def test_idf_equivalence(self):
        for term in self.reference.idf:
            np.testing.assert_allclose(
                self.idf[term],
                self.reference.idf[term],
                rtol=1e-12,
            )

    def test_lossless_compression(self):
        for entries in self.postings.values():
            ids, freqs = zip(*entries)
            blob = encode_postings(ids, freqs)
            decoded_ids, decoded_freqs = decode_postings(blob)
            np.testing.assert_array_equal(decoded_ids, ids)
            np.testing.assert_array_equal(decoded_freqs, freqs)

    def test_score_equivalence(self):
        queries = [
            "cathode production",
            "DUNE detector",
            "neutrino oscillation",
            "cathode cathode assembly",
            "unknownword",
        ]

        for query in queries:
            with self.subTest(query=query):
                tokens = tokenize(query)
                expected = self.reference.get_scores(tokens)
                actual = np.zeros(len(self.corpus))

                for term in tokens:
                    if term in self.postings:
                        ids, freqs = zip(*self.postings[term])
                        accumulate_scores(
                            actual,
                            encode_postings(ids, freqs),
                            self.lengths,
                            self.idf[term],
                            self.lengths.mean(),
                        )

                np.testing.assert_allclose(
                    actual, expected, rtol=1e-12
                )


if __name__ == "__main__":
    unittest.main()
