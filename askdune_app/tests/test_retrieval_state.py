"""Unit tests for lightweight retrieval state caching."""

import unittest
from unittest.mock import Mock, patch

from src.retrieval.retrieval_state import RetrievalState


class TestRetrievalState(unittest.TestCase):

    def setUp(self):
        self.docdb = Mock()
        self.indico = Mock()
        self.manifest = Mock()

        self.docdb.count.return_value = 8346255
        self.indico.count.return_value = 183316

    @patch(
        "src.retrieval.retrieval_state.get_all_active_versions"
    )
    def test_cached_counts_and_versions(self, mock_versions):
        mock_versions.return_value = {"10": 1, "20": 3}

        state = RetrievalState.load(
            self.docdb, self.manifest, self.indico
        )

        for _ in range(100):
            self.assertEqual(
                state.docdb_child_count, 8346255
            )
            self.assertEqual(
                state.indico_child_count, 183316
            )
            self.assertEqual(state.active_versions["20"], 3)

        self.docdb.count.assert_called_once()
        self.indico.count.assert_called_once()
        mock_versions.assert_called_once_with(self.manifest)

    @patch(
        "src.retrieval.retrieval_state.get_all_active_versions"
    )
    def test_immutable_versions(self, mock_versions):
        mock_versions.return_value = {"10": 1}

        state = RetrievalState.load(
            self.docdb, self.manifest, self.indico
        )

        with self.assertRaises(TypeError):
            state.active_versions["10"] = 2

    @patch(
        "src.retrieval.retrieval_state.get_all_active_versions"
    )
    def test_independent_snapshots(self, mock_versions):
        mock_versions.return_value = {"10": 1}

        first = RetrievalState.load(
            self.docdb, self.manifest, self.indico
        )

        self.docdb.count.return_value = 8346256
        mock_versions.return_value = {"10": 2}

        second = RetrievalState.load(
            self.docdb, self.manifest, self.indico
        )

        self.assertEqual(first.docdb_child_count, 8346255)
        self.assertEqual(second.docdb_child_count, 8346256)
        self.assertEqual(first.active_versions["10"], 1)
        self.assertEqual(second.active_versions["10"], 2)



class TestFullScaleRetrievalState(unittest.TestCase):

    def test_full_scale_metadata_snapshot(self):

        metadata = Mock()
        versions = {"10": 1, "20": 3}

        metadata.get_active_versions.return_value = versions

        state = RetrievalState.from_metadata(
            metadata,
            docdb_active_child_count=6014124,
            indico_eligible_child_count=176571,
        )

        self.assertIsNone(state.docdb_child_count)
        self.assertIsNone(state.indico_child_count)

        self.assertEqual(
            state.docdb_active_child_count, 6014124
        )

        self.assertEqual(
            state.indico_eligible_child_count, 176571
        )

        self.assertEqual(state.active_versions["20"], 3)

        metadata.get_active_versions.assert_called_once_with()

        versions["20"] = 99

        self.assertEqual(state.active_versions["20"], 3)

        with self.assertRaises(TypeError):
            state.active_versions["20"] = 4

    def test_empty_active_versions_rejected(self):

        metadata = Mock()
        metadata.get_active_versions.return_value = {}

        with self.assertRaisesRegex(
            RuntimeError, "No active DocDB versions found"
        ):
            RetrievalState.from_metadata(
                metadata,
                docdb_active_child_count=0,
                indico_eligible_child_count=0,
            )


if __name__ == "__main__":
    unittest.main()
