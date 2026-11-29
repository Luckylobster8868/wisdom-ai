"""Regression tests for episodic-memory persistence and fallback behavior."""

import unittest
from unittest.mock import Mock

from memory.hipporag import HippoRAG, KnowledgeGraph


class HippoRAGRegressionTests(unittest.TestCase):
    def make_dict_memory(self):
        memory = HippoRAG.__new__(HippoRAG)
        memory.graph = KnowledgeGraph()
        memory._backend = "dict"
        memory._store = {}
        return memory

    def test_store_does_not_mutate_callers_metadata(self):
        memory = self.make_dict_memory()
        metadata = {"session_id": "session-1"}

        memory.store("question about Python", "Python is a language", metadata)

        self.assertEqual(metadata, {"session_id": "session-1"})
        self.assertEqual(memory.count(), 1)

    def test_dict_fallback_ingests_documents_and_retrieves_relevant_text(self):
        memory = self.make_dict_memory()
        text = " ".join(["Python"] * 25 + ["supports"] * 5 + ["programming"] * 5)

        memory.ingest_document(text, source="test", title="Python")

        self.assertEqual(memory.count(), 1)
        results = memory.retrieve("Python programming")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "dict")
        self.assertGreater(results[0]["score"], 0)

    def test_graph_is_rebuilt_from_persisted_chroma_records(self):
        memory = HippoRAG.__new__(HippoRAG)
        memory.graph = KnowledgeGraph()
        memory.collection = Mock()
        memory.collection.get.side_effect = [
            {
                "ids": ["doc-1"],
                "documents": ["Python is used for data science"],
                "metadatas": [{"type": "document"}],
            },
            {"ids": [], "documents": [], "metadatas": []},
        ]

        memory._rebuild_graph(batch_size=1000)

        self.assertEqual(memory.graph.entity_to_docs["python"], {"doc-1"})
        self.assertEqual(memory.graph.entity_to_docs["science"], {"doc-1"})


if __name__ == "__main__":
    unittest.main()
