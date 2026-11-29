"""SENTIENT AI v2 — HippoRAG Episodic Memory"""
import os, hashlib, logging
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict
from backend.config import cfg
from monitoring.logger import get_logger, metrics

logger = get_logger("sentient.memory")

# Quantum re-ranking — lazy import so memory works even without qiskit
_quantum = None
def _get_quantum():
    global _quantum
    if _quantum is None:
        try:
            from backend.cognition.quantum_optimizer import QuantumOptimizer
            _quantum = QuantumOptimizer()
        except Exception:
            pass
    return _quantum

class KnowledgeGraph:
    def __init__(self):
        self.entity_to_docs: dict[str, set] = defaultdict(set)
        self.entity_edges:   dict[str, set] = defaultdict(set)

    def add_document(self, doc_id: str, text: str, metadata: dict = None):
        entities = self._extract(text)
        for e in entities: self.entity_to_docs[e].add(doc_id)
        for i, e1 in enumerate(entities):
            for e2 in entities[i+1:]:
                self.entity_edges[e1].add(e2)
                self.entity_edges[e2].add(e1)

    def get_related_docs(self, query: str, hops: int = 1) -> set:
        qe      = self._extract(query)
        related = set()
        visited = set()
        for e in qe:
            related.update(self.entity_to_docs.get(e, set()))
            frontier = {e}
            for _ in range(hops):
                nf = set()
                for fe in frontier:
                    if fe not in visited:
                        visited.add(fe)
                        neighbors = self.entity_edges.get(fe, set())
                        nf.update(neighbors)
                        for n in neighbors: related.update(self.entity_to_docs.get(n, set()))
                frontier = nf
        return related

    def _extract(self, text: str) -> list:
        import re
        words = text.split()
        ents  = []
        for w in words:
            c = re.sub(r'[^a-zA-Z0-9]', '', w)
            if c and len(c) > 3 and (c[0].isupper() or len(c) > 6):
                ents.append(c.lower())
        return list(set(ents))[:20]

class HippoRAG:
    def __init__(self):
        self.graph    = KnowledgeGraph()
        self._backend = "chromadb"
        self._init()
        logger.info("HippoRAG ready", extra={"backend": self._backend})

    def _init(self):
        # Supabase is not a working storage backend in this class yet:
        # store()/retrieve() have no Supabase implementation. Selecting it
        # here previously reported success while silently persisting nothing.
        if cfg.memory.use_supabase:
            logger.warning(
                "SUPABASE_URL/KEY are configured, but HippoRAG Supabase "
                "persistence is not implemented; using local ChromaDB instead."
            )

        # ChromaDB backend (local persistent storage)
        try:
            import chromadb
            Path(cfg.memory.chromadb_path).mkdir(parents=True, exist_ok=True)
            self._chroma    = chromadb.PersistentClient(path=cfg.memory.chromadb_path)
            self.collection = self._chroma.get_or_create_collection(
                name=cfg.memory.collection_name, metadata={"hnsw:space": "cosine"})
            self._backend   = "chromadb"
            self._rebuild_graph()
            logger.info("Memory using ChromaDB")
        except Exception as e:
            logger.warning(f"ChromaDB failed, using in-memory dict: {e}")
            self._backend = "dict"
            self._store: dict = {}

    def _rebuild_graph(self, batch_size: int = 1000) -> None:
        """Rebuild the in-memory entity index from durable ChromaDB records."""
        offset = 0
        try:
            while True:
                batch = self.collection.get(
                    limit=batch_size,
                    offset=offset,
                    include=["documents", "metadatas"],
                )
                ids = batch.get("ids", [])
                if not ids:
                    break
                documents = batch.get("documents") or []
                metadatas = batch.get("metadatas") or []
                for index, doc_id in enumerate(ids):
                    if index < len(documents) and documents[index]:
                        metadata = metadatas[index] if index < len(metadatas) else {}
                        self.graph.add_document(doc_id, documents[index], metadata or {})
                offset += len(ids)
                if len(ids) < batch_size:
                    break
            logger.info("Memory graph rebuilt from ChromaDB", extra={"documents": offset})
        except Exception as e:
            # Vector retrieval remains available even if graph reconstruction fails.
            logger.warning(f"Memory graph rebuild failed; vector search remains available: {e}")

    def store(self, query: str, response: str, metadata: dict = None, user_id: str = None) -> str:
        content = f"Q: {query}\nA: {response}"
        doc_id  = hashlib.sha256(((user_id or "shared") + ":" + content).encode()).hexdigest()[:16]
        meta    = dict(metadata or {})
        meta.update({"timestamp": datetime.now(timezone.utc).isoformat(), "query": query[:200], "type": "interaction"})
        if user_id:
            meta["user_id"] = user_id
        try:
            if self._backend == "dict":
                self._store[doc_id] = {"content": content, "meta": meta}
                self.graph.add_document(doc_id, content, meta)
                metrics.increment("memory_stores")
                return doc_id
            if self._backend == "chromadb":
                self.collection.upsert(documents=[content], ids=[doc_id], metadatas=[meta])
            self.graph.add_document(doc_id, content, meta)
            metrics.increment("memory_stores")
        except Exception as e: logger.error(f"Store failed: {e}")
        return doc_id

    def retrieve(self, query: str, top_k: int = None, user_id: str = None) -> list:
        top_k = top_k or cfg.memory.top_k
        where = {"user_id": user_id} if user_id else None
        try:
            if self._backend == "dict":
                query_terms = set(query.lower().split())
                ranked = []
                for value in self._store.values():
                    if user_id and value["meta"].get("user_id") != user_id:
                        continue
                    content = value["content"]
                    terms = set(content.lower().split())
                    overlap = len(query_terms & terms)
                    score = overlap / max(1, len(query_terms))
                    if score > 0:
                        ranked.append({
                            "content": content,
                            "score": round(score, 3),
                            "source": "dict",
                            "meta": value["meta"],
                        })
                ranked.sort(key=lambda item: item["score"], reverse=True)
                metrics.increment("memory_retrievals")
                return ranked[:max(1, top_k)]
            if self._backend == "chromadb":
                count = self.collection.count(where=where) if where else self.collection.count()
                if count == 0: return []
                query_args = {"query_texts": [query], "n_results": min(top_k, count)}
                if where:
                    query_args["where"] = where
                res = self.collection.query(**query_args)
                docs = res.get("documents", [[]])[0]
                dsts = res.get("distances",  [[]])[0]
                mets = res.get("metadatas",  [[]])[0]
                results = []
                seen = set()
                ids  = res.get("ids", [[]])[0]
                for doc, dist, meta, did in zip(docs, dsts, mets, ids):
                    score = 1 - dist
                    if score >= cfg.memory.threshold and did not in seen:
                        seen.add(did); results.append({"content": doc, "score": round(score,3), "source": "vector", "meta": meta})
                # Graph expansion
                graph_ids = self.graph.get_related_docs(query, hops=1)
                if graph_ids:
                    try:
                        graph_args = {"ids": list(graph_ids - seen)}
                        if where:
                            graph_args["where"] = where
                        gd = self.collection.get(**graph_args)
                        for doc, did, meta in zip(gd.get("documents",[]), gd.get("ids",[]), gd.get("metadatas",[])):
                            if did not in seen:
                                seen.add(did); results.append({"content": doc, "score": 0.35, "source": "graph", "meta": meta or {}})
                    except Exception: pass
                results.sort(key=lambda x: x["score"], reverse=True)
                metrics.increment("memory_retrievals")
                # ── Quantum re-ranking: surface the most relevant chunk first
                qopt = _get_quantum()
                if qopt and len(results) > 1:
                    try:
                        results = qopt.rank_memory_chunks(results, query=query)
                    except Exception:
                        pass   # keep classical ordering on any quantum error
                return results[:top_k]
        except Exception as e: logger.error(f"Retrieve failed: {e}")
        return []

    def format_context(self, memories: list) -> str:
        if not memories: return ""
        lines = ["Relevant past knowledge:"]; total = 0
        for i, m in enumerate(memories, 1):
            words = m.get("content","").split()
            if total + len(words) > 400: break
            total += len(words)
            lines.append(f"{i}. (score:{m['score']:.2f}) {' '.join(words[:80])}")
        return "\n\n".join(lines)

    def ingest_document(self, text: str, source: str = "upload", title: str = "Untitled"):
        chunks = self._chunk(text)
        for i, chunk in enumerate(chunks):
            doc_id = hashlib.sha256(f"{source}-{i}-{chunk[:50]}".encode()).hexdigest()[:16]
            meta   = {"source": source, "title": title, "chunk": i, "type": "document",
                      "timestamp": datetime.now(timezone.utc).isoformat()}
            try:
                if self._backend == "chromadb":
                    self.collection.upsert(documents=[chunk], ids=[doc_id], metadatas=[meta])
                elif self._backend == "dict":
                    self._store[doc_id] = {"content": chunk, "meta": meta}
                self.graph.add_document(doc_id, chunk, meta)
            except Exception as e: logger.warning(f"Chunk {i} failed: {e}")
        logger.info(f"Ingested: {title} ({len(chunks)} chunks)")

    def _chunk(self, text: str) -> list:
        words = text.split()
        size = max(20, int(cfg.memory.chunk_size))
        overlap = min(max(0, int(cfg.memory.chunk_overlap)), size - 1)
        chunks = []; i = 0
        while i < len(words):
            chunk = " ".join(words[i:i+size])
            if len(chunk.split()) >= 20: chunks.append(chunk)
            i += size - overlap
        return chunks

    def count(self) -> int:
        try:
            if self._backend == "chromadb":
                return self.collection.count()
            if self._backend == "dict":
                return len(self._store)
        except Exception as e:
            logger.warning(f"Memory count failed: {e}")
        return 0
