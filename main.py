"""
RAG System v4.0 — with LM Studio (Qwen3) support
Hybrid retrieval: ChromaDB (semantic) + BM25 (keyword) + CrossEncoder reranker
Full LLM generation via LM Studio OpenAI-compatible API
"""

import os
import json
import time
import hashlib
import logging
from pathlib import Path
from typing import Optional
import io

import chromadb
import httpx
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

# ─────────────────────────────────────────────
# Logging (определяем ДО использования)
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag")

# ─────────────────────────────────────────────
# PDF support - проверяем после определения logger
# ─────────────────────────────────────────────
PDF_SUPPORT = False
try:
    import PyPDF2
    PDF_SUPPORT = True
    logger.info("PyPDF2 loaded successfully")
except ImportError:
    try:
        from pypdf import PdfReader
        PDF_SUPPORT = True
        logger.info("pypdf loaded successfully")
    except ImportError:
        logger.warning("No PDF library found. Install: pip install PyPDF2")

# ─────────────────────────────────────────────
# Config (можно переопределить через env)
# ─────────────────────────────────────────────
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
LMSTUDIO_MODEL = os.getenv("LMSTUDIO_MODEL", "local-model")

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", "5"))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "2"))
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
DOCS_META = os.getenv("DOCS_META", "./docs_meta.json")

# ─────────────────────────────────────────────
# Models (загружаются один раз при старте)
# ─────────────────────────────────────────────
logger.info("Loading embedding model…")
embedder = SentenceTransformer(EMBED_MODEL)

logger.info("Loading reranker model…")
reranker = CrossEncoder(RERANK_MODEL)

# ─────────────────────────────────────────────
# ChromaDB
# ─────────────────────────────────────────────
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"},
)

# ─────────────────────────────────────────────
# BM25 — персистентное хранение через JSON
# ─────────────────────────────────────────────
class BM25Store:
    """Хранит корпус для BM25 и пересоздаёт индекс при изменениях."""

    def __init__(self, meta_path: str):
        self.meta_path = Path(meta_path)
        self._corpus: list[str] = []
        self._ids: list[str] = []
        self._bm25: Optional[BM25Okapi] = None
        self._load()

    def _load(self):
        if self.meta_path.exists():
            data = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self._corpus = data.get("corpus", [])
            self._ids = data.get("ids", [])
            self._rebuild()
            logger.info(f"BM25 store loaded: {len(self._corpus)} chunks")

    def _save(self):
        self.meta_path.write_text(
            json.dumps({"corpus": self._corpus, "ids": self._ids}, ensure_ascii=False),
            encoding="utf-8",
        )

    def _rebuild(self):
        if self._corpus:
            tokenized = [t.lower().split() for t in self._corpus]
            self._bm25 = BM25Okapi(tokenized)

    def add(self, texts: list[str], ids: list[str]):
        self._corpus.extend(texts)
        self._ids.extend(ids)
        self._rebuild()
        self._save()

    def remove_by_doc(self, doc_id: str):
        before = len(self._corpus)
        pairs = [(t, i) for t, i in zip(self._corpus, self._ids)
                 if not i.startswith(f"{doc_id}__")]
        if pairs:
            self._corpus, self._ids = zip(*pairs)
            self._corpus, self._ids = list(self._corpus), list(self._ids)
        else:
            self._corpus, self._ids = [], []
        self._rebuild()
        self._save()
        logger.info(f"BM25: removed {before - len(self._corpus)} chunks for doc '{doc_id}'")

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if not self._bm25 or not self._corpus:
            return []
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(
            zip(self._ids, scores), key=lambda x: x[1], reverse=True
        )[:top_k]
        return [(cid, score) for cid, score in ranked if score > 0]


bm25_store = BM25Store(DOCS_META)

# ─────────────────────────────────────────────
# Chunker
# ─────────────────────────────────────────────
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks

# ─────────────────────────────────────────────
# PDF processing
# ─────────────────────────────────────────────
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Извлекает текст из PDF файла с поддержкой разных библиотек."""
    if not PDF_SUPPORT:
        raise Exception("PDF support not installed. Run: pip install PyPDF2")
    
    try:
        # Пробуем PyPDF2
        try:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        except (NameError, AttributeError):
            # Пробуем pypdf
            from pypdf import PdfReader
            pdf_reader = PdfReader(io.BytesIO(file_bytes))
        
        text = ""
        total_pages = len(pdf_reader.pages)
        
        if total_pages == 0:
            raise Exception("PDF has no pages")
        
        for page_num, page in enumerate(pdf_reader.pages, 1):
            try:
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    text += page_text + "\n"
                    logger.debug(f"Extracted {len(page_text)} chars from page {page_num}/{total_pages}")
            except Exception as e:
                logger.warning(f"Failed to extract text from page {page_num}: {e}")
                continue
        
        if not text.strip():
            raise Exception("No text could be extracted from PDF - it might be scanned or empty")
        
        logger.info(f"Extracted {len(text)} characters from {total_pages} pages")
        return text.strip()
        
    except Exception as e:
        logger.error(f"PDF extraction error: {e}")
        raise HTTPException(400, f"Failed to parse PDF: {str(e)}")

# ─────────────────────────────────────────────
# Document ingestion
# ─────────────────────────────────────────────
def ingest_document(doc_id: str, text: str, metadata: dict | None = None) -> int:
    metadata = metadata or {}
    chunks = chunk_text(text)
    if not chunks:
        return 0

    ids = [f"{doc_id}__{i}" for i in range(len(chunks))]
    embeddings = embedder.encode(chunks, show_progress_bar=False).tolist()
    metas = [{**metadata, "doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))]

    collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metas)

    bm25_store.remove_by_doc(doc_id)
    bm25_store.add(chunks, ids)

    logger.info(f"Ingested doc '{doc_id}': {len(chunks)} chunks")
    return len(chunks)

def delete_document(doc_id: str):
    results = collection.get(where={"doc_id": doc_id})
    if results["ids"]:
        collection.delete(ids=results["ids"])
    bm25_store.remove_by_doc(doc_id)
    logger.info(f"Deleted doc '{doc_id}'")

# ─────────────────────────────────────────────
# Hybrid retrieval + reranking
# ─────────────────────────────────────────────
def retrieve(query: str, top_k_retrieve: int = TOP_K_RETRIEVE, top_k_final: int = TOP_K_RERANK) -> list[dict]:
    # Semantic
    query_emb = embedder.encode([query]).tolist()
    sem_results = collection.query(
        query_embeddings=query_emb,
        n_results=min(top_k_retrieve, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )
    sem_ids = sem_results["ids"][0]
    sem_docs = sem_results["documents"][0]

    # BM25
    bm25_hits = bm25_store.search(query, top_k_retrieve)
    bm25_map = {cid: score for cid, score in bm25_hits}

    # RRF fusion
    rrf_k = 60
    sem_rank = {cid: rank for rank, cid in enumerate(sem_ids, 1)}
    bm25_rank = {cid: rank for rank, (cid, _) in enumerate(bm25_hits, 1)}

    all_ids = set(sem_ids) | set(bm25_map.keys())
    rrf_scores = {}
    for cid in all_ids:
        s = 0.0
        if cid in sem_rank:
            s += 1.0 / (rrf_k + sem_rank[cid])
        if cid in bm25_rank:
            s += 1.0 / (rrf_k + bm25_rank[cid])
        rrf_scores[cid] = s

    candidates = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k_retrieve]

    id_to_doc = {cid: doc for cid, doc in zip(sem_ids, sem_docs)}
    bm25_only_ids = [cid for cid, _ in candidates if cid not in id_to_doc]
    if bm25_only_ids:
        extra = collection.get(ids=bm25_only_ids, include=["documents", "metadatas"])
        for cid, doc in zip(extra["ids"], extra["documents"]):
            id_to_doc[cid] = doc

    candidate_docs = [(cid, id_to_doc.get(cid, "")) for cid, _ in candidates if id_to_doc.get(cid)]

    if not candidate_docs:
        return []

    # CrossEncoder reranking
    pairs = [[query, doc] for _, doc in candidate_docs]
    rerank_scores = reranker.predict(pairs)

    ranked = sorted(
        zip([cid for cid, _ in candidate_docs],
            [doc for _, doc in candidate_docs],
            rerank_scores),
        key=lambda x: x[2], reverse=True,
    )[:top_k_final]

    final_ids = [cid for cid, _, _ in ranked]
    meta_res = collection.get(ids=final_ids, include=["metadatas"])
    id_to_meta = {cid: m for cid, m in zip(meta_res["ids"], meta_res["metadatas"])}

    return [
        {
            "id": cid,
            "text": doc,
            "score": float(score),
            "metadata": id_to_meta.get(cid, {}),
        }
        for cid, doc, score in ranked
    ]

# ─────────────────────────────────────────────
# LM Studio client
# ─────────────────────────────────────────────
def build_prompt(query: str, context_chunks: list[dict]) -> list[dict]:
    context = "\n\n".join(
        f"[Источник {i+1}] {c['text']}" for i, c in enumerate(context_chunks)
    )
    system = (
        "Ты — точный ассистент. Отвечай строго на основе предоставленного контекста. "
        "Если ответа в контексте нет — так и скажи. "
        "Не придумывай факты. Отвечай на том же языке, на котором задан вопрос."
    )
    user = f"Контекст:\n{context}\n\n---\nВопрос: {query}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

async def ask_lmstudio(messages: list[dict], stream: bool = False):
    payload = {
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 1024,
        "stream": stream,
    }
    
    # Добавляем model если она указана
    if LMSTUDIO_MODEL and LMSTUDIO_MODEL != "local-model":
        payload["model"] = LMSTUDIO_MODEL
    
    url = f"{LMSTUDIO_BASE_URL}/chat/completions"
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        if stream:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code != 200:
                    error_text = await resp.aread()
                    logger.error(f"LM Studio error: {resp.status_code} - {error_text.decode()}")
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0]["delta"].get("content", "")
                            if delta:
                                yield delta
                        except json.JSONDecodeError:
                            pass
        else:
            resp = await client.post(url, json=payload)
            
            if resp.status_code == 400:
                logger.warning("Retrying without 'model' parameter")
                if "model" in payload:
                    del payload["model"]
                resp = await client.post(url, json=payload)
            
            if resp.status_code != 200:
                logger.error(f"LM Studio error: {resp.status_code} - {resp.text}")
            resp.raise_for_status()
            data = resp.json()
            yield data["choices"][0]["message"]["content"]

# ─────────────────────────────────────────────
# FastAPI
# ─────────────────────────────────────────────
app = FastAPI(
    title="RAG System v4.0",
    description="Hybrid RAG with LM Studio (Qwen3) — ChromaDB + BM25 + CrossEncoder",
    version="4.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Схемы ─────────────────────────────────────
class IngestTextRequest(BaseModel):
    doc_id: str
    text: str
    metadata: dict = {}

class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K_RERANK
    stream: bool = False

class DeleteRequest(BaseModel):
    doc_id: str

# ── Endpoints ─────────────────────────────────
@app.get("/health")
async def health():
    lm_ok = False
    try:
        async with httpx.AsyncClient(timeout=5) as c:
            r = await c.get(f"{LMSTUDIO_BASE_URL}/models")
            lm_ok = r.status_code == 200
    except Exception:
        pass
    return {
        "status": "ok",
        "chroma_docs": collection.count(),
        "bm25_chunks": len(bm25_store._corpus),
        "lmstudio": "connected" if lm_ok else "unavailable",
        "lmstudio_url": LMSTUDIO_BASE_URL,
        "lmstudio_model": LMSTUDIO_MODEL,
        "pdf_support": PDF_SUPPORT,
    }

@app.post("/ingest/text")
async def ingest_text(req: IngestTextRequest):
    n = ingest_document(req.doc_id, req.text, req.metadata)
    return {"doc_id": req.doc_id, "chunks_added": n}

@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    content = await file.read()
    file_ext = Path(file.filename).suffix.lower()
    
    logger.info(f"Processing file: {file.filename} ({file_ext})")
    
    # Извлекаем текст в зависимости от типа файла
    if file_ext == ".pdf":
        if not PDF_SUPPORT:
            raise HTTPException(400, "PDF support not installed. Run: pip install PyPDF2")
        try:
            text = extract_text_from_pdf(content)
        except Exception as e:
            raise HTTPException(400, f"PDF processing error: {str(e)}")
    elif file_ext in [".txt", ".md"]:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
    else:
        raise HTTPException(400, f"Unsupported file type: {file_ext}. Use .pdf, .txt, .md")
    
    if not text or len(text.strip()) < 10:
        raise HTTPException(400, "File contains no extractable text or is too short")
    
    doc_id = f"{Path(file.filename).stem}_{hashlib.md5(content).hexdigest()[:8]}"
    n = ingest_document(doc_id, text, {"filename": file.filename, "file_type": file_ext})
    
    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks_added": n,
        "file_type": file_ext,
        "text_length": len(text)
    }

@app.delete("/documents")
async def delete_doc(req: DeleteRequest):
    delete_document(req.doc_id)
    return {"deleted": req.doc_id}

@app.get("/documents")
async def list_documents():
    all_meta = collection.get(include=["metadatas"])["metadatas"]
    doc_ids = sorted({m.get("doc_id", "unknown") for m in all_meta})
    return {"documents": doc_ids, "total": len(doc_ids)}

@app.post("/query")
async def query(req: QueryRequest):
    if req.stream:
        raise HTTPException(400, "Для стриминга используй /query/stream")

    chunks = retrieve(req.question, top_k_final=req.top_k)
    if not chunks:
        return {
            "answer": "В базе знаний нет релевантных документов.",
            "sources": [],
        }

    messages = build_prompt(req.question, chunks)

    answer = ""
    async for token in ask_lmstudio(messages, stream=False):
        answer += token

    return {
        "answer": answer,
        "sources": [
            {
                "id": c["id"],
                "score": round(c["score"], 4),
                "metadata": c["metadata"],
                "excerpt": c["text"][:300] + ("…" if len(c["text"]) > 300 else ""),
            }
            for c in chunks
        ],
    }

@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    chunks = retrieve(req.question, top_k_final=req.top_k)

    sources_json = json.dumps(
        [
            {
                "id": c["id"],
                "score": round(c["score"], 4),
                "metadata": c["metadata"],
                "excerpt": c["text"][:300],
            }
            for c in chunks
        ],
        ensure_ascii=False,
    )

    async def event_stream():
        yield f"data: {json.dumps({'type': 'sources', 'data': json.loads(sources_json)})}\n\n"

        if not chunks:
            yield f"data: {json.dumps({'type': 'token', 'data': 'Нет релевантных документов.'})}\n\n"
            yield "data: [DONE]\n\n"
            return

        messages = build_prompt(req.question, chunks)
        async for token in ask_lmstudio(messages, stream=True):
            yield f"data: {json.dumps({'type': 'token', 'data': token})}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.post("/retrieve")
async def retrieve_only(req: QueryRequest):
    chunks = retrieve(req.question, top_k_final=req.top_k)
    return {
        "results": [
            {
                "id": c["id"],
                "score": round(c["score"], 4),
                "metadata": c["metadata"],
                "text": c["text"],
            }
            for c in chunks
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)