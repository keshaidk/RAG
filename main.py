"""
RAG System with FastAPI + ChromaDB + Reranker
Улучшенная версия с более точными ответами
"""

import os
import re
import json
import shutil
import traceback
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
from datetime import datetime

import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from sentence_transformers import SentenceTransformer, CrossEncoder
from pypdf import PdfReader
import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from tqdm import tqdm

# =========================== CONFIGURATION ===========================

@dataclass
class RAGConfig:
    db_path: Path = Path("chroma_db")
    upload_dir: Path = Path("uploads")
    
    # Используем легкую и быструю модель для русского
    embedding_model: str = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'  # 384 dims, 500MB
    reranker_model: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'  # Для переранжирования
    
    chunk_size: int = 150  # Еще меньше для точности
    chunk_overlap: int = 30
    top_k: int = 10  # Больше кандидатов
    rerank_top_k: int = 3  # Сколько оставить после переранжирования
    
    min_answer_length: int = 5
    max_answer_length: int = 250
    bm25_weight: float = 0.2
    semantic_weight: float = 0.8
    similarity_threshold: float = 0.1

config = RAGConfig()
config.upload_dir.mkdir(exist_ok=True)


# =========================== DOCUMENT PROCESSOR ===========================

class DocumentProcessor:
    """Поддержка PDF, TXT, MD, DOCX"""
    
    @staticmethod
    def process_pdf(file_path: Path) -> str:
        try:
            reader = PdfReader(file_path)
            text = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    # Убираем лишние пробелы, сохраняя структуру
                    page_text = re.sub(r'\s+', ' ', page_text)
                    text.append(page_text)
            return '\n'.join(text)
        except Exception as e:
            raise Exception(f"PDF processing error: {e}")
    
    @staticmethod
    def process_txt(file_path: Path) -> str:
        encodings = ['utf-8', 'cp1251', 'windows-1251', 'koi8-r']
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        raise UnicodeDecodeError(f"Could not read {file_path} with any encoding")
    
    @staticmethod
    def process_docx(file_path: Path) -> str:
        try:
            from docx import Document
            doc = Document(file_path)
            return '\n'.join([para.text for para in doc.paragraphs])
        except ImportError:
            raise ImportError("python-docx not installed")
    
    @staticmethod
    def process_file(file_path: Path) -> str:
        suffix = file_path.suffix.lower()
        if suffix == '.pdf':
            return DocumentProcessor.process_pdf(file_path)
        elif suffix in ['.txt', '.md']:
            return DocumentProcessor.process_txt(file_path)
        elif suffix == '.docx':
            return DocumentProcessor.process_docx(file_path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
    
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 150, overlap: int = 30) -> List[str]:
        """Улучшенная нарезка с сохранением смысла"""
        if not text or len(text) < 10:
            return []
        
        # Разбиваем на предложения
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_len = len(sentence)
            
            # Очень длинное предложение - разбиваем по запятым
            if sentence_len > chunk_size:
                parts = re.split(r'(?<=[,;])\s+', sentence)
                for part in parts:
                    part = part.strip()
                    if not part:
                        continue
                    if len(part) > chunk_size:
                        # Если всё ещё длинное - режем по словам
                        words = part.split()
                        for i in range(0, len(words), 10):
                            chunk_part = ' '.join(words[i:i+10])
                            if chunk_part:
                                chunks.append(chunk_part)
                    else:
                        if current_length + len(part) > chunk_size and current_chunk:
                            chunks.append(' '.join(current_chunk))
                            current_chunk = [part]
                            current_length = len(part)
                        else:
                            current_chunk.append(part)
                            current_length += len(part)
                continue
            
            if current_length + sentence_len > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                # Перекрытие - последние 2 предложения или 30 символов
                overlap_text = ' '.join(current_chunk[-2:]) if len(current_chunk) > 1 else current_chunk[-1]
                if len(overlap_text) > 30:
                    overlap_text = overlap_text[-30:]
                current_chunk = [overlap_text] if overlap_text else []
                current_length = len(overlap_text) if overlap_text else 0
            
            current_chunk.append(sentence)
            current_length += sentence_len
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        # Убираем слишком короткие чанки
        chunks = [c for c in chunks if len(c) > 20]
        
        return chunks


# =========================== HYBRID RETRIEVER ===========================

class HybridRetriever:
    """Hybrid search: ChromaDB (semantic) + BM25 (keyword) + Reranker"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        print(f"Loading embedding model: {config.embedding_model}")
        self.model = SentenceTransformer(config.embedding_model)
        
        # Загружаем reranker для точного ранжирования
        print(f"Loading reranker: {config.reranker_model}")
        try:
            self.reranker = CrossEncoder(config.reranker_model)
        except Exception as e:
            print(f"Warning: Could not load reranker: {e}")
            self.reranker = None
        
        test_emb = self.model.encode(["test"])
        self.embedding_dim = len(test_emb[0])
        print(f"Embedding dimension: {self.embedding_dim}")
        
        # Очищаем старую базу при несовпадении размерности
        self._check_and_clean_db()
        
        self.chroma_client = chromadb.PersistentClient(
            path=str(config.db_path),
            settings=Settings(anonymized_telemetry=False)
        )
        
        self.collection = self.chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        self.bm25_corpus = []
        self.bm25_metadata = []
        self.bm25_index = None
    
    def _check_and_clean_db(self):
        """Проверяем и очищаем базу если размерность не совпадает"""
        try:
            client = chromadb.PersistentClient(
                path=str(self.config.db_path),
                settings=Settings(anonymized_telemetry=False)
            )
            
            try:
                collection = client.get_collection("documents")
                if collection.count() > 0:
                    results = collection.get(limit=1)
                    if results and results['embeddings']:
                        existing_dim = len(results['embeddings'][0])
                        if existing_dim != self.embedding_dim:
                            print(f"⚠️ Dimension mismatch: existing={existing_dim}, new={self.embedding_dim}")
                            print("🗑️ Deleting old database...")
                            shutil.rmtree(self.config.db_path, ignore_errors=True)
                            print("✅ Old database deleted")
            except Exception:
                pass
        except Exception as e:
            print(f"Note: {e}")
    
    def add_documents(self, file_name: str, chunks: List[str]):
        if not chunks:
            print(f"Warning: No chunks for {file_name}")
            return
        
        print(f"Generating embeddings for {len(chunks)} chunks...")
        try:
            embeddings = self.model.encode(
                chunks, 
                normalize_embeddings=True,
                show_progress_bar=True
            )
        except Exception as e:
            print(f"Error generating embeddings: {e}")
            raise
        
        ids = [f"{file_name}_{i}" for i in range(len(chunks))]
        metadatas = [{"file": file_name, "chunk_index": i} for i in range(len(chunks))]
        
        try:
            self.collection.add(
                embeddings=embeddings.tolist(),
                documents=chunks,
                metadatas=metadatas,
                ids=ids
            )
        except Exception as e:
            print(f"Error adding to ChromaDB: {e}")
            raise
        
        tokenized_chunks = [self._tokenize(chunk) for chunk in chunks]
        self.bm25_corpus.extend(tokenized_chunks)
        self.bm25_metadata.extend([{"file": file_name, "chunk_index": i, "text": chunk} 
                                   for i, chunk in enumerate(chunks)])
        
        if self.bm25_corpus:
            self.bm25_index = BM25Okapi(self.bm25_corpus)
        
        print(f"✅ Successfully added {len(chunks)} chunks from {file_name}")
    
    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        return text.split()
    
    def search(self, query: str, k: int = 10) -> List[Tuple[str, float, Dict]]:
        try:
            query_embedding = self.model.encode([query], normalize_embeddings=True)[0]
        except Exception as e:
            print(f"Error encoding query: {e}")
            return []
        
        # 1. Semantic search
        try:
            semantic_results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=k * 2
            )
        except Exception as e:
            print(f"Error querying ChromaDB: {e}")
            return []
        
        semantic_scores = {}
        if semantic_results['ids'] and semantic_results['ids'][0]:
            for doc, score, meta in zip(
                semantic_results['documents'][0],
                semantic_results['distances'][0],
                semantic_results['metadatas'][0]
            ):
                similarity = 1 - score
                key = f"{meta['file']}_{meta['chunk_index']}"
                semantic_scores[key] = {
                    'text': doc,
                    'similarity': similarity,
                    'metadata': meta
                }
        
        # 2. Keyword search
        keyword_scores = {}
        if self.bm25_index:
            tokenized_query = self._tokenize(query)
            scores = self.bm25_index.get_scores(tokenized_query)
            
            if scores.max() > 0:
                scores = scores / scores.max()
            
            for idx, (score, meta) in enumerate(zip(scores, self.bm25_metadata)):
                key = f"{meta['file']}_{meta['chunk_index']}"
                if score > 0:
                    keyword_scores[key] = {
                        'text': meta['text'],
                        'similarity': float(score),
                        'metadata': meta
                    }
        
        # 3. Combine scores
        combined_results = []
        all_keys = set(semantic_scores.keys()) | set(keyword_scores.keys())
        
        for key in all_keys:
            sem = semantic_scores.get(key, {})
            kw = keyword_scores.get(key, {})
            
            sem_score = sem.get('similarity', 0)
            kw_score = kw.get('similarity', 0)
            
            combined_score = (
                self.config.semantic_weight * sem_score +
                self.config.bm25_weight * kw_score
            )
            
            if combined_score > self.config.similarity_threshold:
                text = sem.get('text') or kw.get('text')
                metadata = sem.get('metadata') or kw.get('metadata')
                combined_results.append((text, combined_score, metadata))
        
        combined_results.sort(key=lambda x: x[1], reverse=True)
        
        # 4. Rerank top results
        if self.reranker and len(combined_results) > 1:
            try:
                pairs = [[query, text] for text, _, _ in combined_results[:10]]
                scores = self.reranker.predict(pairs)
                
                # Пересортировать по новым оценкам
                reranked = []
                for i, (text, _, meta) in enumerate(combined_results[:10]):
                    reranked.append((text, float(scores[i]), meta))
                reranked.sort(key=lambda x: x[1], reverse=True)
                return reranked[:self.config.rerank_top_k]
            except Exception as e:
                print(f"Rerank error: {e}")
        
        return combined_results[:self.config.rerank_top_k]
    
    def clear(self):
        try:
            if self.collection.count() > 0:
                self.collection.delete(ids=self.collection.get()['ids'])
        except Exception as e:
            print(f"Error clearing ChromaDB: {e}")
        self.bm25_corpus.clear()
        self.bm25_metadata.clear()
        self.bm25_index = None
    
    def get_stats(self) -> Dict:
        try:
            count = self.collection.count()
            unique_files = len(set(m['file'] for m in self.collection.get()['metadatas'])) if count > 0 else 0
            return {
                'total_chunks': count, 
                'total_files': unique_files,
                'embedding_dim': self.embedding_dim
            }
        except Exception as e:
            return {'total_chunks': 0, 'total_files': 0, 'embedding_dim': 0}


# =========================== ANSWER EXTRACTOR ===========================

class AnswerExtractor:
    """Улучшенный экстрактор ответов с поддержкой разных типов вопросов"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.stopwords = {
            'what', 'when', 'where', 'which', 'who', 'whom', 'whose', 'why', 'how',
            'is', 'are', 'was', 'were', 'do', 'does', 'did', 'has', 'have', 'had',
            'will', 'would', 'could', 'should', 'may', 'might', 'must', 'the', 'a',
            'an', 'of', 'to', 'for', 'with', 'on', 'at', 'from', 'by', 'in', 'as',
            'какой', 'какая', 'какое', 'какие', 'кто', 'что', 'где', 'когда', 'почему',
            'зачем', 'как', 'сколько', 'это', 'то', 'эти', 'те', 'свой', 'своя',
            'указан', 'указана', 'указано', 'написано', 'сказано'
        }
        
        # Паттерны для разных типов ответов
        self.patterns = {
            'age': re.compile(r'(\d{1,3})\s*(?:лет|год|года)'),
            'phone': re.compile(r'\+?[\d\s\-\(\)]{10,}'),
            'email': re.compile(r'[\w\.-]+@[\w\.-]+\.\w+'),
            'year': re.compile(r'\b(19|20)\d{2}\b'),
            'date': re.compile(r'\d{1,2}\s+(?:янв|фев|мар|апр|май|июн|июл|авг|сен|окт|ноя|дек)'),
        }
    
    def extract(self, question: str, chunks: List[Tuple]) -> Tuple[str, float, Dict]:
        if not chunks:
            return "Информация не найдена.", 0.0, {}
        
        # Определяем тип вопроса
        question_lower = question.lower()
        question_words = set(re.findall(r'\b[a-zа-я0-9]+\b', question_lower))
        important_words = [w for w in question_words if w not in self.stopwords and len(w) > 1]
        
        if not important_words:
            return self._get_best_sentence(chunks[0][0], chunks[0][1], chunks[0][2])
        
        scored = []
        for text, score, meta in chunks:
            # Извлекаем предложения из чанка
            sentences = re.split(r'[.!?;:]+', text)
            
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < self.config.min_answer_length:
                    continue
                
                sentence_lower = sentence.lower()
                sentence_words = set(re.findall(r'\b[a-zа-я0-9]+\b', sentence_lower))
                
                # Количество совпадающих слов
                matches = len(question_words.intersection(sentence_words))
                if matches == 0:
                    continue
                
                # Плотность совпадений
                word_density = matches / len(sentence_words) if sentence_words else 0
                word_coverage = matches / len(important_words) if important_words else 0
                
                # Базовая релевантность
                relevance = (word_density * 1.5 + word_coverage * 1.5) * score
                
                # Буст для разных типов информации
                # Числа (возраст, даты)
                if re.search(r'\d+', sentence):
                    relevance *= 1.4
                
                # Контакты (email, телефон)
                if re.search(r'[\w\.-]+@[\w\.-]+', sentence) or re.search(r'\+?\d[\d\s\-\(\)]{7,}', sentence):
                    relevance *= 2.0
                
                # Короткие точные ответы
                word_count = len(sentence.split())
                if 3 <= word_count <= 15:
                    relevance *= 1.5
                
                # Проверяем, содержит ли предложение полный ответ
                if self._is_complete_answer(question_lower, sentence_lower):
                    relevance *= 1.8
                
                scored.append((sentence, relevance, meta, matches, word_count))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        
        if scored:
            best = scored[0]
            answer = self._clean_answer(best[0], question)
            
            # Если есть несколько хороших предложений, объединяем
            if len(scored) >= 2 and scored[1][1] > best[1] * 0.6:
                combined = best[0]
                for sent, rel, meta, matches, wc in scored[1:3]:
                    if len(combined) + len(sent) < self.config.max_answer_length:
                        if sent not in combined:
                            combined += ". " + sent
                if len(combined) > len(best[0]):
                    answer = self._clean_answer(combined, question)
            
            return answer[:self.config.max_answer_length], min(0.95, best[1] / 1.5), best[2]
        
        return self._fallback(question, chunks)
    
    def _is_complete_answer(self, question: str, sentence: str) -> bool:
        """Проверяет, содержит ли предложение полный ответ на вопрос"""
        # Если в вопросе есть ключевое слово, и оно есть в предложении
        question_keywords = question.split()
        for kw in question_keywords:
            if len(kw) > 3 and kw in sentence:
                return True
        
        # Проверяем наличие числовых данных
        if re.search(r'\d+', sentence) and any(w in question for w in ['сколько', 'возраст', 'год', 'дата']):
            return True
        
        # Проверяем наличие контактов
        if (re.search(r'@', sentence) or re.search(r'\+?\d', sentence)) and any(w in question for w in ['контакт', 'телефон', 'email', 'почта']):
            return True
        
        return False
    
    def _get_best_sentence(self, text: str, score: float, meta: Dict) -> Tuple[str, float, Dict]:
        sentences = [s.strip() for s in re.split(r'[.!?;:]+', text) 
                    if len(s.strip()) > self.config.min_answer_length]
        if sentences:
            # Приоритет предложениям с числами или контактами
            for sent in sentences:
                if re.search(r'\d+', sent) or re.search(r'@', sent) or re.search(r'\+?\d', sent):
                    return sent[:self.config.max_answer_length], score, meta
            return sentences[0][:self.config.max_answer_length], score, meta
        return text[:self.config.max_answer_length], score, meta
    
    def _clean_answer(self, answer: str, question: str) -> str:
        prefixes = [
            'the answer is', 'answer:', 'it is', 'they are', 'this is',
            'это', 'ответ:', 'ответ', 'следует',
            'в резюме указано', 'указано', 'написано'
        ]
        for prefix in prefixes:
            if answer.lower().startswith(prefix):
                answer = answer[len(prefix):].strip()
                break
        
        # Убираем лишние символы
        answer = re.sub(r'^[.!?;:,\s]+', '', answer)
        answer = re.sub(r'[.!?;:]+$', '', answer)
        
        # Делаем первую букву заглавной
        return answer[0].upper() + answer[1:] if answer else answer
    
    def _fallback(self, question: str, chunks: List[Tuple]) -> Tuple[str, float, Dict]:
        question_words = set(re.findall(r'\b[a-zа-я0-9]+\b', question.lower()))
        best = max(chunks, key=lambda x: len(question_words.intersection(
            set(re.findall(r'\b[a-zа-я0-9]+\b', x[0].lower())))))
        return self._get_best_sentence(best[0], 0.3, best[2])


# =========================== RAG SYSTEM ===========================

class RAGSystem:
    def __init__(self):
        self.config = config
        self.retriever = HybridRetriever(self.config)
        self.extractor = AnswerExtractor(self.config)
    
    def load_document(self, file_path: Path) -> Dict:
        try:
            print(f"Processing file: {file_path}")
            text = DocumentProcessor.process_file(file_path)
            print(f"Extracted {len(text)} characters")
            
            if len(text) < 10:
                return {'success': False, 'error': 'Text is too short'}
            
            chunks = DocumentProcessor.chunk_text(
                text,
                self.config.chunk_size,
                self.config.chunk_overlap
            )
            
            print(f"Created {len(chunks)} chunks")
            
            if not chunks:
                return {'success': False, 'error': 'No chunks created'}
            
            self.retriever.add_documents(file_path.name, chunks)
            
            return {
                'success': True,
                'file_name': file_path.name,
                'chunks': len(chunks),
                'characters': len(text)
            }
        except Exception as e:
            print(f"Error: {e}")
            traceback.print_exc()
            return {'success': False, 'error': str(e)}
    
    def query(self, question: str) -> Dict[str, Any]:
        start = datetime.now()
        results = self.retriever.search(question, k=self.config.top_k)
        
        if not results:
            return {
                'answer': "Информация не найдена.",
                'confidence': 0.0,
                'sources': [],
                'time': (datetime.now() - start).total_seconds()
            }
        
        answer, confidence, meta = self.extractor.extract(question, results)
        
        return {
            'answer': answer,
            'confidence': confidence,
            'sources': [
                {
                    'file': r[2].get('file', 'unknown'),
                    'text': r[0][:200] + "..." if len(r[0]) > 200 else r[0],
                    'score': r[1]
                }
                for r in results[:3]
            ],
            'time': (datetime.now() - start).total_seconds()
        }
    
    def clear(self):
        self.retriever.clear()
    
    def stats(self) -> Dict:
        return self.retriever.get_stats()


# =========================== FASTAPI BACKEND ===========================

app = FastAPI(title="RAG System API", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGSystem()


class QueryRequest(BaseModel):
    question: str


@app.get("/")
async def root():
    stats = rag.stats()
    return {
        "message": "RAG System API v3.0",
        "model": config.embedding_model,
        "embedding_dim": stats.get('embedding_dim', 0),
        "chunk_size": config.chunk_size,
        "file_support": ["PDF", "TXT", "MD", "DOCX"]
    }


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        allowed = ['.pdf', '.txt', '.md', '.docx']
        ext = Path(file.filename).suffix.lower()
        if ext not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {', '.join(allowed)}"
            )
        
        file_path = config.upload_dir / file.filename
        content = await file.read()
        
        if not content:
            raise HTTPException(status_code=400, detail="Empty file")
        
        with open(file_path, "wb") as buffer:
            buffer.write(content)
        
        print(f"File saved: {file_path}, size: {len(content)} bytes")
        
        result = rag.load_document(file_path)
        
        if not result['success']:
            raise HTTPException(status_code=400, detail=result['error'])
        
        return {
            "message": f"File '{file.filename}' uploaded successfully",
            "file": file.filename,
            "chunks": result['chunks'],
            "characters": result['characters']
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"Upload error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
async def query(request: QueryRequest):
    try:
        if not request.question:
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        return rag.query(request.question)
    except Exception as e:
        print(f"Query error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    try:
        return rag.stats()
    except Exception as e:
        return {'total_chunks': 0, 'total_files': 0, 'embedding_dim': 0}


@app.post("/clear")
async def clear():
    try:
        rag.clear()
        return {"message": "All data cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================== CLI ===========================

def cli_mode():
    print("\n" + "="*70)
    print("RAG SYSTEM v3.0 - HYBRID SEARCH + RERANKER".center(70))
    print(f"Model: {config.embedding_model}".center(70))
    print("="*70)
    print("Commands: /help, /stats, /upload <file>, /clear, /exit")
    print("="*70 + "\n")
    
    while True:
        try:
            cmd = input("> ").strip()
            
            if cmd.lower() in ['/exit', 'exit', 'quit']:
                print("\nGoodbye!")
                break
            
            elif cmd.lower() == '/help':
                print("\nCommands: /help, /stats, /upload <file>, /clear, /exit")
                print("\nOr just type your question\n")
                continue
            
            elif cmd.lower() == '/stats':
                stats = rag.stats()
                print(f"\nStatistics:")
                print(f"  Total chunks: {stats['total_chunks']}")
                print(f"  Total files: {stats['total_files']}")
                print(f"  Embedding dim: {stats.get('embedding_dim', 0)}\n")
                continue
            
            elif cmd.lower().startswith('/upload '):
                file_name = cmd[8:].strip()
                file_path = Path(file_name)
                if not file_path.exists():
                    print(f"File not found: {file_name}\n")
                    continue
                
                print(f"Uploading {file_name}...")
                result = rag.load_document(file_path)
                if result['success']:
                    print(f"✓ Uploaded! Chunks: {result['chunks']}\n")
                else:
                    print(f"✗ Error: {result['error']}\n")
                continue
            
            elif cmd.lower() == '/clear':
                rag.clear()
                print("All data cleared!\n")
                continue
            
            elif not cmd:
                continue
            
            result = rag.query(cmd)
            print(f"\nAnswer: {result['answer']}")
            print(f"Confidence: {result['confidence']:.3f}")
            print(f"Time: {result['time']:.2f}s")
            if result['sources']:
                print(f"Source: {result['sources'][0]['file']}")
            print()
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--api':
        print("="*70)
        print("RAG API SERVER v3.0".center(70))
        print("="*70)
        print(f"Model: {config.embedding_model}")
        print(f"Chunk size: {config.chunk_size}")
        print(f"Top K: {config.top_k}")
        print(f"Upload dir: {config.upload_dir}")
        print("="*70)
        print("API: http://localhost:8000")
        print("Docs: http://localhost:8000/docs")
        print("="*70)
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        cli_mode()


if __name__ == "__main__":
    main()