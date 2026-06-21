# RAG System v4.0

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?logo=fastapi)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-purple)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Локальная RAG-система с гибридным поиском, реранкингом и поддержкой PDF**

<div align="center">
  <img src="screenshot.jpg" alt="RAG System Interface" width="800">
  <br>
  <em>Интерфейс RAG системы</em>
</div>

## Быстрый старт

### 1. Установка

```bash
pip install -r requirements.txt
```

### 2. Настройка LM Studio

- Скачай модель Qwen3 4B
- Запусти Local Server на порту 1234

### 3. Запуск

```bash
uvicorn main:app --reload
```

Открой: http://localhost:8000

## Конфигурация

Создай `.env`:

```env
LMSTUDIO_BASE_URL=http://localhost:1234/v1
LMSTUDIO_MODEL=local-model
CHUNK_SIZE=300
CHUNK_OVERLAP=50
TOP_K_RETRIEVE=5
TOP_K_RERANK=2
```

## API

| Метод | URL | Описание |
|-------|-----|----------|
| GET | /health | Статус |
| POST | /ingest/file | Загрузить файл |
| POST | /query | Задать вопрос |
| POST | /query/stream | Стриминг |
| GET | /documents | Список |
| DELETE | /documents | Удалить |

## CLI

```bash
python cli.py health          # статус
python cli.py add file.pdf    # загрузить
python cli.py ask "вопрос"    # спросить
python cli.py list            # список
```

## Как работает

1. Документ → чанки → эмбеддинги → ChromaDB + BM25
2. Вопрос → семантический + ключевой поиск
3. RRF fusion → CrossEncoder реранкинг
4. LM Studio → ответ

## Поддержка форматов

- PDF (PyPDF2)
- TXT
- MD

## Решение проблем

```bash
# NumPy ошибка
pip install "numpy<2.0"

# ChromaDB ошибка
pip install chromadb==0.4.22

# LM Studio 400
# Уменьши CHUNK_SIZE или увеличь Context Length
```

## Лицензия

MIT