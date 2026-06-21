# RAG System v4.0

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?logo=fastapi)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-purple)](https://www.trychroma.com/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Локальная RAG-система с гибридным поиском, реранкингом и поддержкой PDF**

<div align="center">
  <img src="screenshot.jpg" alt="RAG System Interface" width="800">
  <br>
  <em>Интерфейс RAG системы</em>
</div>

## Быстрый старт

### Локальная установка

```bash
pip install -r requirements.txt
```

### Настройка LM Studio

- Скачай модель Qwen3 4B
- Запусти Local Server на порту 1234

### Запуск

```bash
uvicorn main:app --reload
```

Открой: http://localhost:8000

---

## Docker

### Быстрый запуск

```bash
docker-compose build
docker-compose up -d
```

Проверка: http://localhost:8000

### Docker Compose

```yaml
version: '3.8'

services:
  rag-system:
    build: .
    container_name: rag-system
    ports:
      - "8000:8000"
    volumes:
      - ./chroma_db:/app/chroma_db
      - ./uploads:/app/uploads
      - ./docs_meta.json:/app/docs_meta.json
    environment:
      - LMSTUDIO_BASE_URL=http://host.docker.internal:1234/v1
      - LMSTUDIO_MODEL=local-model
      - EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
      - RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
      - CHUNK_SIZE=300
      - CHUNK_OVERLAP=50
      - TOP_K_RETRIEVE=5
      - TOP_K_RERANK=2
    restart: unless-stopped
    extra_hosts:
      - "host.docker.internal:host-gateway"
```

### Docker команды

```bash
docker-compose up -d          # Запуск в фоне
docker-compose down           # Остановка
docker-compose logs -f        # Просмотр логов
docker-compose restart        # Перезапуск
```

### Проверка подключения к LM Studio

```bash
docker exec rag-system curl -f http://host.docker.internal:1234/v1/models
```

### Важные моменты

- LM Studio должен быть запущен на хосте (вне Docker)
- Используйте `host.docker.internal` для доступа к LM Studio
- Тома (`volumes`) сохраняют данные между перезапусками
- Порт 8000 открыт для доступа к интерфейсу

### Устранение проблем в Docker

```bash
# Проблема: "lmstudio": "unavailable"
curl http://localhost:1234/v1/models  # Проверьте LM Studio

# Проблема: порт 8000 занят
# Измените порт в docker-compose.yaml
ports:
  - "8001:8000"

# Проблема: ошибка прав доступа
sudo chmod -R 777 chroma_db uploads

# Проблема: не хватает памяти
# Увеличьте лимиты в Docker Desktop
# Docker Desktop → Settings → Resources → Advanced
```

---

## Конфигурация

Используйте `.env` файл:

```env
LMSTUDIO_BASE_URL=http://localhost:1234/v1
LMSTUDIO_MODEL=local-model
CHUNK_SIZE=300
CHUNK_OVERLAP=50
TOP_K_RETRIEVE=5
TOP_K_RERANK=2
```

---

## API

| Метод | URL | Описание |
|-------|-----|----------|
| GET | `/health` | Статус системы |
| POST | `/ingest/file` | Загрузить файл |
| POST | `/ingest/text` | Загрузить текст |
| POST | `/query` | Задать вопрос |
| POST | `/query/stream` | Стриминг ответа |
| GET | `/documents` | Список документов |
| DELETE | `/documents` | Удалить документ |
| POST | `/retrieve` | Только поиск |

### Примеры запросов

```bash
# Загрузка файла
curl -X POST -F "file=@document.pdf" http://localhost:8000/ingest/file

# Запрос
curl -X POST -H "Content-Type: application/json" \
  -d '{"question": "О чем документ?", "top_k": 3}' \
  http://localhost:8000/query

# Стриминг
curl -X POST -H "Content-Type: application/json" \
  -d '{"question": "Расскажи подробнее", "stream": true}' \
  http://localhost:8000/query/stream
```

---

## Как работает

```
1. Документ → Чанки → Эмбеддинги → ChromaDB + BM25
2. Вопрос → Семантический + Ключевой поиск
3. RRF Fusion → CrossEncoder реранкинг
4. LM Studio → Генерация ответа
```

### Компоненты

| Компонент | Назначение |
|-----------|------------|
| ChromaDB | Векторное хранилище (семантический поиск) |
| BM25 | Классический поиск по ключевым словам |
| CrossEncoder | Точный реранкинг результатов |
| LM Studio | Локальная LLM (Qwen3) |

---

## Поддержка форматов

- PDF (PyPDF2 / pypdf)
- TXT (UTF-8, Latin-1)
- MD (Markdown)

---

## Решение проблем

### Общие проблемы

```bash
# NumPy ошибка
pip install "numpy<2.0"

# ChromaDB ошибка
pip install chromadb==0.4.22

# LM Studio 400 ошибка
# Уменьши CHUNK_SIZE или увеличь Context Length в LM Studio
```

---

## Технологии

- FastAPI - Веб-фреймворк
- ChromaDB - Векторная БД
- Sentence Transformers - Эмбеддинги
- BM25 - Ключевой поиск
- CrossEncoder - Реранкинг
- LM Studio - Локальная LLM
- PyPDF2 - PDF парсинг
- Docker - Контейнеризация

---

## Лицензия

MIT