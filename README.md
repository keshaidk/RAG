# RAG System v3.0

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?logo=fastapi)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-purple)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Многоязычная RAG-система (Retrieval-Augmented Generation) с гибридным поиском, реранкингом и извлечением ответов**

<div align="center">

![RAG System Screenshot](screenshot.jpg)

</div>

## О проекте

Эта система позволяет **загружать документы** (PDF, TXT, MD, DOCX), **индексировать их содержимое** с использованием векторизации и **отвечать на вопросы** пользователей с высокой точностью. Система сочетает в себе:

- **Семантический поиск** (ChromaDB + Sentence Transformers)
- **Ключевой поиск** (BM25 алгоритм)
- **Реранкинг результатов** (Cross-Encoder)
- **Умное извлечение ответов** с анализом релевантности

Идеально подходит для работы с корпоративной документацией, резюме, статями, legally documents и другими текстовыми материалами.

## Возможности

### Поиск и извлечение
- **Гибридный поиск**: сочетание семантического (векторного) и ключевого поиска
- **Реранкинг**: переранжирование результатов с помощью кросс-энкодера для максимальной точности
- **Мультиязычность**: полная поддержка русского и английского языков
- **Извлечение ответов**: умный анализ чанков для нахождения точного ответа
- **Оценка уверенности**: расчет confidence score для каждого ответа

### Поддержка форматов
- **PDF** - извлечение текста со страниц
- **TXT** - чтение текстовых файлов (с автоопределением кодировки)
- **MD** - обработка Markdown файлов
- **DOCX** - поддержка Word документов

### Интерфейсы
- **FastAPI** - REST API с автоматической документацией (Swagger/ReDoc)
- **Web UI** - красивый HTML интерфейс для работы через браузер
- **CLI** - командная строка для быстрого тестирования

### Дополнительные функции
- Автоматическая нарезка документов на чанки с сохранением смысла
- Поддержка перекрытия чанков (overlap) для лучшего контекста
- Кэширование векторной базы данных (ChromaDB)
- Статистика по загруженным документам
- Очистка базы данных

## Архитектура

```
┌─────────────────────────────────────────────────────────────┐
│                        RAG System v3.0                          │
├─────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │ Document     │    │ Hybrid       │    │ Answer       │   │
│  │ Processor    │───▶│ Retriever    │───▶│ Extractor    │   │
│  └──────────────┘    └──────────────┘    └──────────────┘   │
│         │                  │                    │              │
│         ▼                  ▼                    ▼              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │ PDF/TXT/MD/  │    │ ChromaDB      │    │ Confidence   │   │
│  │ DOCX parse   │    │ + BM25        │    │ Scoring      │   │
│  └──────────────┘    │ + Reranker    │    └──────────────┘   │
│                      └──────────────┘                         │
│                                                                  │
└─────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
      ┌───────────┐   ┌───────────┐   ┌───────────┐
      │  FastAPI  │   │   CLI     │   │  Web UI   │
      │  (API)    │   │ (Command  │   │  (HTML)   │
      │           │   │  Line)    │   │           │
      └───────────┘   └───────────┘   └───────────┘
```

### Компоненты системы

| Компонент | Технология | Назначение |
|-----------|------------|------------|
| **Document Processor** | PyPDF2, python-docx | Парсинг документов различных форматов |
| **Embedding Model** | Sentence Transformers | Генерация векторных представлений текста |
| **Vector DB** | ChromaDB | Хранение и поиск векторов с высокой скоростью |
| **Keyword Search** | Rank-BM25 | Классический поиск по ключевым словам |
| **Reranker** | Cross-Encoder | Переранжирование результатов для повышения точности |
| **Answer Extractor** | Custom | Извлечение точных ответов из найденных чанков |
| **API** | FastAPI | REST интерфейс для интеграции |
| **Frontend** | HTML/CSS/JS | Веб-интерфейс для пользователей |

## Установка

### Предварительные требования

- Python 3.8 или выше
- 4GB+ ОЗУ (для работы моделей)
- 2GB+ свободного места на диске

### Быстрый старт

#### 1. Клонирование и настройка

```bash
# Переходим в папку проекта
cd C:\Users\zxc\Desktop\rag
```

#### 2. Создание виртуального окружения

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

#### 3. Установка зависимостей

```bash
pip install -r requirements.txt
```

> **Примечание:** Установка `sentence-transformers` и `torch` может занять несколько минут. Для ускорения на GPU используйте CUDA-совместимую версию PyTorch.

#### 4. Запуск системы

**API режим (для разработчиков):**
```bash
python main.py --api
```

**CLI режим (для тестирования):**
```bash
python main.py
```

**Открыть Web UI:**
После запуска API, откройте в браузере:
- **API документация**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Web интерфейс**: [http://localhost:8000](http://localhost:8000)

## Использование

### API Endpoints

| Метод | URL | Описание |
|-------|-----|----------|
| `GET` | `/` | Информация о системе |
| `POST` | `/upload` | Загрузка документа |
| `POST` | `/query` | Задать вопрос |
| `GET` | `/stats` | Статистика базы данных |
| `POST` | `/clear` | Очистка всех данных |

#### Пример использования API

**Загрузка документа:**
```bash
curl -X POST -F "file=@document.pdf" http://localhost:8000/upload
```

**Запрос ответа:**
```bash
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{"question": "Какое образование указано в документе?"}' \
  http://localhost:8000/query
```

**Ответ:**
```json
{
  "answer": "Высшее образование: МГУ, факультет ВМиК",
  "confidence": 0.92,
  "sources": [
    {
      "file": "document.pdf",
      "text": "Образование: Высшее, Московский государственный университет...",
      "score": 0.95
    }
  ],
  "time": 0.45
}
```

### CLI командная строка

```bash
# Запуск CLI режима
python main.py

# Доступные команды:
/help          - Показать справку
/stats         - Показать статистику
/upload <file> - Загрузить файл
/clear         - Очистить базу данных
/exit          - Выход

# Пример работы:
> /upload resume.pdf
> Какое образование указано в резюме?

Answer: Высшее образование: МГУ, факультет ВМиК
Confidence: 0.92
Time: 0.45s
Source: resume.pdf
```

### Web интерфейс

Запустите API режим и откройте [http://localhost:8000](http://localhost:8000) в браузере:

1. Загрузите документ через форму загрузки
2. Дождитесь обработки и индексации
3. Задайте вопрос в поле ввода
4. Получите ответ с оценкой уверенности и источниками

## Конфигурация

Основные параметры системы можно настроить в классе `RAGConfig` (файл `main.py`):

```python
@dataclass
class RAGConfig:
    db_path: Path = Path("chroma_db")           # Путь к базе ChromaDB
    upload_dir: Path = Path("uploads")         # Папка для загруженных файлов
    
    embedding_model: str = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    reranker_model: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
    
    chunk_size: int = 150                       # Размер чанка (символов)
    chunk_overlap: int = 30                    # Перекрытие между чанками
    top_k: int = 10                            # Количество кандидатов для поиска
    rerank_top_k: int = 3                      # Сколько оставить после реранкинга
    
    min_answer_length: int = 5                # Минимальная длина ответа
    max_answer_length: int = 250              # Максимальная длина ответа
    
    bm25_weight: float = 0.2                  # Вес ключевого поиска
    semantic_weight: float = 0.8              # Вес семантического поиска
    similarity_threshold: float = 0.1         # Порог сходства
```

## Структура проекта

```
rag/
├── main.py              # Основной код системы
├── requirements.txt     # Зависимости Python
├── README.md            # Документация
├── index.html           # Web интерфейс
├── screenshot.jpg       # Скриншот системы
├── chroma_db/           # База данных ChromaDB
├── uploads/             # Загруженные документы
├── cache/               # Кэш моделей
└── venv/                # Виртуальное окружение
```

## Примеры использования

### Пример 1: Работа с резюме

```bash
# Загружаем резюме
curl -X POST -F "file=@cv.pdf" http://localhost:8000/upload

# Задаем вопросы
curl -X POST -H "Content-Type: application/json" \
  -d '{"question": "Какие навыки указаны?"}' \
  http://localhost:8000/query

# Ответ: "Python, SQL, Machine Learning, FastAPI, Docker"
```

### Пример 2: Анализ документации

```bash
# Загружаем документацию
curl -X POST -F "file=@api_docs.pdf" http://localhost:8000/upload

# Ищем информацию об API
curl -X POST -H "Content-Type: application/json" \
  -d '{"question": "Как автор化оваться в API?"}' \
  http://localhost:8000/query
```

### Пример 3: Множественные документы

```bash
# Загружаем несколько файлов
curl -X POST -F "file=@contract1.pdf" http://localhost:8000/upload
curl -X POST -F "file=@contract2.pdf" http://localhost:8000/upload

# Система ищет ответы во всех загруженных документах
curl -X POST -H "Content-Type: application/json" \
  -d '{"question": "Какие условия оплаты?"}' \
  http://localhost:8000/query
```

## Советы и рекомендации

### Как улучшить качество ответов

1. **Размер чанков**: Для технической документации используйте `chunk_size = 200-300`. Для резюме и небольших текстов `100-150` достаточно.

2. **Перекрытие**: Увеличьте `chunk_overlap` до 50-100 для лучшего сохранения контекста между чанками.

3. **Веса поиска**: Экспериментируйте с `bm25_weight` и `semantic_weight` в зависимости от типа документов:
   - Для технических текстов: `semantic_weight = 0.9`
   - Для файлов с четкими ключевыми словами: `bm25_weight = 0.4`

4. **Модели**: Для лучшего качества можно использовать более мощные модели:
   ```python
   # Более точная модель для эмбеддингов
   embedding_model = 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2'
   
   # Более мощный реранкер
   reranker_model = 'cross-encoder/ms-marco-MiniLM-L-12-v2'
   ```

### Оптимизация производительности

1. **GPU ускорение**: Установите CUDA-совместимую версию PyTorch для использования GPU.

2. **Кэширование**: ChromaDB автоматически кэширует данные на диске.

3. **Batch обработка**: Для загрузки множества файлов используйте batch обработку.

### Очистка и сброс

```bash
# Очистка всех данных
curl -X POST http://localhost:8000/clear

# Удаление базы данных
rmdir /s /q chroma_db

# Удаление загруженных файлов
del /q uploads\*
```

## Решение проблем

### Ошибка: "Out of memory"

**Решение:**
- Уменьшите `chunk_size` до 100-150
- Используйте более легкие модели
- Запускайте систему на машине с большим количеством ОЗУ

### Ошибка: "Model not found"

**Решение:**
```bash
# Установите конкретную версию модели
pip install sentence-transformers
# или
pip install torch
```

### Медленная работа

**Решение:**
- Используйте GPU (установите CUDA)
- Уменьшите `top_k` параметр
- Используйте более легкие модели

### Низкое качество ответов

**Решение:**
- Увеличьте `chunk_size` и `chunk_overlap`
- Настройте веса `bm25_weight` и `semantic_weight`
- Используйте более точные модели
- Проверьте кодировку загружаемых файлов

## Используемые технологии

| Технология | Версия | Назначение |
|------------|--------|------------|
| [Python](https://python.org) | 3.8+ | Язык программирования |
| [FastAPI](https://fastapi.tiangolo.com) | 0.104+ | Web фреймворк |
| [ChromaDB](https://www.trychroma.com) | 0.4+ | Векторная база данных |
| [Sentence Transformers](https://www.sbert.net) | 2.2+ | Модели эмбеддингов |
| [Rank-BM25](https://github.com/ramit129/rank_bm25) | 0.2+ | Алгоритм BM25 |
| [PyPDF2](https://pypdf2.readthedocs.io) | 3.0+ | Парсинг PDF |
| [python-docx](https://python-docx.readthedocs.io) | - | Парсинг DOCX |
| [Pydantic](https://pydantic.dev) | - | Валидация данных |
| [Uvicorn](https://www.uvicorn.org) | 0.24+ | ASGI сервер |

## Лицензия

Проект распространяется под лицензией **MIT**. Смотрите файл `LICENSE` для деталей.

