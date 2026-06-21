FROM python:3.10-slim

WORKDIR /app

# Установка системных зависимостей
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Копирование requirements.txt и установка зависимостей
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копирование ВСЕГО кода (включая main.py с HTML внутри)
COPY . .

# Создание директорий для данных
RUN mkdir -p /app/chroma_db /app/uploads

# Открываем порт
EXPOSE 8000

# Запуск main.py
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]