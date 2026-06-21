#!/usr/bin/env python3
"""
Простой CLI для работы с RAG системой.
Использование: python cli.py [команда] [аргументы]

Команды:
  add <файл.txt>          — загрузить файл в базу
  ask <вопрос>            — задать вопрос
  search <запрос>         — только поиск без LLM
  list                    — список документов
  delete <doc_id>         — удалить документ
  health                  — проверить статус
"""

import sys
import json
import httpx

BASE = "http://localhost:8000"


def health():
    r = httpx.get(f"{BASE}/health")
    data = r.json()
    print(f"✅ Статус:        {data['status']}")
    print(f"📄 Документов:    {data['chroma_docs']} (Chroma) / {data['bm25_chunks']} чанков (BM25)")
    print(f"🤖 LM Studio:     {data['lmstudio']} ({data['lmstudio_url']})")
    print(f"   Модель:        {data['lmstudio_model']}")


def add_file(path: str):
    with open(path, "rb") as f:
        r = httpx.post(f"{BASE}/ingest/file", files={"file": (path, f, "text/plain")}, timeout=60)
    r.raise_for_status()
    d = r.json()
    print(f"✅ Загружено: {d['filename']} → doc_id={d['doc_id']}, чанков: {d['chunks_added']}")


def ask(question: str):
    print(f"\n❓ {question}\n")
    with httpx.Client(timeout=120) as client:
        with client.stream("POST", f"{BASE}/query/stream",
                           json={"question": question, "top_k": 5}) as resp:
            resp.raise_for_status()
            sources_shown = False
            answer = ""
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    obj = json.loads(data)
                    if obj["type"] == "sources" and not sources_shown:
                        print("📚 Источники:")
                        for i, s in enumerate(obj["data"], 1):
                            print(f"  [{i}] score={s['score']:.3f}  {s['id']}")
                            print(f"      «{s['excerpt'][:120]}…»")
                        print("\n💬 Ответ:\n")
                        sources_shown = True
                    elif obj["type"] == "token":
                        print(obj["data"], end="", flush=True)
                        answer += obj["data"]
    print("\n")


def search(query: str):
    r = httpx.post(f"{BASE}/retrieve", json={"question": query, "top_k": 5}, timeout=30)
    r.raise_for_status()
    for i, res in enumerate(r.json()["results"], 1):
        print(f"\n[{i}] id={res['id']}  score={res['score']:.4f}")
        print(f"    {res['text'][:300]}…")


def list_docs():
    r = httpx.get(f"{BASE}/documents")
    r.raise_for_status()
    data = r.json()
    print(f"Документов в базе: {data['total']}")
    for d in data["documents"]:
        print(f"  • {d}")


def delete(doc_id: str):
    r = httpx.request("DELETE", f"{BASE}/documents", json={"doc_id": doc_id})
    r.raise_for_status()
    print(f"✅ Удалён: {doc_id}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(0)

    cmd = args[0]
    try:
        if cmd == "health":
            health()
        elif cmd == "add" and len(args) > 1:
            add_file(args[1])
        elif cmd == "ask" and len(args) > 1:
            ask(" ".join(args[1:]))
        elif cmd == "search" and len(args) > 1:
            search(" ".join(args[1:]))
        elif cmd == "list":
            list_docs()
        elif cmd == "delete" and len(args) > 1:
            delete(args[1])
        else:
            print(__doc__)
    except httpx.ConnectError:
        print("❌ Сервер недоступен. Запусти: uvicorn main:app --reload")
    except httpx.HTTPStatusError as e:
        print(f"❌ HTTP {e.response.status_code}: {e.response.text}")
