# main_simple.py
import os
import time
import asyncio
import json

from chunking import chunking, knowledge_base_runner
from qdrant_sender import async_send
from question_processor import question_preparation
from question_synonimizer import (
    result_question, lemmatize_ru, context as build_context, learning_model
)
from api import get_iam_token, send_to_yagpt


def index_one_file(base_directory: str):
    """Берём первый .txt из базы, режем и заливаем в Qdrant (без потоков/процессов)."""
    files = knowledge_base_runner(base_directory)
    if not files:
        raise RuntimeError(f"В '{base_directory}' не найдено .txt файлов")

    # Берём первый попавшийся файл
    file_name, file_path = next(iter(files.items()))
    print(f"[KB] Найден файл: {file_name} -> {file_path}")

    # Чанкинг и эмбеддинги (синхронно)
    print("[Chunking] Старт...")
    filechunks = chunking(file_path, file_name)
    if not filechunks:
        raise RuntimeError("chunking() вернуло пусто — проверь путь/кодек файла")

    # Отправляем в Qdrant (асинхронная функция — запускаем напрямую)
    print("[Qdrant] Upsert...")
    asyncio.run(async_send(filechunks, file_name, rewrite=True))
    print("[Qdrant] Готово.")


def ensure_fasttext_model(base_directory: str):
    """Готовим контекст и fastText, если ещё не обучен."""
    model_path = os.path.join("fasttext", "fasttext.model")
    if os.path.exists(model_path):
        print("[Synonyms] Модель fastText найдена — обучение пропущено.")
        return

    print("[Context] Готовим токенизированный контекст по базе...")
    processed_sentences = build_context(base_directory)  # вернёт список предложений (токенизированных)
    print(f"[Context] Предложений: {len(processed_sentences)}")

    print("[Synonyms] Обучение fastText (однократно)...")
    learning_model(processed_sentences)
    print("[Synonyms] Готово.")


def ask(question: str):
    """Простой цикл: лемматизируем→синонимизируем→ищем в Qdrant→спрашиваем YaGPT."""
    print(f"[Q] {question}")

    # 1) лемматизация + синонимизация
    lemmas = lemmatize_ru(question)
    question_top = result_question(" ".join(lemmas))

    # 2) поиск топ-контекста по всем коллекциям Qdrant (async → sync)
    print("[Search] Запрашиваю топ-фрагменты в Qdrant...")
    top_context = asyncio.run(question_preparation(question_top))

    # 3) запрос в YaGPT
    print("[YaGPT] Получаю IAM-токен...")
    iam_token = get_iam_token()
    if not iam_token:
        raise RuntimeError("Не удалось получить IAM-токен (см. api.py).")

    print("[YaGPT] Спрашиваю модель...")
    answer = send_to_yagpt(
        iam_token=iam_token,
        prompt_text=top_context,
        system_prompt=(
            f"Найди в тексте точный ответ на вопрос: '{question}'. "
            "Дай короткий фактологичный ответ. Если ответа нет — верни None."
        ),
        temperature=0.0,
        max_tokens=2000,
        folder_id="b1glp0iqac5h7ihhmh7b"
    )
    print("\n[Answer]\n", answer)


if __name__ == "__main__":
    start = time.time()

    BASE_DIR = "knowledge_base"   # папка с ОДНИМ .txt (или больше — но мы берём первый)
    QUESTION = "Какая документация должна быть представлена при приемочном контроле строительно-монтажных работ?"

    # 1) Индексация одного файла (если уже индексировали — можно закомментировать)
    index_one_file(BASE_DIR)

    # 2) Гарантируем, что есть fastText-модель для синонимов (если уже обучали — проскочит)
    ensure_fasttext_model(BASE_DIR)

    # 3) Спрашиваем
    ask(QUESTION)

    print(f"\n[Done] Время: {time.time() - start:.2f} c")
