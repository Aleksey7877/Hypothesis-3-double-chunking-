# import os
# from functools import lru_cache
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from sentence_transformers import SentenceTransformer
# from qdrant_client.models import PointStruct

# @lru_cache(maxsize=None)
# def get_model():
#     return SentenceTransformer("intfloat/multilingual-e5-large")

# def chunking(input_file, name):
#     small_chunk_size = 300
#     small_chunk_overlap = 80
#     large_chunk_size = 2500
#     large_chunk_overlap = 400

#     # Задаем параметры крупного чанка для сохранения основного смысла раздела
#     large_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=large_chunk_size,
#         chunk_overlap=large_chunk_overlap,
#         separators=['\n\nГлава ', '\n\nРаздел ', '\n\nСтатья ', '\nПункт ', '\n\n', '\n'])

#     # Задаем параметры малого чанка, по которому будем искать лучшие совпадения
#     small_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=small_chunk_size,
#         chunk_overlap=small_chunk_overlap,
#         separators=['\n\nГлава ', '\n\nРаздел ', '\n\nСтатья ', '\nПункт ', '\n\n', '\n'])

#     try:
#         with open(input_file, 'r', encoding='utf-8') as f:
#             text = f.read()
#     except FileNotFoundError:
#         print(f"Ошибка: файл {input_file} не найден!")
#         return

#     # Разбиваем текст на большие чанки
#     large_chunks = large_splitter.split_text(text)

#     points_small = []
#     points_large = []
#     model = get_model()
#     i = 0
#     for large_id, large_chunk in enumerate(large_chunks):
#         if len(large_chunk) < small_chunk_size * 2:
#             small_chunks = [large_chunk]
#         else:
#             small_chunks = small_splitter.split_text(large_chunk)
#         large_embedding = model.encode(large_chunk).tolist()

#         points_large.append(PointStruct(
#             id=i,
#             vector=large_embedding,
#             payload={
#                 "document_name": name,
#                 "text": large_chunk,
#                 "parent_id": i    
#             }
#         ))
#         large_id = i
#         i += 1

#         for small_chunk in small_chunks:
#             small_embedding = model.encode(small_chunk).tolist()
#             points_small.append(PointStruct(
#                 id=i,
#                 vector=small_embedding,
#                 payload={
#                     "document_name": name,
#                     "text": None,
#                     "parent_id": large_id
#                 }
#             ))
#             i += 1

#     return {"Large": points_large, "Small": points_small}


# def knowledge_base_runner(directory):
#     txt_files = {}
#     base_dir = os.path.join(os.path.dirname(__file__), directory)
#     if base_dir.endswith(".txt"):
#         return {directory[:-4]: base_dir}
#     else:
#         for root, _, files in os.walk(base_dir):
#             for file in files:
#                 if file.endswith(".txt"):
#                     txt_files.update({file[:-4]: (os.path.join(root, file))})
#     return txt_files


import os
from functools import lru_cache
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from qdrant_client.models import PointStruct

@lru_cache(maxsize=None)
def get_model():
    # ⬇️ Позволим выбирать модель через переменную окружения. По умолчанию — base (быстрее).
    model_name = os.getenv("E5_MODEL", "intfloat/multilingual-e5-base")
    print(f"[Model] Loading: {model_name} ...")
    m = SentenceTransformer(model_name)
    print("[Model] Loaded.")
    return m

def chunking(input_file, name):
    print(f"[Chunking] read: {input_file}")
    small_chunk_size = 300
    small_chunk_overlap = 80
    large_chunk_size = 2500
    large_chunk_overlap = 400

    with open(input_file, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # Разбиваем крупно → внутри на мелкие
    large_splitter = RecursiveCharacterTextSplitter(
        chunk_size=large_chunk_size, chunk_overlap=large_chunk_overlap
    )
    small_splitter = RecursiveCharacterTextSplitter(
        chunk_size=small_chunk_size, chunk_overlap=small_chunk_overlap
    )

    large_chunks = large_splitter.split_text(text)
    print(f"[Chunking] large_chunks: {len(large_chunks)}")

    # ⬇️ Для очень быстрого прогона можно ограничить (например, первыми 10 большими чанками)
    max_large = int(os.getenv("E5_MAX_LARGE", "0"))  # 0 = без ограничений
    if max_large > 0:
        large_chunks = large_chunks[:max_large]
        print(f"[Chunking] large_chunks limited to: {len(large_chunks)}")

    model = get_model()

    points_large = []
    points_small = []

    i = 0
    total = len(large_chunks)
    for idx, large_chunk in enumerate(large_chunks, start=1):
        # Делаем/берём мелкие куски
        small_chunks = small_splitter.split_text(large_chunk) or [large_chunk]

        # Эмбеддинг большого чанка
        if idx == 1 or idx % 10 == 0 or idx == total:
            print(f"[Embed] large {idx}/{total} (len={len(large_chunk)})")
        large_embedding = model.encode(large_chunk).tolist()

        points_large.append(PointStruct(
            id=i,
            vector=large_embedding,
            payload={
                "document_name": name,
                "text": large_chunk,
                "parent_id": i
            }
        ))
        large_id = i
        i += 1

        # Эмбеддинги мелких
        for j, small_chunk in enumerate(small_chunks, start=1):
            if j == 1 and len(small_chunks) > 1:
                print(f"  [Embed] small 1/{len(small_chunks)} (parent={large_id})")
            small_embedding = model.encode(small_chunk).tolist()
            points_small.append(PointStruct(
                id=i,
                vector=small_embedding,
                payload={
                    "document_name": name,
                    "text": None,
                    "parent_id": large_id
                }
            ))
            i += 1

    print(f"[Chunking] done. Large={len(points_large)}, Small={len(points_small)}, Total IDs={i}")
    return {"Large": points_large, "Small": points_small}

def knowledge_base_runner(directory):
    import os
    txt_files = {}
    base_dir = os.path.join(os.path.dirname(__file__), directory)
    if base_dir.endswith(".txt"):
        return {directory[:-4]: base_dir}
    for root, _, files in os.walk(base_dir):
        for file in files:
            if file.endswith(".txt"):
                txt_files[file[:-4]] = os.path.join(root, file)
    return txt_files
