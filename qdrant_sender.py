import asyncio
from itertools import islice
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


def batched(iterable, batch_size: int):
    it = iter(iterable)
    while batch := list(islice(it, batch_size)):
        yield batch


def _vector_dim(filechunks: dict) -> int:
    # Берём первый попавшийся вектор (Large приоритетнее)
    seq = filechunks.get("Large") or filechunks.get("Small") or []
    if not seq:
        raise ValueError("filechunks пуст — нечего писать в Qdrant")
    first = seq[0]
    if isinstance(first, dict):
        vec = first["vector"]
    else:
        vec = first.vector
    return len(vec)


def _to_point(p):
    return p if isinstance(p, PointStruct) else PointStruct(**p)


async def async_send(filechunks: dict, filename: str, rewrite: bool = False):
    client = AsyncQdrantClient(
        host="localhost",
        port=6333,
        prefer_grpc=False,   # HTTP надёжнее, особенно при несовпадении версий
        timeout=120,
        # Если поддерживается вашей версией клиента, можно добавить: check_version=False
    )

    collection_name = filename
    try:
        dim = _vector_dim(filechunks)

        # Проверяем/пересоздаём коллекцию
        cols = await client.get_collections()
        exists = any(c.name == collection_name for c in cols.collections)

        if exists and rewrite:
            await client.delete_collection(collection_name)
            exists = False

        if not exists:
            await client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

        # Пишем батчами. Важен wait=True — дождаться применения записи.
        async def upsert_iter(iterable, batch_size: int):
            for batch in batched(iterable, batch_size):
                points = [_to_point(p) for p in batch]
                await client.upsert(
                    collection_name=collection_name,
                    points=points,
                    wait=True,
                )

        await upsert_iter(filechunks.get("Large", []), 200)
        await upsert_iter(filechunks.get("Small", []), 500)

        # Контрольная проверка количества точек
        cnt = await client.count(collection_name=collection_name, exact=True)
        print(f"[Qdrant] {collection_name}: {cnt.count} points written")

    except Exception as e:
        print(f"Error processing {collection_name}: {e}")
        raise
    finally:
        await client.close()
