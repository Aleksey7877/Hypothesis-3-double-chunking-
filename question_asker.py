import asyncio
import os
import json

from chunking import knowledge_base_runner, chunking
from qdrant_sender import async_send


async def main():
    context_file = os.path.join(os.path.dirname(__file__),
                          "..", "..", "/context/context.json")
    context_file = os.path.abspath(context_file)
    with open(context_file, 'r', encoding='utf-8') as f:
        full_context = json.load(f)
    if full_context == []:
        
    
if __name__ == "__main__":
    asyncio.run(main())

with open("/context/context.json", 'r', encoding='utf-8') as f:
    full_context = json.load(f)