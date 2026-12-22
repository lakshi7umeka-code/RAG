from typing import Any

import requests
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field
from pymilvus import AnnSearchRequest, Function, FunctionType, MilvusClient

import inspect
from docling.datamodel.document import ConversionResult
from openai.types import CreateEmbeddingResponse, Embedding

# Prints the exact class fields and types straight from your installed package
print(inspect.getsource(Embedding))
print(inspect.getsource(ConversionResult))

app = FastAPI(title="RAG API")

MILVUS_URI = "http://localhost:19530"
COLLECTION_NAME = "GenAI_collection"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
GENERATION_MODEL = "Orion-zhen/Qwen3-0.6B-AWQ"

milvus_client = MilvusClient(uri=MILVUS_URI)
embed_client = OpenAI(base_url="http://localhost:8001/v1", api_key="EMPTY")
gen_client = OpenAI(base_url="http://localhost:8003/v1", api_key="EMPTY")


