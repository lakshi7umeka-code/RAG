import logging
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import requests
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from fastapi import FastAPI, File, HTTPException, UploadFile
from openai import APIError, OpenAI
from pydantic import BaseModel, Field
from pymilvus import (
    AnnSearchRequest,
    DataType,
    Function,
    FunctionType,
    MilvusClient,
)
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)
app = FastAPI(title="RAG API")

COLLECTION_NAME = "GenAI_collection"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
GENERATION_MODEL = "Orion-zhen/Qwen3-0.6B-AWQ"
EMBEDDING_BATCH_SIZE = 8
MAX_CHUNK_TOKENS = 64
RETRIEVAL_LIMIT = 10
RERANK_LIMIT = 2
RERANK_URL = "http://localhost:8002/v1/rerank"

mlvs_client = MilvusClient(uri="http://localhost:19530")
embed_client = OpenAI(base_url="http://localhost:8001/v1", api_key="EMPTY")
gen_client = OpenAI(base_url="http://localhost:8003/v1", api_key="EMPTY")


class IngestQuery(BaseModel):
    query: str = Field(min_length=1)


def create_collection(dense_dimension: int) -> None:
    schema = MilvusClient.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field(
        field_name="id",
        datatype=DataType.INT64,
        is_primary=True,
    )
    schema.add_field(
        field_name="text",
        datatype=DataType.VARCHAR,
        max_length=65535,
        enable_analyzer=True,
    )
    schema.add_field(
        field_name="text_dense",
        datatype=DataType.FLOAT_VECTOR,
        dim=dense_dimension,
    )
    schema.add_field(
        field_name="text_sparse",
        datatype=DataType.SPARSE_FLOAT_VECTOR,
    )
    schema.add_function(
        Function(
            name="text_bm25",
            input_field_names=["text"],
            output_field_names=["text_sparse"],
            function_type=FunctionType.BM25,
        )
    )

    index_params = MilvusClient.prepare_index_params()
    index_params.add_index(
        field_name="text_dense",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )
    index_params.add_index(
        field_name="text_sparse",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
    )
    mlvs_client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
    )
    mlvs_client.load_collection(collection_name=COLLECTION_NAME)


def extract_pdf_chunks(pdf_path: str) -> list[str]:
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(EMBEDDING_MODEL),
        max_tokens=MAX_CHUNK_TOKENS,
    )
    document = DocumentConverter().convert(source=pdf_path).document
    chunker = HybridChunker(tokenizer=tokenizer)
    return [
        text
        for chunk in chunker.chunk(dl_doc=document)
        if (text := chunker.contextualize(chunk)).strip()
    ]


def make_records(chunks: list[str]) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    vector_dimension: int | None = None

    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
        response = embed_client.embeddings.create(
            input=batch,
            model=EMBEDDING_MODEL,
        )
        embeddings = sorted(response.data, key=lambda item: item.index)
        if len(embeddings) != len(batch) or any(
            item.index != index for index, item in enumerate(embeddings)
        ):
            raise RuntimeError("Embedding service returned unexpected result indexes")

        for chunk, item in zip(batch, embeddings, strict=True):
            if vector_dimension is None:
                vector_dimension = len(item.embedding)
            elif len(item.embedding) != vector_dimension:
                raise RuntimeError("Embedding vectors have inconsistent dimensions")
            records.append({"text": chunk, "text_dense": item.embedding})

    if vector_dimension is None:
        raise ValueError("No text chunks were provided for embedding")
    return records, vector_dimension


@app.post("/ingest")
def ingest_document(file: UploadFile = File(...)) -> dict[str, Any]:
    if Path(file.filename or "").suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="Upload a PDF file")

    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf") as temporary_pdf:
            shutil.copyfileobj(file.file, temporary_pdf)
            temporary_pdf.flush()
            if temporary_pdf.tell() == 0:
                raise HTTPException(status_code=400, detail="Uploaded PDF is empty")
            chunks = extract_pdf_chunks(temporary_pdf.name)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not extract text from the uploaded PDF")
        raise HTTPException(
            status_code=422,
            detail=f"Could not read PDF: {exc}",
        ) from exc

    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="No text could be extracted from the PDF",
        )

    try:
        records, vector_dimension = make_records(chunks)
    except APIError as exc:
        logger.exception("Embedding service request failed")
        raise HTTPException(
            status_code=502,
            detail=f"Embedding service request failed: {exc}",
        ) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    try:
        if not mlvs_client.has_collection(COLLECTION_NAME):
            create_collection(dense_dimension=vector_dimension)
        else:
            mlvs_client.load_collection(collection_name=COLLECTION_NAME)

        insert_result = mlvs_client.insert(
            collection_name=COLLECTION_NAME,
            data=records,
        )
        mlvs_client.flush(collection_name=COLLECTION_NAME)
    except Exception as exc:
        logger.exception("Milvus ingestion failed")
        raise HTTPException(
            status_code=502,
            detail=f"Milvus ingestion failed: {exc}",
        ) from exc

    return {
        "collection": COLLECTION_NAME,
        "chunks_ingested": insert_result["insert_count"],
    }


def extract_documents(search_results: Any) -> list[str]:
    documents: list[str] = []
    for result_group in search_results:
        hits = (
            result_group.get("hits", result_group)
            if isinstance(result_group, Mapping)
            else result_group
        )
        if not isinstance(hits, (list, tuple)):
            continue

        for hit in hits:
            if isinstance(hit, Mapping):
                entity = hit.get("entity", hit)
            else:
                entity = getattr(hit, "entity", None)
            if isinstance(entity, Mapping):
                text = entity.get("text")
            else:
                getter = getattr(hit, "get", None)
                text = getter("text") if callable(getter) else getattr(entity, "text", None)

            if isinstance(text, str) and text and text not in documents:
                documents.append(text)
    return documents


def rerank_documents(query: str, documents: list[str]) -> list[str]:
    try:
        response = requests.post(
            RERANK_URL,
            json={
                "model": RERANKER_MODEL,
                "query": query,
                "documents": documents,
                "top_n": min(RERANK_LIMIT, len(documents)),
            },
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Reranker unavailable; using Milvus order: %s", exc)
        return documents[:RERANK_LIMIT]

    results = payload.get("results", payload.get("data", []))
    ranked_documents = [
        documents[item["index"]]
        for item in sorted(
            results,
            key=lambda result: result.get("relevance_score", result.get("score", 0)),
            reverse=True,
        )
        if isinstance(item, Mapping)
        and isinstance(item.get("index"), int)
        and 0 <= item["index"] < len(documents)
    ]
    return ranked_documents or documents[:RERANK_LIMIT]


@app.post("/query")
def query_documents(ingest_query: IngestQuery) -> dict[str, Any]:
    try:
        if not mlvs_client.has_collection(COLLECTION_NAME):
            raise HTTPException(
                status_code=503,
                detail=f"Milvus collection '{COLLECTION_NAME}' does not exist; ingest a PDF first",
            )
        mlvs_client.load_collection(collection_name=COLLECTION_NAME)
        embedding_response = embed_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=ingest_query.query,
        )
        query_dense_vector = embedding_response.data[0].embedding
        dense_request = AnnSearchRequest(
            data=[query_dense_vector],
            anns_field="text_dense",
            param={"metric_type": "COSINE"},
            limit=RETRIEVAL_LIMIT,
        )
        sparse_request = AnnSearchRequest(
            data=[ingest_query.query],
            anns_field="text_sparse",
            param={"metric_type": "BM25"},
            limit=RETRIEVAL_LIMIT,
        )
        ranker = Function(
            name="rrf",
            input_field_names=[],
            function_type=FunctionType.RERANK,
            params={"reranker": "rrf", "k": 100},
        )
        search_results = mlvs_client.hybrid_search(
            collection_name=COLLECTION_NAME,
            reqs=[dense_request, sparse_request],
            ranker=ranker,
            limit=RETRIEVAL_LIMIT,
            output_fields=["text"],
        )
    except HTTPException:
        raise
    except APIError as exc:
        logger.exception("Embedding service request failed")
        raise HTTPException(
            status_code=502,
            detail=f"Embedding service request failed: {exc}",
        ) from exc
    except Exception as exc:
        logger.exception("Milvus retrieval failed")
        raise HTTPException(
            status_code=502,
            detail=f"Milvus retrieval failed: {exc}",
        ) from exc

    documents = extract_documents(search_results)
    if not documents:
        return {
            "answer": "I could not find any relevant documents.",
            "sources": [],
        }

    selected_documents = rerank_documents(ingest_query.query, documents)
    context = "\n\n".join(
        f"[Document {index + 1}] {text}"
        for index, text in enumerate(selected_documents)
    )
    prompt = (
        "Answer the user's question using only the provided documents. "
        "If the documents do not contain the answer, say so.\n\n"
        f"Documents:\n{context}\n\n"
        f"Question: {ingest_query.query}"
    )
    try:
        completion = gen_client.chat.completions.create(
            model=GENERATION_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
    except APIError as exc:
        logger.exception("Generation service request failed")
        raise HTTPException(
            status_code=502,
            detail=f"Generation service request failed: {exc}",
        ) from exc

    answer = completion.choices[0].message.content
    if not answer:
        raise HTTPException(
            status_code=502,
            detail="Generation service returned an empty answer",
        )
    return {"answer": answer, "sources": selected_documents}
