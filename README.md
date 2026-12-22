<<<<<<< HEAD
# RAG prototype

A small RAG prototype using Milvus for vector search and vLLM for embedding,
reranking, and generation.

## Requirements

- Linux with Docker Compose
- NVIDIA GPU, NVIDIA driver, and NVIDIA Container Toolkit for vLLM
- Python 3.10 or later for the FastAPI application

The vLLM models need substantial GPU memory. A 4 GB GPU may not be able to run
the embedding and generation models together. The reranker is optional: if it
is unavailable, queries use Milvus's retrieval order. Use a larger GPU or
remote model servers for a reliable full query flow.

## Local configuration

```bash
cp .env.example .env
```

Edit `.env` and set a private `MINIO_ROOT_PASSWORD`. Do not commit `.env`.
If reusing an existing MinIO data directory, use the same credentials that
were configured for it.

## Start services

Start Milvus:

```bash
docker compose -f docker-compose.yaml up -d
```

Start the embedding model:

```bash
docker compose -f vLLM-compose.yaml up -d bi-enc
```

For question answering, the generation model must also be running:

```bash
docker compose -f vLLM-compose.yaml up -d gen
```

The reranker is optional:

```bash
docker compose -f vLLM-compose.yaml up -d X-enc
```

If running embedding and generation together exceeds available GPU memory,
run one model on another machine and change its base URL in `rg.py`.

Check its API:

```bash
curl http://localhost:8001/v1/models
```

Generate a sample embedding:

```bash
curl http://localhost:8001/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-Embedding-0.6B","input":"A sample sentence"}'
```

Model files are cached under `MODEL_CACHE_DIRECTORY` (default: `./models`).
That directory and Milvus data under `./volumes` are local runtime data and
are excluded from Git.

## Python API

Create an environment, install dependencies, and start FastAPI:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn rg:app --host 127.0.0.1 --port 8080
```

Upload and ingest a PDF. The app creates its Milvus collection and indexes on
the first ingestion:

```bash
curl -X POST http://localhost:8080/ingest \
  -F 'file=@/path/to/document.pdf'
```

Ask a question:

```bash
curl -X POST http://localhost:8080/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"What does the document say?"}'
```

The ingestion endpoint stores one text chunk and dense embedding per record.
Milvus generates the BM25 sparse field from the stored text. The query endpoint
performs hybrid retrieval, optionally reranks the results, and sends the
retrieved context to the generation model.

## Repository contents

- `rg.py`: FastAPI PDF ingestion and RAG query endpoints
- `docker-compose.yaml`: Milvus, etcd, and MinIO
- `vLLM-compose.yaml`: vLLM model services
- `requirements.txt`: Python dependencies

Do not add model weights, database volumes, local environment files, or Docker
Engine data to commits.
=======
# RAG
>>>>>>> 5ab61ce29543c971306ed037a2186f0d7c56f79a
