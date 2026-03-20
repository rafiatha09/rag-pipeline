# RAG Pipeline

This repository is now the RAG stage that sits after the Mongo ETL crawler pipeline.

The flow is:

```text
MongoDB source collections
    -> clean and chunk source text
    -> Hugging Face embeddings
    -> Qdrant vector dataset
    -> similarity retrieval
    -> Vertex AI grounded answer generation
```

Firestore has been removed from the active pipeline.

## High-Level Flow

This project follows the same core RAG pattern as a typical ingestion -> vector database -> retrieval -> answer architecture.

### 1. Data Source Layer

The upstream crawler/ETL pipeline writes structured documents into MongoDB collections such as:

- `blogs`
- `news`
- `github`
- `research_papers`
- `job_postings`

MongoDB is the source of truth for raw and enriched documents.

### 2. Ingestion / Indexing Layer

When you run `python main.py index-mongo`, this repo:

1. Reads documents from MongoDB
2. Builds a searchable text body from each document
3. Cleans and normalizes the text
4. Splits each document into chunks
5. Converts each chunk into an embedding vector
6. Stores embedded chunks plus metadata in Qdrant

This is the "pre-retrieval" part of the pipeline.

### 3. Retrieval Layer

When a user asks a question, this repo:

1. Embeds the user question using the Hugging Face embedding model
2. Searches Qdrant for the most similar chunks
3. Returns the top matching chunks with their metadata

Embeddings use a Hugging Face sentence-transformer model.

### 4. Answer Generation Layer

After retrieval, the system:

1. Builds a grounded context block from the retrieved chunks
2. Adds citations and source links
3. Sends that context to an LLM for final answer generation

Right now, final answer generation uses Vertex AI when `VERTEX_AI_GENERATION_MODEL` is configured.
If it is not configured, the project still returns grounded retrieved context and citations.

### Architecture Summary

```text
MongoDB documents
    -> build searchable text
    -> clean / normalize
    -> chunk
    -> embed
    -> Qdrant
    -> retrieve similar chunks from user question
    -> build prompt context
    -> LLM answer with citations
```

## Source Data Shape

The RAG indexer expects the MongoDB collections produced by the ETL pipeline:

- `blogs`
- `news`
- `github`
- `research_papers`
- `job_postings`

Each document should match the `SourceDocument` model in [`domain/documents.py`](/Users/rafiatha/Documents/exploration/RAG-Pipeline/domain/documents.py), which mirrors the ETL output shape:

- `collection_name`
- `title`
- `content`
- `summary`
- `source`
- `source_domain`
- `link`
- `platform`
- `topic_query`
- `created_by_user_id`
- `created_by_user_name`

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Create `.env` from [`.env.example`](/Users/rafiatha/Documents/exploration/RAG-Pipeline/.env.example) and set:

```env
MONGODB_URI=mongodb://localhost:27017
MONGODB_DATABASE=market_intelligence

VERTEX_AI_API_KEY=your-vertex-api-key
VERTEX_AI_PROJECT_ID=your-gcp-project-id
VERTEX_AI_LOCATION=us-central1
VERTEX_AI_GENERATION_MODEL=your-vertex-gemini-model

HUGGINGFACE_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
HUGGINGFACE_EMBEDDING_DEVICE=cpu

QDRANT_DATABASE_HOST=localhost
QDRANT_DATABASE_PORT=6333
QDRANT_COLLECTION_NAME=market_intelligence_chunks
```

Start Qdrant locally if needed:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

## Commands

Inspect Mongo source documents:

```bash
python main.py query-docs
python main.py query-docs --topic "agentic ai"
python main.py query-docs --collection github --limit 20
```

Build the vector dataset from Mongo:

```bash
python main.py index-mongo
python main.py index-mongo --topic "agentic ai" --limit 200
python main.py index-mongo --collection blogs --collection news
```

Ask grounded questions:

```bash
python main.py answer "What trends are showing up around agentic AI?"
python main.py answer "What are competitors building?" --topic "agentic ai" --limit 6
```

Optional manual ingest into Mongo + Qdrant:

```bash
python main.py ingest-json sample_docs.json
```

Example JSON:

```json
[
  {
    "collection_name": "blogs",
    "title": "Agentic AI Market Map",
    "content": "Long-form article content",
    "summary": "A quick overview of agentic AI vendors.",
    "source": "Example Blog",
    "source_domain": "example.com",
    "link": "https://example.com/agentic-ai-market-map",
    "platform": "web",
    "topic_query": "agentic ai",
    "created_by_user_id": "local-user",
    "created_by_user_name": "AI Engineer"
  }
]
```

## Notes

- `index-mongo` is the step you run after the ETL has already written documents into MongoDB.
- Hugging Face is the default and only embedding backend in this project.
- Vertex AI is now used only for final answer generation.
- Vertex AI supports `VERTEX_AI_API_KEY` for local key-based auth; if no key is set, the code falls back to the standard project/location auth path.
- If `VERTEX_AI_GENERATION_MODEL` is not configured, the answer command still returns retrieved grounded context and citations.
- Qdrant is the retrieval store; MongoDB stays the source of truth.

## Current Weaknesses

- [ ] No reranking step after vector retrieval, so final context quality depends only on similarity search.
- [ ] No stale-vector cleanup during reindexing, so old chunks can remain in Qdrant after source content changes.
- [ ] Chunking is still fairly simple and not strongly specialized per source type.
- [ ] No hybrid retrieval layer such as dense + keyword/BM25 search.
- [ ] No evaluation pipeline for retrieval quality, citation grounding, or answer faithfulness.
- [ ] Final answer generation still depends on Vertex AI instead of being provider-agnostic.
