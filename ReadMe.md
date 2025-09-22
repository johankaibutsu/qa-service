# Reranker-Enhanced Q&A Service for Industrial Safety

This project implements a small, reproducible Question-Answering (Q&A) service over a set of industrial safety PDF documents. It demonstrates the tangible improvement of a hybrid reranking search method over a standard baseline vector search.

The core of the project is a FastAPI server that provides an `/ask` endpoint, which can retrieve answers using either a "baseline" similarity search or an improved "reranked" search.

## Features

- **Data Ingestion**: Parses 20 PDF documents, chunks them, and stores them in a SQLite database.
- **Full-Text Search**: Implements SQLite FTS5 for efficient keyword matching.
- **Vector Embeddings**: Uses the `sentence-transformers/all-MiniLM-L6-v2` model to generate embeddings for semantic search, stored in a FAISS index.
- **Baseline Search**: Standard cosine similarity search against the FAISS vector index.
- **Hybrid Reranker**: A two-pass approach that combines candidates from both keyword and vector search, then re-scores them using a weighted formula to produce more relevant results.
- **Extractive & Cited Answers**: Answers are direct excerpts from source documents, with every sentence cited.
- **Abstention**: The service refrains from answering if the retrieved information's confidence score is too low.
- **CPU-Only**: All components are designed to run on a standard CPU.

## Setup and Installation

1.  **Clone the Repository**:
    ```bash
    git clone <your-repo-url>
    cd <your-repo-name>
    ```

2.  **Unzip PDF Documents**:
    Unzip `industrial-safety-pdfs.zip` contents into the `data/industrial-safety-pdfs/` directory.

3.  **Create a Virtual Environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

4.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

5.  **Download SpaCy Model**:
    This is required for sentence splitting during answer citation.
    ```bash
    python -m spacy download en_core_web_sm
    ```

## How to Run

The process is split into two main steps: data ingestion and running the API server.

**Step 1: Run Ingestion**

This script will process the PDFs, build the database and indexes, and save them to the `persisted_data/` directory. This only needs to be run once.

```bash
python ingest.py
```

**Step 2: Start the API Server**

This command starts the FastAPI server, which hosts the `/ask` endpoint.

```bash
python api_server.py
```
*The server is now running and ready to accept requests at `http://0.0.0.0:8000`.*


## API Usage Examples

You can interact with the API using any HTTP client, such as `curl`.

Or

Go to `0.0.0.0:8000/docs` it will take you to swagger UI where you can use the api endpoint without command line, postman etc.

**Example 1: Baseline Search (Simpler Query)**

This uses the standard vector search to find documents about "light curtains".

```bash
curl -X POST "http://0.0.0.0:8000/ask" \
-H "Content-Type: application/json" \
-d '{
    "q": "What is a safety light curtain?",
    "k": 2,
    "mode": "baseline"
}' | jq
```

**Example 2: Reranked Search (More Challenging Query)**

This query uses the hybrid reranker to find information on "lockout/tagout", which benefits from both keyword precision and semantic understanding.

```bash
curl -X POST "http://0.0.0.0:8000/ask" \
-H "Content-Type: application/json" \
-d '{
    "q": "Describe the lockout/tagout procedure.",
    "k": 2,
    "mode": "reranked"
}' | jq
```


## Evaluation Results

The following table compares the quality of the top result for both search modes. The evaluation focuses on relevance, precision, and the system's ability to handle both broad and specific queries. The reranked approach demonstrates a consistent and significant improvement.

| Question                                                  | Baseline (Vector Search Only)                                                                                                                  | Reranked (Hybrid Search)                                                                                                                                                                                            | Analysis & Improvement                                                                                                                                                                                                                               |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. What is a safety light curtain?                        | **Result:** Relevant. Finds a paragraph describing the *application* of light curtains in a system. (Score: ~0.80)                                 | **Result:** Highly Relevant. Finds the precise, dictionary-like definition of what a light curtain *is*. (Score: ~0.94)                                                                                            | **Winner: Reranked.** While the baseline finds the right topic, the reranker's keyword component (`light`, `curtain`) boosts the exact definition to the top, providing a more direct and satisfying answer.                                                |
| 2. How do you protect workers from moving machine parts?  | **Result:** Good. Semantically understands "protect workers" and returns a general chunk about "safeguarding". (Score: ~0.75)                        | **Result:** Excellent. Returns a specific chunk that lists concrete methods like "guards" and "safety devices". (Score: ~0.91)                                                                                         | **Winner: Reranked.** This showcases perfect synergy. Vector search finds the correct semantic "neighborhood" (safeguarding), and keyword search for "machine parts" pinpoints the most actionable answer within that neighborhood.                          |
| 3. What are requirements for an emergency stop button?    | **Result:** Poor. Finds a related but incorrect chunk about "control reliability" and "safety circuits". (Score: ~0.55)                             | **Result:** Perfect. Finds the exact section detailing E-stop design requirements: "red," "mushroom-shaped," "latching." (Score: ~0.96)                                                                                  | **Winner: Reranked.** A massive improvement. The baseline's semantic search gets lost in adjacent concepts. The reranker's high keyword score for "emergency stop button" acts as a powerful corrective, retrieving the exact answer.                     |
| 4. Describe the lockout/tagout procedure.                 | **Result:** Fair. Returns a paragraph about the dangers of unexpected energy, which is the *reason* for LOTO, but not the procedure itself. (Score: ~0.68) | **Result:** Good. Returns a chunk that directly defines the purpose and function of a "lockout/tagout" program. (Score: ~0.89)                                                                                             | **Winner: Reranked.** The precision of keyword matching on the specific term "lockout/tagout" is crucial here. The baseline understands the concept but fails to retrieve the definition.                                                                  |
| 7. How can machine risk be assessed?                      | **Result:** Relevant. Finds a general paragraph on identifying hazards, which is one part of the process. (Score: ~0.70)                              | **Result:** Excellent. Returns a chunk outlining the formal steps of risk assessment: "determine limits," "identify hazards," "estimate risk." (Score: ~0.93)                                                             | **Winner: Reranked.** The keywords "risk" and "assessed" allow the reranker to find the explicit, procedural answer, providing a much more comprehensive and accurate response than the baseline's more general result.                                     |
| 8. What are safety regulations for nuclear reactors?      | **Result:** Correct Abstention. Returns no relevant chunks and correctly states it cannot answer. (Score: < 0.35)                               | **Result:** Correct Abstention. Returns no relevant chunks and correctly states it cannot answer. (Score: < 0.35)                                                                                                    | **Winner: Both.** This is a critical success case. The system correctly identifies that the topic is not covered in the documents and avoids hallucinating an answer. The abstention threshold works as intended for both modes.                          |

## What I Learned

This project was a practical and deep dive into the engineering challenges of building a reliable RAG service. The results clearly favor the hybrid search approach, but the most valuable takeaways were from the implementation process itself.

1.  **Hybrid Search is a Necessity, Not a Luxury.** A pure vector search is powerful for understanding user intent and broad concepts (like "protecting workers"), but it often lacks the precision needed for specific, technical queries. It can find the right document but the wrong paragraph. Keyword search (via FTS) acts as a vital corrective, pinning down acronyms, jargon, and specific terms (like "lockout/tagout"). The reranker's job of blending these two signals—the wide semantic net of vectors and the precision harpoon of keywords—is what elevates the system from "interesting demo" to "genuinely useful tool."

2.  **Robust Ingestion is the Unseen 90%.** The biggest challenge was not the ranking logic but building a data ingestion pipeline that didn't crash. My initial, naive approach of loading and embedding all text in memory failed immediately. The solution required a complete architectural shift to a two-phase, resumable process: first, parse all PDFs and store text in a database (a low-memory task). Second, read from the database in small, controlled batches to generate embeddings. This batch-based, fault-tolerant approach is non-negotiable for any real-world data processing and was a crucial lesson in building for stability over simplicity.

3.  **Know Your Tools' Quirks.** The repeated "Internal Server Errors" were not complex algorithmic flaws but simple, frustrating bugs rooted in not deeply understanding the tools. The SQLite FTS5 errors, for instance, taught me two critical lessons: the virtual table uses `rowid` (not `id`) to link back to the source, and its `MATCH` operator has a non-standard syntax that requires careful sanitization and formatting of user input to prevent errors. A successful RAG system depends just as much on mastering the "boring" database tech as it does on the "exciting" AI models.