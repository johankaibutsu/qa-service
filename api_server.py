import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import spacy
from search_and_rerank import QAService
import logging

# --- Configuration ---
ABSTENTION_THRESHOLD = 0.35
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- FastAPI App and QA Service Initialization ---
app = FastAPI(
    title="Industrial Safety Q&A Service",
    description="A Q&A service with baseline and reranker search modes over safety documents.",
    version="1.0.0"
)

try:
    nlp = spacy.load("en_core_web_sm")
    qa_service = QAService()
except Exception as e:
    logging.critical(f"FATAL: Could not initialize models or Q&A service. Error: {e}")
    exit(1)


# --- Pydantic Models for API ---
class QueryRequest(BaseModel):
    q: str = Field(..., description="The user's question.", example="What are the hazards of conveyor belts?")
    k: int = Field(3, description="The number of context chunks to return.", example=3)
    mode: str = Field("reranked", description="Search mode: 'baseline' or 'reranked'.", example="reranked")

class Context(BaseModel):
    text: str
    source_title: str
    source_url: str
    score: float

class QueryResponse(BaseModel):
    answer: Optional[str] = None
    contexts: List[Context]
    reranker_used: bool

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logging.error(f"Unhandled exception for request {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred.", "error": str(exc)},
    )

def generate_cited_answer(contexts: List[Context]) -> Optional[str]:
    if not contexts:
        return None

    top_context = contexts[0]
    answer_text = top_context.get("text", "")
    if not answer_text:
        return None
    
    doc = nlp(answer_text)
    cited_sentences = []
    for sent in doc.sents:
        cited_sentences.append(f"{sent.text.strip()} [cite:1]")
    
    return " ".join(cited_sentences)


@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """
    Accepts a question and returns an answer with cited sources.
    """
    if request.mode not in ["baseline", "reranked"]:
        raise HTTPException(status_code=400, detail="Invalid mode. Choose 'baseline' or 'reranked'.")
    
    reranker_used = request.mode == "reranked"
    
    if reranker_used:
        contexts = qa_service.reranked_search(request.q, request.k)
    else:
        contexts = qa_service.baseline_search(request.q, request.k)
    
    if not contexts or contexts[0].get('score', 0.0) < ABSTENTION_THRESHOLD:
        return QueryResponse(
            answer=f"I cannot confidently answer this question. The most relevant information found had a confidence score below the threshold of {ABSTENTION_THRESHOLD}.",
            contexts=contexts,
            reranker_used=reranker_used
        )
    
    answer = generate_cited_answer(contexts)
    
    return QueryResponse(
        answer=answer,
        contexts=contexts,
        reranker_used=reranker_used
    )

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)