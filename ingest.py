import os
import json
import sqlite3
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from tqdm import tqdm
import logging
import sys

# --- Configuration ---
sys.setrecursionlimit(2000)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# File and Directory Paths
SOURCES_JSON_PATH = 'data/sources.json'
PDF_DIRECTORY = 'data/industrial-safety-pdfs/'
DB_PATH = 'persisted_data/document_chunks.db'
FAISS_INDEX_PATH = 'persisted_data/faiss_index.bin'
DOC_MAPPING_PATH = 'persisted_data/document_mapping.json'

# Chunking and Embedding Parameters
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
EMBEDDING_DIM = 384  # Dimension for all-MiniLM-L6-v2

def setup_database(db_path):
    """Initializes the SQLite database if it doesn't exist."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            source_title TEXT NOT NULL,
            source_url TEXT NOT NULL
        )
    ''')
    
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chunks_fts';")
    if cursor.fetchone() is None:
        cursor.execute('''
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                text,
                content='chunks',
                content_rowid='id'
            )
        ''')
        cursor.execute('''
            CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
            END;
        ''')
    
    conn.commit()
    logging.info(f"Database ready at {db_path}")
    return conn

def parse_and_store_if_needed(conn, pdf_dir, sources_map):
    """
    Parses PDFs and stores chunks ONLY if they haven't been processed before.
    This makes Phase 1 resumable as well.
    """
    logging.info("--- Checking for unprocessed PDFs to parse ---")
    
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT source_title FROM chunks")
    processed_titles = {row[0] for row in cursor.fetchall()}

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE * 5,
        chunk_overlap=CHUNK_OVERLAP * 5,
        length_function=len
    )
    
    pdf_files = [f for f in os.listdir(pdf_dir) if f.endswith('.pdf')]
    
    for filename in tqdm(pdf_files, desc="Checking PDFs"):
        source_info = sources_map.get(filename)
        final_title = source_info['title'] if source_info else filename
        
        if final_title in processed_titles:
            continue

        logging.info(f"New document found: '{final_title}'. Processing...")
        final_url = source_info['url'] if source_info else ""
        file_path = os.path.join(pdf_dir, filename)
        
        try:
            reader = PdfReader(file_path)
            full_text = "".join(page.extract_text() for page in reader.pages if page.extract_text())
            
            if not full_text: continue

            chunks = text_splitter.split_text(full_text)
            for chunk_text in chunks:
                cursor.execute(
                    'INSERT INTO chunks (text, source_title, source_url) VALUES (?, ?, ?)',
                    (chunk_text, final_title, final_url)
                )
        except Exception as e:
            logging.error(f"Failed to parse {filename}: {e}")
            
    conn.commit()
    logging.info("--- PDF parsing check complete ---")

def generate_embeddings_resumable(conn):
    """
    Generates embeddings one-by-one, skipping already processed chunks.
    Saves state after each successful embedding to survive crashes.
    """
    logging.info("--- Starting resumable embedding generation ---")
    
    if os.path.exists(FAISS_INDEX_PATH):
        index = faiss.read_index(FAISS_INDEX_PATH)
        with open(DOC_MAPPING_PATH, 'r') as f:
            document_mapping = {int(k): v for k, v in json.load(f).items()}
        logging.info(f"Loaded existing FAISS index with {index.ntotal} vectors.")
    else:
        index = faiss.IndexFlatIP(EMBEDDING_DIM)
        document_mapping = {}
        logging.info("No existing FAISS index found. Starting fresh.")

    processed_chunk_ids = set(document_mapping.values())
    
    cursor = conn.cursor()
    cursor.execute("SELECT id, text FROM chunks")
    all_chunks = cursor.fetchall()
    chunks_to_process = [chunk for chunk in all_chunks if chunk[0] not in processed_chunk_ids]

    if not chunks_to_process:
        logging.info("All chunks have already been embedded. Nothing to do.")
        return
        
    logging.info(f"Found {len(chunks_to_process)} chunks requiring embedding.")
    
    model = SentenceTransformer(EMBEDDING_MODEL, device='cpu')
    
    for chunk_id, chunk_text in tqdm(chunks_to_process, desc="Embedding Chunks"):
        try:
            embedding = model.encode(
                [chunk_text],
                show_progress_bar=False,
                normalize_embeddings=True
            )
            
            current_index_pos = index.ntotal
            index.add(np.array(embedding, dtype=np.float32))
            document_mapping[current_index_pos] = chunk_id
            
            faiss.write_index(index, FAISS_INDEX_PATH)
            with open(DOC_MAPPING_PATH, 'w') as f:
                json.dump(document_mapping, f)

        except Exception as e:
            logging.error(f"A Python-level error occurred on chunk ID {chunk_id}: {e}")
            logging.error("Skipping this chunk and continuing.")
            continue
            
    logging.info("--- Embedding generation complete ---")


def main():
    """Main ingestion pipeline."""
    os.makedirs('persisted_data', exist_ok=True)
    
    with open(SOURCES_JSON_PATH, 'r') as f:
        sources_list = json.load(f)
    sources_map = {item['filename']: item for item in sources_list if 'filename' in item}
    
    conn = setup_database(DB_PATH)
    parse_and_store_if_needed(conn, PDF_DIRECTORY, sources_map)
    
    generate_embeddings_resumable(conn)
    
    conn.close()
    logging.info("--- Ingestion pipeline finished successfully! ---")

if __name__ == '__main__':
    main()