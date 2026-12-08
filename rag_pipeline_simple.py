#!/usr/bin/env python3
"""
Simple RAG Pipeline using pickle instead of ChromaDB
Works with any Python version
"""

import os
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
import warnings

warnings.filterwarnings("ignore")

from sentence_transformers import SentenceTransformer
import fitz  # PyMuPDF
import numpy as np

# Configuration
DATASET_DIR = Path("datasets/class10")
VECTORDB_DIR = Path("vectordb")
VECTORDB_FILE = VECTORDB_DIR / "textbook_index.pkl"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5

# Subject mapping
SUBJECT_MAP = {
    "Tamil_Part1": "தமிழ் - பகுதி 1",
    "Tamil_Part2": "தமிழ் - பகுதி 2",
    "Mathematics": "கணிதம்",
    "Science": "அறிவியல்",
    "Social_Science": "சமூக அறிவியல்",
    "English": "English",
}

# Global variables
_embedding_model = None
_vector_db = None


def get_embedding_model():
    """Lazy load the embedding model."""
    global _embedding_model
    if _embedding_model is None:
        print("Loading multilingual embedding model...")
        _embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        print("✅ Embedding model loaded!")
    return _embedding_model


def extract_text_from_pdf(pdf_path: Path) -> List[Tuple[int, str]]:
    """Extract text from PDF page by page."""
    pages_text = []

    try:
        doc = fitz.open(pdf_path)

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            text = text.strip()

            if text:
                pages_text.append((page_num + 1, text))

        doc.close()

    except Exception as e:
        print(f"  ❌ Error extracting text from {pdf_path.name}: {e}")

    return pages_text


def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk.strip())

        start += chunk_size - overlap

    return chunks


def process_pdf(pdf_path: Path, subject: str) -> List[Dict]:
    """Process a single PDF."""
    print(f"  Processing: {pdf_path.name}")

    pages_text = extract_text_from_pdf(pdf_path)

    if not pages_text:
        print(f"  ⚠️  No text extracted from {pdf_path.name}")
        return []

    all_chunks = []
    chunk_counter = 0

    for page_num, page_text in pages_text:
        chunks = chunk_text(page_text)

        for chunk in chunks:
            chunk_counter += 1
            chunk_data = {
                "text": chunk,
                "metadata": {
                    "source": pdf_path.name,
                    "subject": subject,
                    "page": page_num,
                    "chunk_id": f"{pdf_path.stem}_p{page_num}_{chunk_counter:04d}",
                },
            }
            all_chunks.append(chunk_data)

    print(f"  ✅ Extracted {len(all_chunks)} chunks from {len(pages_text)} pages")
    return all_chunks


def cosine_similarity(a, b):
    """Calculate cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def index_textbooks(dataset_dir: Path = DATASET_DIR):
    """Main indexing function."""
    print("=" * 70)
    print("📚 Indexing Class 10 Samacheer Kalvi Textbooks")
    print("=" * 70)
    print()

    model = get_embedding_model()

    pdf_files = list(dataset_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"❌ No PDF files found in {dataset_dir.absolute()}")
        return

    print(f"📁 Found {len(pdf_files)} PDF files")
    print()

    all_chunks = []

    for pdf_path in pdf_files:
        subject = SUBJECT_MAP.get(pdf_path.stem, pdf_path.stem)
        chunks = process_pdf(pdf_path, subject)
        all_chunks.extend(chunks)

    if not all_chunks:
        print("❌ No chunks extracted from PDFs")
        return

    print()
    print(f"📊 Total chunks to index: {len(all_chunks)}")
    print()
    print("🔄 Generating embeddings...")
    print()

    texts = [chunk["text"] for chunk in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    # Store in simple dictionary
    vector_db = {
        "texts": texts,
        "embeddings": embeddings,
        "metadatas": [chunk["metadata"] for chunk in all_chunks],
    }

    # Save to disk
    VECTORDB_DIR.mkdir(parents=True, exist_ok=True)
    with open(VECTORDB_FILE, "wb") as f:
        pickle.dump(vector_db, f)

    print()
    print("=" * 70)
    print(f"✅ Indexing complete!")
    print(f"📊 {len(all_chunks)} chunks indexed from {len(pdf_files)} textbooks")
    print(f"💾 Vector database saved to: {VECTORDB_FILE.absolute()}")
    print("=" * 70)
    print()


def load_vector_db():
    """Load the vector database."""
    global _vector_db
    if _vector_db is None:
        if VECTORDB_FILE.exists():
            with open(VECTORDB_FILE, "rb") as f:
                _vector_db = pickle.load(f)
    return _vector_db


def retrieve_context(query: str, top_k: int = TOP_K) -> Tuple[str, List[Dict]]:
    """Retrieve relevant context for a query."""
    try:
        model = get_embedding_model()
        db = load_vector_db()

        if db is None:
            return "", []

        # Generate query embedding
        query_embedding = model.encode([query])[0]

        # Calculate similarities
        similarities = []
        for i, doc_embedding in enumerate(db["embeddings"]):
            sim = cosine_similarity(query_embedding, doc_embedding)
            similarities.append((i, sim))

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        # Get top k results
        top_results = similarities[:top_k]

        if not top_results:
            return "", []

        # Build context
        context_parts = []
        retrieved_chunks = []

        for idx, sim in top_results:
            text = db["texts"][idx]
            metadata = db["metadatas"][idx]

            context_parts.append(
                f"[பாடம்: {metadata['subject']}, பக்கம்: {metadata['page']}]\n{text}\n"
            )

            retrieved_chunks.append(
                {"text": text, "metadata": metadata, "similarity": sim}
            )

        combined_context = "\n".join(context_parts)

        return combined_context, retrieved_chunks

    except Exception as e:
        print(f"Error in retrieve_context: {e}")
        return "", []


if __name__ == "__main__":
    print("Simple RAG Pipeline Module")
    print("Use index_textbooks.py to index textbooks")
