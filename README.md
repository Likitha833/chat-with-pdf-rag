# Chat with your PDF (RAG)

A command-line assistant that answers questions from a PDF (for example, my study notes) using
Retrieval-Augmented Generation (RAG). It answers only from the document, which reduces hallucination.

## How it works
1. Load the PDF and extract the text (pypdf)
2. Split the text into overlapping chunks (800 characters, 100 overlap)
3. Convert each chunk into an embedding using Gemini embeddings
4. For each question, embed it and find the top 3 most similar chunks using cosine similarity (NumPy)
5. Send those chunks plus the question to the LLM, instructed to answer only from that context

If the answer is not in the document, the assistant says so instead of guessing.

## Tech
Python, pypdf, NumPy, Google Gemini API (embeddings and LLM)

## Setup
    pip install -r requirements.txt
    set GEMINI_API_KEY=your_key        (Windows)
    export GEMINI_API_KEY=your_key     (Mac/Linux)

Get a free API key from Google AI Studio (aistudio.google.com).

## Run
    python chat_with_pdf.py yourfile.pdf

Type a question and press Enter. Type `exit` to quit.

## Limitations and future work
- Scanned PDFs (images) have no extractable text, so OCR would be needed
- Embeddings are recomputed on every run, so a vector database (ChromaDB or FAISS) would store them
- No chat memory, so each question is independent
- Add a Streamlit web UI and show the source chunks or page numbers with each answer
- Hybrid search (keyword plus vector) and re-ranking for better retrieval
