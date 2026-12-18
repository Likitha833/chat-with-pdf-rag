"""Chat with your PDF using local keyword-based retrieval and Gemini for answers."""
import os
import sys
import math
import re
import time
from collections import Counter
from google import genai
from pypdf import PdfReader

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
CHAT_MODEL = "gemini-3.5-flash-lite"

def generate_with_retry(prompt):
    """Retry temporary Gemini server overloads a few times."""
    for attempt in range(4):
        try:
            return client.models.generate_content(model=CHAT_MODEL, contents=prompt)
        except Exception as error:
            message = str(error).lower()
            temporary = any(code in message for code in ("503", "unavailable", "429", "resource_exhausted", "500", "internal"))
            if not temporary or attempt == 3:
                raise
            wait_seconds = 2 ** (attempt + 1)
            print(f"Gemini is temporarily busy. Retrying in {wait_seconds} seconds... (attempt {attempt + 2}/4)")
            time.sleep(wait_seconds)


def load_pdf(path):
    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def chunk_text(text, size=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def build_index(chunks):
    """Build a simple local TF-IDF index. No embedding API calls or extra packages."""
    tokenized = [tokenize(chunk) for chunk in chunks]
    document_frequency = Counter()
    for words in tokenized:
        document_frequency.update(set(words))

    total_docs = max(len(chunks), 1)
    vectors = []
    for words in tokenized:
        counts = Counter(words)
        vector = {
            word: count * (math.log((total_docs + 1) / (document_frequency[word] + 1)) + 1)
            for word, count in counts.items()
        }
        vectors.append(vector)
    return vectors


def similarity(vector, query_vector):
    if not vector or not query_vector:
        return 0.0
    dot = sum(value * query_vector.get(word, 0.0) for word, value in vector.items())
    norm_a = math.sqrt(sum(value * value for value in vector.values()))
    norm_b = math.sqrt(sum(value * value for value in query_vector.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve(question, chunks, chunk_vectors, top_k=3):
    words = tokenize(question)
    counts = Counter(words)
    query_vector = {word: float(count) for word, count in counts.items()}
    scores = [similarity(vector, query_vector) for vector in chunk_vectors]
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [chunks[i] for i in best if scores[i] > 0]


def answer(question, context_chunks, all_chunks=None):
    # Broad summary requests should use the whole PDF, not keyword-only retrieval.
    summary_request = any(term in question.lower() for term in
                          ["summarize", "summary", "overview", "explain the whole", "entire pdf", "whole pdf"])

    if summary_request and all_chunks:
        # One request for the full extracted document avoids many sequential API calls.
        full_document = "\n\n---\n\n".join(all_chunks)
        summary_prompt = (
            "Summarize this PDF in simple English. Organize the summary by its main topics. "
            "Preserve important facts, question concepts, and explanations present in the document. "
            "Do not invent information.\n\n"
            f"FULL PDF TEXT:\n{full_document}"
        )
        result = generate_with_retry(summary_prompt)
        return result.text or "The model returned an empty response."

    if not context_chunks:
        return "I could not find a matching section in the document. Try using words from the PDF."
    context = "\n\n---\n\n".join(context_chunks)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say 'I could not find that in the document.'\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    response = generate_with_retry(prompt)
    return response.text or "The model returned an empty response."


def main():
    if len(sys.argv) < 2:
        print("Usage: python chat_with_pdf.py yourfile.pdf")
        return
    pdf_path = sys.argv[1]
    if not os.path.isfile(pdf_path):
        print(f"File not found: {pdf_path}")
        return
    print("Reading PDF and building a local search index...")
    chunks = chunk_text(load_pdf(pdf_path))
    if not chunks:
        print("No readable text was found in this PDF.")
        return
    vectors = build_index(chunks)
    print(f"Ready! {len(chunks)} chunks indexed locally. Type 'exit' to quit.\n")

    while True:
        question = input("You: ")
        if question.strip().lower() == "exit":
            break
        top_chunks = retrieve(question, chunks, vectors)
        try:
            print("\nAI:", answer(question, top_chunks, chunks), "\n")
        except Exception as error:
            print("\nGemini answer error:", error, "\n")


if __name__ == "__main__":
    main()
