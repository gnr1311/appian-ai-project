import os
import pickle
import numpy as np
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

DOC_PATH = "documents"
INDEX_FILE = "index.faiss"
META_FILE = "metadata.pkl"

model = SentenceTransformer("all-MiniLM-L6-v2")

def chunk(text, size=500):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]

metadata = []
corpus_embeddings = []

print("Loading documents...")

for file in os.listdir(DOC_PATH):
    if not file.endswith(".pdf"):
        continue

    path = os.path.join(DOC_PATH, file)
    pdf = PdfReader(path)

    for page_no, page in enumerate(pdf.pages):
        text = page.extract_text()
        chunks = chunk(text)

        for c in chunks:
            embedding = model.encode(c)
            corpus_embeddings.append(embedding)
            metadata.append({
                "document": file,
                "page": page_no + 1,
                "text": c
            })

corpus_embeddings = np.array(corpus_embeddings, dtype="float32")

index = faiss.IndexFlatL2(corpus_embeddings.shape[1])
index.add(corpus_embeddings)

faiss.write_index(index, INDEX_FILE)

with open(META_FILE, "wb") as f:
    pickle.dump(metadata, f)

print("Index Built Successfully")
