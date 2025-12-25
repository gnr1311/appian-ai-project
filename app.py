import faiss
import pickle
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from fastapi.middleware.cors import CORSMiddleware

INDEX_FILE = "index.faiss"
META_FILE = "metadata.pkl"

index = faiss.read_index(INDEX_FILE)
metadata = pickle.load(open(META_FILE, "rb"))
model = SentenceTransformer("all-MiniLM-L6-v2")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class CaseContext(BaseModel):
    claim_type: str
    state: str
    description: str = ""

@app.post("/search")
def search(context: CaseContext):
    query = f"""
    Case Details:
    Claim Type: {context.claim_type}
    State: {context.state}
    Description: {context.description}
    Provide only relevant policy clauses.
    """

    embedding = model.encode(query)
    embedding = np.array([embedding], dtype="float32")

    distances, indices = index.search(embedding, 3)

    results = []
    for idx in indices[0]:
        data = metadata[idx]
        results.append({
            "document": data["document"],
            "page": data["page"],
            "excerpt": data["text"][:400] + "...",
        })

    return {
        "context_used": query,
        "results": results
    }
