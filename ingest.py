from pinecone import Pinecone
from model import model
import os
from dotenv import load_dotenv
load_dotenv()
document = """
RAG combines retrieval and generation for AI systems.
It improves accuracy by fetching relevant documents.
It is widely used in enterprise AI applications.
"""

def chunk_text(document):
    return [t.strip() for t in document.split(".") if t.strip()]

chunks = chunk_text(document)

embeddings = model.encode(chunks)

def upload_data():
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY")) 
    index = pc.Index("ragproj")

    vectors = []

    for i, chunk in enumerate(chunks):
        vectors.append({
            "id": f"chunk-{i}",
            "values": embeddings[i].tolist(),
            "metadata": {"text": chunk}
        })

    index.upsert(vectors=vectors)
    print("Upload complete")