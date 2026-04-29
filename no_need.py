from pinecone import Pinecone
from model import model
import os
from dotenv import load_dotenv
load_dotenv()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("ragproj")

def retrieve(query_text):
    # Query embedding
    query_embedding = model.encode(query_text).tolist()

    results = index.query(
        vector=query_embedding,
        top_k=3,
        include_metadata=True
    )

    retrieved_texts = [
        match["metadata"]["text"]
        for match in results["matches"]
    ]

    return "\n".join(retrieved_texts)