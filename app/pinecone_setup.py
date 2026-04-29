from pinecone import Pinecone, ServerlessSpec
from app.config import PINECONE_API_KEY, INDEX_NAME

pc = Pinecone(api_key="pcsk_5Lz5Lh_9RrnrFJcp8WkdLJsPe6Cp6DK7aRFGvbDLKfJpfXTNiUHn8qVeU3dWqUw6fcqXoK")

def init_pinecone():
    if INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=INDEX_NAME,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print("Index created!")

    index = pc.Index(INDEX_NAME)
    print("Connected to index:", INDEX_NAME)
    return index