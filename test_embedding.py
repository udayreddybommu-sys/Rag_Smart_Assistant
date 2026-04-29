from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

# 1. Model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Document
document = """
RAG combines retrieval and generation for AI systems.
It improves accuracy by fetching relevant documents.
It is widely used in enterprise AI applications.
"""

# 3. Chunking
def chunk_text(document):
    return [t.strip() for t in document.split(".") if t.strip()]

chunks = chunk_text(document)

# 4. Embeddings
embeddings = model.encode(chunks)

# 5. Pinecone setup
pc = Pinecone(api_key="pcsk_7VMPMg_M6dR9EHRPbgaJX8XAHdaYMZeUrzZ87RVHXY3DdyQyX9irQnBe9v2jvGJmLzhFTr")
index = pc.Index("ragproj")

# 6. Build vectors
vectors = []

for i, chunk in enumerate(chunks):
    vectors.append({
        "id": f"chunk-{i}",
        "values": embeddings[i].tolist(),
        "metadata": {
            "text": chunk
        }
    })

# 7. UPLOAD (THIS IS WHERE IT GOES)
index.upsert(vectors=vectors)

print("Upload complete")



# Query embedding
query_text = "What is RAG and how does it work??"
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

context = "\n".join(retrieved_texts)
prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{query_text}

Answer:
"""

from openai import OpenAI

client = OpenAI(api_key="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")

def call_llm(prompt):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.7
    )

    return response.choices[0].message.content
response = call_llm(prompt)
print(response)
