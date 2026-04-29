import boto3
import json
from llm import call_llm
import os
from dotenv import load_dotenv

load_dotenv()

# Bedrock Agent Runtime client (for Knowledge Base retrieval)
bedrock_agent = boto3.client(
    service_name="bedrock-agent-runtime",
    region_name="us-east-2"  # ✅ changed
)

KNOWLEDGE_BASE_ID = os.getenv("KNOWLEDGE_BASE_ID")

def retrieve_from_kb(query_text, num_results=5):
    response = bedrock_agent.retrieve(
        knowledgeBaseId=KNOWLEDGE_BASE_ID,
        retrievalQuery={"text": query_text},
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": num_results
            }
        }
    )

    chunks = [
        result["content"]["text"]
        for result in response["retrievalResults"]
    ]

    return "\n\n".join(chunks)


# Query
query_text = "Can an employer stop from going to vote?"

context = retrieve_from_kb(query_text)

prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{query_text}

Answer:
"""

response = call_llm(prompt)
print(response)