import streamlit as st
import boto3
import os
from dotenv import load_dotenv
from llm import call_llm

load_dotenv()

bedrock_agent = boto3.client(
    service_name="bedrock-agent-runtime",
    region_name="us-east-2"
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


def build_prompt(query, context, chat_history):
    # Build conversation history string
    history_str = ""
    for msg in chat_history:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    return f"""You are an HR assistant. Answer the question using only the context below.
If the answer is not in the context, say "I don't have that information."

Context:
{context}

Conversation History:
{history_str}

Current Question:
{query}

Answer:
"""


# ---- Streamlit UI ----
st.set_page_config(page_title="HR Assistant", page_icon="🤖")
st.title("🤖 HR Policy Assistant")
st.caption("Ask me anything about HR or Leave policies!")

# Initialize chat history in session
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if user_input := st.chat_input("Ask a question..."):

    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Retrieve context from KB
    with st.spinner("Searching knowledge base..."):
        context = retrieve_from_kb(user_input)

    # Build prompt with history
    prompt = build_prompt(user_input, context, st.session_state.messages[:-1])

    # Get response from LLM
    with st.spinner("Thinking..."):
        response = call_llm(prompt)

    # Show assistant response
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)