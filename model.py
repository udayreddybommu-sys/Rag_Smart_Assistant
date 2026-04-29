from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv
load_dotenv()

# 1. Model
model = SentenceTransformer("all-MiniLM-L6-v2")