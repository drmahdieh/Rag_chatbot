from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from bs4 import BeautifulSoup
import requests

from llama_index.core import VectorStoreIndex, Document
from llama_index.llms.litellm import LiteLLM
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# =========================
# CONFIG
# =========================
OPENROUTER_API_KEY = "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"
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
WORDPRESS_SITE_URL = "https://palestinian.homes/"
WORDPRESS_API = WORDPRESS_SITE_URL.rstrip("/") + "/wp-json/wp/v2/posts?per_page=50"

# =========================
# FASTAPI APP
# =========================
app = FastAPI(title="WordPress RAG Chatbot")

# فعال کردن CORS برای اتصال از هر origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# HELPERS
# =========================
def clean_html(html_text: str) -> str:
    soup = BeautifulSoup(html_text, "html.parser")
    return soup.get_text(separator=" ", strip=True)

def load_wordpress_posts():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept": "application/json",
        "Connection": "keep-alive"
    }
    try:
        response = requests.get(WORDPRESS_API, headers=headers, timeout=20)
        response.raise_for_status()
        posts = response.json()
    except Exception as e:
        print(f"خطا در بارگذاری پست‌های وردپرس: {e}")
        return []

    documents = []
    for post in posts:
        title = clean_html(post["title"]["rendered"])
        content = clean_html(post["content"]["rendered"])
        full_text = f"عنوان: {title}\n\n{content}"
        documents.append(Document(text=full_text))

    return documents

# =========================
# LLM
# =========================
llm = LiteLLM(
    provider="openrouter",
    model="openai/gpt-oss-120b:free",
    api_key=OPENROUTER_API_KEY,
    api_base=OPENROUTER_API_BASE,
    custom_llm_provider="openrouter"
)

# =========================
# EMBEDDING
# =========================
embed_model = HuggingFaceEmbedding(
    model_name="intfloat/multilingual-e5-small"
)

# =========================
# GLOBAL VARIABLES FOR RAG
# =========================
query_engine = None
index = None

# =========================
# API MODELS
# =========================
class Query(BaseModel):
    question: str

# =========================
# ROUTES
# =========================
@app.get("/")
def health():
    return {"status": "WordPress RAG chatbot is running"}

@app.post("/chat")
def chat(query: Query):
    global index, query_engine
    try:
        # اگر query_engine ساخته نشده، بساز
        if query_engine is None:
            documents = load_wordpress_posts()
            if not documents:
                return {"answer": "No posts found or error loading WordPress."}

            index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
            query_engine = index.as_query_engine(llm=llm)

        response = query_engine.query(query.question)
        return {"answer": str(response)}

    except Exception as e:
        # fallback پاسخ در صورت خطای داخلی
        return {"answer": f"Error processing request: {str(e)}"}

@app.post("/refresh")
def refresh():
    global index, query_engine
    try:
        documents = load_wordpress_posts()
        if not documents:
            return {"status": "No posts found or error loading WordPress."}

        index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
        query_engine = index.as_query_engine(llm=llm)

        return {"status": "WordPress content refreshed successfully."}

    except Exception as e:
        return {"status": f"Error refreshing: {str(e)}"}
