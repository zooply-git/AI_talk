import streamlit as st
import os
import fitz  # PyMuPDF
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

# 1. 获取当前文件的目录路径 (解决了路径写死的问题)
# 只要 utils.py 和 models 文件夹在同一级，这个逻辑就永远正确
current_dir = os.path.dirname(os.path.abspath(__file__))

# --- 模型加载函数 ---

@st.cache_resource
def get_embedding_model():
    # 自动拼接路径: 当前目录/model_cache/Xorbits/bge-small-zh-v1___5
    model_path = os.path.join(current_dir, "model_cache", "Xorbits", "bge-small-zh-v1___5")
    return HuggingFaceEmbeddings(model_name=model_path)

@st.cache_resource
def get_rerank_model():
    # 自动拼接路径: 当前目录/models/BAAI/bge-reranker-v2-m3
    model_path = os.path.join(current_dir, "models", "BAAI", "bge-reranker-v2-m3")
    print("正在加载 Rerank 模型...")
    return CrossEncoder(model_path)

def get_llm(api_key, temperature):
    # LLM 不需要缓存，因为参数(temperature)会变
    return ChatOpenAI(
        model="deepseek-chat",
        api_key=api_key,
        base_url="https://api.deepseek.com",
        streaming=True, 
        temperature=temperature 
    )

# --- PDF 解析函数 ---

def parse_pdf_with_pymupdf(uploaded_file):
    uploaded_file.seek(0)
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    full_text = ""
    for page in doc:
        blocks = page.get_text("blocks", sort=True)
        for block in blocks:
            if block[6] == 0: # 仅文字
                text = block[4]
                if len(text.strip()) > 2: 
                    full_text += text + "\n"
    return full_text