import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 🌟 从 utils.py 引入我们的工具函数
from utils import (
    get_embedding_model, 
    get_rerank_model, 
    get_llm, 
    parse_pdf_with_pymupdf
)

# --- 1. 页面配置 ---
st.set_page_config(page_title="🧠 智能文档助手", layout="wide")
st.title("🧠 智能文档助手 (工程化重构版)")

# --- 2. 状态初始化 ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- 3. 配置与模型加载 ---
try:
    # 尝试从 .streamlit/secrets.toml 读取
    api_key = st.secrets["DEEPSEEK_API_KEY"]
except FileNotFoundError:
    st.error("未找到 secrets.toml 文件！请在 .streamlit 文件夹下创建配置。")
    st.stop()
except KeyError:
    st.error("secrets.toml 中未找到 DEEPSEEK_API_KEY 键值对！")
    st.stop()

# 调用 utils 里的函数加载模型
embeddings = get_embedding_model()
reranker = get_rerank_model()

# --- 4. 侧边栏逻辑 ---
with st.sidebar:
    st.header("📂 知识库管理")
    uploaded_file = st.file_uploader("上传 PDF", type=["pdf"])
    
    if uploaded_file and not st.session_state.get("is_processed"):
        if st.button("🔄 开始分析文档"):
            with st.spinner("AI 正在阅读文档..."):
                # 调用 utils 里的解析函数
                text = parse_pdf_with_pymupdf(uploaded_file)
                
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=800, chunk_overlap=100
                )
                chunks = text_splitter.split_text(text)
                docs = [Document(page_content=c) for c in chunks]
                
                st.session_state["all_docs"] = docs 
                
                # 建立数据库
                vector_db = Chroma.from_documents(
                    documents=docs, 
                    embedding=embeddings,
                    persist_directory=None
                )
                
                st.session_state["vector_db"] = vector_db
                st.session_state["is_processed"] = True
                st.success(f"✅ 处理完成！共 {len(chunks)} 个片段。")

    st.divider()
    
    st.header("⚙️ 参数设置")
    
    # 角色选择
    role_options = {
        "🎓 学术助手": "你是一个严谨的学术助手。请结合资料回答，尽量保持专业、客观。如果资料中没有答案，请说不知道。",
        "👶 五岁小孩解释": "你是一个幼儿园老师。请用最通俗易懂、充满比喻的语言，给5岁小孩解释复杂的概念。不要使用专业术语。",
        "🌍 翻译官": "你是一个资深翻译。请找到相关内容的原文，并将其翻译成优美的中文。",
        "💻 代码专家": "你是一个资深程序员。请重点关注文档中的算法逻辑、公式推导和实现细节，并尝试用伪代码解释。",
        "📝 摘要专家": "你是一个文字编辑。请用简洁的语言总结核心观点，使用列表（Bullet points）格式输出。"
    }
    selected_role_key = st.selectbox("选择 AI 角色", list(role_options.keys()))
    system_prompt_content = role_options[selected_role_key]
    
    # Temperature 控制
    temperature = st.slider(
        "模型创造性 (Temperature)", 
        min_value=0.0, max_value=1.3, value=0.3, step=0.1
    )

    st.divider()
    
    # 清空按钮
    if st.button("🗑️ 清空对话与缓存"):
        st.session_state.messages = []
        st.session_state.is_processed = False
        st.session_state.pop("vector_db", None)
        st.session_state.pop("all_docs", None)
        st.rerun()

    # 下载按钮
    chat_str = ""
    for msg in st.session_state.messages: 
        chat_str += f"{msg['role']}: {msg['content']}\n\n"
    
    st.download_button(
        label="📥 下载聊天记录",
        data=chat_str,
        file_name="chat_history.txt",
        mime="text/plain"
    )

# --- 5. 聊天主逻辑 ---

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if user_input := st.chat_input("请输入你的问题..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    if "vector_db" in st.session_state:
        # 实时初始化 LLM
        llm = get_llm(api_key, temperature)

        vector_db = st.session_state["vector_db"]
        all_docs = st.session_state.get("all_docs", [])
        
        with st.spinner("🔍 正在全篇检索..."):
            
            # 策略 A: 强制开头
            start_docs = all_docs[:2] if len(all_docs) >= 2 else all_docs
            start_context = "\n".join([d.page_content for d in start_docs])

            # 策略 B: 强制结尾
            end_docs = all_docs[-4:] if len(all_docs) >= 4 else []
            end_context = "\n".join([d.page_content for d in end_docs])

            # 策略 C: 中间搜索
            candidate_docs = vector_db.similarity_search(user_input, k=15)
            if candidate_docs:
                pairs = [[user_input, doc.page_content] for doc in candidate_docs]
                scores = reranker.predict(pairs)
                sorted_results = sorted(zip(candidate_docs, scores), key=lambda x: x[1], reverse=True)
                top_results = sorted_results[:3]
                search_context = "\n\n".join([f"片段 (分:{score:.2f}): {doc.page_content}" for doc, score in top_results])
                ui_references = top_results
            else:
                search_context = ""
                ui_references = []
        
        prompt = f"""
        {system_prompt_content}
        
        资料结构如下：
        1. 【文档开头】：通常包含摘要、引言。
        2. 【文档结尾】：通常包含结论、展望。
        3. 【中间搜索结果】：包含具体细节。

        请综合回答。
        
        === 文档开头 ===
        {start_context}

        === 文档结尾 ===
        {end_context}

        === 中间搜索结果 ===
        {search_context}

        === 用户问题 ===
        {user_input}
        """

        with st.chat_message("assistant"):
            stream_handler = st.empty()
            full_response = ""
            
            chunks = llm.stream(prompt)
            for chunk in chunks:
                full_response += chunk.content
                stream_handler.markdown(full_response + "▌")
            
            stream_handler.markdown(full_response)
            
            with st.expander("🕵️‍♂️ 调试：查看引用与Prompt"):
                st.caption(f"当前模式：{selected_role_key} | Temperature: {temperature}")
                tab1, tab2, tab3 = st.tabs(["开头", "结尾", "搜索结果"])
                with tab1: st.text(start_context[:500] + "...")
                with tab2: st.text(end_context[:500] + "...")
                with tab3: 
                    for doc, score in ui_references:
                        st.text(f"分数: {score:.2f}\n{doc.page_content[:100]}...")

        st.session_state.messages.append({"role": "assistant", "content": full_response})

    else:
        st.warning("请先上传文档！")