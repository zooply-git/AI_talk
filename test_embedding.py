from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np

# 1. 初始化 Embedding 模型
# 这里使用 BAAI/bge-small-zh-v1.5，这是一个非常强大的中文开源 Embedding 模型
# 第一次运行会自动下载模型（约 100MB），可能会慢一点
print("📥 正在加载 Embedding 模型...")
local_model_path = r"D:\Users\86137\Desktop\AI-talk\model_cache\Xorbits\bge-small-zh-v1___5" 
embeddings = HuggingFaceEmbeddings(model_name=local_model_path)

# 2. 准备数据
text_1 = "苹果是一种水果"
text_2 = "香蕉也是水果"
text_3 = "iPhone 是苹果公司生产的手机"

# 3. 将文本转化为向量 (Vector)
# 这一步就是把你之前的 TF-IDF 升级为 稠密向量
vector_1 = embeddings.embed_query(text_1)
vector_2 = embeddings.embed_query(text_2)
vector_3 = embeddings.embed_query(text_3)

print(f"向量维度: {len(vector_1)}") # 通常是 512 或 768 维

# 4. 计算相似度 (使用余弦相似度)
# 越接近 1 表示越相似
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

similarity_1_2 = cosine_similarity(vector_1, vector_2) # 苹果 vs 香蕉
similarity_1_3 = cosine_similarity(vector_1, vector_3) # 苹果 vs iPhone

print(f"🍎 '苹果' 和 '香蕉' 的相似度: {similarity_1_2:.4f}")
print(f"📱 '苹果' 和 'iPhone' 的相似度: {similarity_1_3:.4f}")

# 预期结果：虽然 text_3 也有“苹果”两个字，但语义上，text_1 应该和 text_2 更接近。