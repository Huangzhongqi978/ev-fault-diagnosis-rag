from langchain.schema import Document
from langchain.vectorstores import FAISS
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
from pdf_parse import DataProcess
import torch
import os
from tqdm import tqdm

script_dir = os.path.dirname(__file__)


# Dense语义召回M3E - 带进度条版本
class M3eRetrieverWithProgress(object):
    def __init__(self, embeddings_model_path=None, data_path=None, vector_path=None, pdf_path=None):
        print("🔄 正在加载M3E嵌入模型...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embeddings_model_path,
            model_kwargs={"device": "cuda"},
            encode_kwargs={"batch_size": 32}  # 减小批次大小避免内存问题
        )
        print("✅ M3E嵌入模型加载完成")
        
        if vector_path is None:
            docs = []
            if data_path is not None:
                print("📖 正在读取文本数据...")
                with open(data_path, "r", encoding="utf-8") as file:
                    lines = file.readlines()
                    print(f"📊 共读取 {len(lines)} 行文本数据")
                    docs = self.data_process_with_progress(lines)
                    
            if pdf_path is not None:
                print("📄 正在解析PDF文件...")
                dp = DataProcess(pdf_path)
                dp.ParseBlock(max_seq=1024)
                dp.ParseBlock(max_seq=512)
                dp.ParseAllPage(max_seq=256)
                dp.ParseAllPage(max_seq=512)
                dp.ParseOnePageWithRule(max_seq=256)
                dp.ParseOnePageWithRule(max_seq=512)
                print("✅ PDF解析完成")
                docs = self.data_process_with_progress(dp.data)
                
            print("🔍 正在构建FAISS向量索引...")
            print("⏳ 这可能需要几分钟时间，请耐心等待...")
            
            # 直接构建索引，不使用分批处理避免merge_from问题
            self.vector_store = FAISS.from_documents(docs, self.embeddings)
            
            print("💾 正在保存向量索引...")
            self.vector_store.save_local(os.path.normpath(os.path.join(script_dir, "../vector_db/faiss_m3e_index")))
            print("✅ M3E向量索引构建并保存完成")
        else:
            print("📂 正在加载现有向量索引...")
            self.vector_store = FAISS.load_local(vector_path, self.embeddings, allow_dangerous_deserialization=True)
            print("✅ 向量索引加载完成")

        del self.embeddings
        torch.cuda.empty_cache()  # 清理CUDA缓存

    # 对pdf解析后的文本数据进行处理 - 带进度条
    def data_process_with_progress(self, data):
        docs = []
        for idx, line in enumerate(tqdm(data, desc="处理文本数据")):
            line = line.strip("\n").strip()
            if line:  # 跳过空行
                words = line.split("\t")
                docs.append(Document(page_content=words[0], metadata={"id": idx}))
        return docs

    # 获取top_K分数最高的文档块
    def GetTopK(self, query, k):
        context = self.vector_store.similarity_search_with_score(query, k=k)
        return context

    def GetvectorStore(self):
        return self.vector_store
