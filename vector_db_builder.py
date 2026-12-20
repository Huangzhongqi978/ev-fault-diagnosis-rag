#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新能源汽车故障诊断RAG系统 - FAISS向量数据库构建器
使用BGE-small-zh-v1.5向量化模型
"""

import os
import json
import logging
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple
import pickle
from pathlib import Path
import time

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VectorDatabaseBuilder:
    """FAISS向量数据库构建器"""
    
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", db_path: str = "vector_db"):
        self.model_name = model_name
        self.db_path = Path(db_path)
        self.db_path.mkdir(exist_ok=True)
        
        # 初始化向量化模型
        logger.info(f"正在加载向量化模型: {model_name}")
        self.encoder = SentenceTransformer(model_name)
        logger.info("向量化模型加载完成")
        
        # FAISS索引
        self.index = None
        self.documents = []
        self.metadata = []
        
    def load_data_from_json(self, json_file: str) -> List[Dict[str, Any]]:
        """从JSON文件加载数据"""
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"从 {json_file} 加载了 {len(data)} 条数据")
        return data
    
    def preprocess_document(self, doc: Dict[str, Any]) -> str:
        """预处理文档，提取关键信息"""
        # 构建文档文本
        text_parts = []
        
        # 添加标题
        if 'title' in doc:
            text_parts.append(f"标题: {doc['title']}")
        
        # 添加分类信息
        if 'category' in doc:
            text_parts.append(f"分类: {doc['category']}")
        
        # 添加故障类型
        if 'fault_type' in doc:
            text_parts.append(f"故障类型: {doc['fault_type']}")
        
        # 添加严重程度
        if 'severity' in doc:
            text_parts.append(f"严重程度: {doc['severity']}")
        
        # 添加标签
        if 'tags' in doc:
            text_parts.append(f"标签: {', '.join(doc['tags'])}")
        
        # 添加主要内容
        if 'content' in doc:
            text_parts.append(f"内容: {doc['content']}")
        
        return "\n".join(text_parts)
    
    def chunk_document(self, text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
        """将长文档分块"""
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            # 尝试在句号处分割
            if end < len(text):
                last_period = chunk.rfind('。')
                if last_period > chunk_size // 2:  # 如果句号位置合理
                    chunk = chunk[:last_period + 1]
                    end = start + last_period + 1
            
            chunks.append(chunk.strip())
            start = end - overlap
            
            if start >= len(text):
                break
        
        return chunks
    
    def build_embeddings(self, documents: List[Dict[str, Any]]) -> Tuple[np.ndarray, List[str], List[Dict]]:
        """构建文档嵌入向量"""
        logger.info("开始构建文档嵌入向量...")
        
        all_chunks = []
        all_metadata = []
        
        for i, doc in enumerate(documents):
            # 预处理文档
            processed_text = self.preprocess_document(doc)
            
            # 分块处理
            chunks = self.chunk_document(processed_text)
            
            for j, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                
                # 保存元数据
                metadata = {
                    'doc_id': doc.get('id', f'doc_{i}'),
                    'chunk_id': f'{doc.get("id", f"doc_{i}")}_chunk_{j}',
                    'title': doc.get('title', ''),
                    'category': doc.get('category', ''),
                    'fault_type': doc.get('fault_type', ''),
                    'severity': doc.get('severity', ''),
                    'tags': doc.get('tags', []),
                    'chunk_index': j,
                    'total_chunks': len(chunks),
                    'source': doc.get('source', 'unknown')
                }
                all_metadata.append(metadata)
        
        logger.info(f"文档分块完成，共 {len(all_chunks)} 个文本块")
        
        # 生成嵌入向量
        logger.info("正在生成嵌入向量...")
        embeddings = self.encoder.encode(all_chunks, show_progress_bar=True)
        
        logger.info(f"嵌入向量生成完成，维度: {embeddings.shape}")
        
        return embeddings, all_chunks, all_metadata
    
    def build_faiss_index(self, embeddings: np.ndarray) -> faiss.Index:
        """构建FAISS索引"""
        logger.info("正在构建FAISS索引...")
        
        # 获取向量维度
        dimension = embeddings.shape[1]
        
        # 创建FAISS索引（使用内积相似度）
        index = faiss.IndexFlatIP(dimension)
        
        # 归一化向量（内积索引需要归一化）
        faiss.normalize_L2(embeddings)
        
        # 添加向量到索引
        index.add(embeddings.astype('float32'))
        
        logger.info(f"FAISS索引构建完成，包含 {index.ntotal} 个向量")
        
        return index
    
    def save_database(self, index: faiss.Index, chunks: List[str], metadata: List[Dict]):
        """保存向量数据库"""
        logger.info("正在保存向量数据库...")
        
        # 保存FAISS索引
        index_path = self.db_path / "faiss_index.bin"
        faiss.write_index(index, str(index_path))
        
        # 保存文档块
        chunks_path = self.db_path / "chunks.pkl"
        with open(chunks_path, 'wb') as f:
            pickle.dump(chunks, f)
        
        # 保存元数据
        metadata_path = self.db_path / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        # 保存配置信息
        config = {
            'model_name': self.model_name,
            'dimension': index.d,
            'total_vectors': index.ntotal,
            'index_type': 'IndexFlatIP',
            'created_time': time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        config_path = self.db_path / "config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        logger.info(f"向量数据库已保存到: {self.db_path}")
        logger.info(f"- FAISS索引: {index_path}")
        logger.info(f"- 文档块: {chunks_path}")
        logger.info(f"- 元数据: {metadata_path}")
        logger.info(f"- 配置: {config_path}")
    
    def build_database(self, json_file: str):
        """构建完整的向量数据库"""
        logger.info("开始构建新能源汽车故障诊断向量数据库...")
        
        # 加载数据
        documents = self.load_data_from_json(json_file)
        
        # 构建嵌入向量
        embeddings, chunks, metadata = self.build_embeddings(documents)
        
        # 构建FAISS索引
        index = self.build_faiss_index(embeddings)
        
        # 保存数据库
        self.save_database(index, chunks, metadata)
        
        logger.info("向量数据库构建完成！")
        
        return index, chunks, metadata

class VectorDatabaseRetriever:
    """向量数据库检索器"""
    
    def __init__(self, db_path: str = "vector_db"):
        self.db_path = Path(db_path)
        
        # 加载配置
        config_path = self.db_path / "config.json"
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        
        # 加载向量化模型
        self.encoder = SentenceTransformer(self.config['model_name'])
        
        # 加载FAISS索引
        index_path = self.db_path / "faiss_index.bin"
        self.index = faiss.read_index(str(index_path))
        
        # 加载文档块和元数据
        chunks_path = self.db_path / "chunks.pkl"
        if not chunks_path.exists():
            chunks_path = self.db_path / "documents.pkl"
        
        with open(chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)
        
        metadata_path = self.db_path / "metadata.pkl"
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        logger.info(f"向量数据库加载完成，包含 {len(self.chunks)} 个文档块")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """搜索相关文档"""
        # 编码查询
        query_embedding = self.encoder.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # 搜索
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        # 构建结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # 有效索引
                result = {
                    'score': float(score),
                    'chunk': self.chunks[idx],
                    'metadata': self.metadata[idx]
                }
                results.append(result)
        
        return results

def main():
    """主函数"""
    # 构建向量数据库
    builder = VectorDatabaseBuilder()
    
    # 检查数据文件是否存在
    data_file = "data/new_energy_vehicle_faults.json"
    if not os.path.exists(data_file):
        logger.error(f"数据文件不存在: {data_file}")
        logger.info("请先运行 data_collector.py 生成数据")
        return
    
    # 构建数据库
    index, chunks, metadata = builder.build_database(data_file)
    
    print(f"\n向量数据库构建完成！")
    print(f"包含 {len(chunks)} 个文档块")
    print(f"向量维度: {index.d}")
    print(f"数据库保存在: {builder.db_path}")

if __name__ == "__main__":
    main()
