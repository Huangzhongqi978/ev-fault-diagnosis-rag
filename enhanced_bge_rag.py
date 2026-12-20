"""
完善的BGE多模态RAG系统
支持文本和图像检索，集成FAISS向量数据库
优化检索策略，支持混合检索和重排序
"""

import os
import json
import pickle
import numpy as np
import faiss
import torch
from PIL import Image
from typing import List, Dict, Any, Optional, Union, Tuple
import logging
from dataclasses import dataclass, asdict
from sentence_transformers import SentenceTransformer
import requests
from sklearn.metrics.pairwise import cosine_similarity
import re
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Document:
    """文档数据结构"""
    content: str
    metadata: Dict[str, Any]
    doc_id: Optional[str] = None
    embedding: Optional[np.ndarray] = None
    image_embedding: Optional[np.ndarray] = None
    
    def to_dict(self):
        return {
            "content": self.content,
            "metadata": self.metadata,
            "doc_id": self.doc_id,
            "embedding": self.embedding.tolist() if self.embedding is not None else None,
            "image_embedding": self.image_embedding.tolist() if self.image_embedding is not None else None
        }
    
    @classmethod
    def from_dict(cls, data):
        doc = cls(
            content=data["content"],
            metadata=data["metadata"],
            doc_id=data.get("doc_id"),
            embedding=np.array(data["embedding"]) if data.get("embedding") else None,
            image_embedding=np.array(data["image_embedding"]) if data.get("image_embedding") else None
        )
        return doc

class EnhancedBGEMultimodalRAG:
    """增强的BGE多模态RAG系统"""
    
    def __init__(self, 
                 text_model_name: str = "BAAI/bge-large-zh-v1.5",
                 image_model_name: str = "clip-ViT-B-32",
                 faiss_index_path: str = "models/faiss_index.bin",
                 documents_path: str = "models/documents.json",
                 device: str = "auto"):
        """
        初始化增强的BGE多模态RAG系统
        
        Args:
            text_model_name: 文本编码模型名称
            image_model_name: 图像编码模型名称
            faiss_index_path: FAISS索引保存路径
            documents_path: 文档保存路径
            device: 设备类型
        """
        self.text_model_name = text_model_name
        self.image_model_name = image_model_name
        self.faiss_index_path = faiss_index_path
        self.documents_path = documents_path
        self.device = device
        
        # 模型组件
        self.text_model = None
        self.image_model = None
        self.faiss_index = None
        self.documents = []
        
        # 配置参数
        self.text_dim = 1024  # BGE-large-zh-v1.5维度
        self.image_dim = 512  # CLIP ViT-B-32维度
        self.fusion_dim = 1536  # 融合后维度
        
        # 检索参数
        self.default_top_k = 10
        self.similarity_threshold = 0.3
        
        # 初始化模型
        self._load_models()
        self._load_or_create_index()
        self._load_documents()
    
    def _load_models(self):
        """加载文本和图像编码模型"""
        try:
            logger.info("正在加载BGE文本编码模型...")
            self.text_model = SentenceTransformer(
                self.text_model_name,
                device=self.device
            )
            logger.info("BGE文本模型加载成功")
            
            logger.info("正在加载CLIP图像编码模型...")
            self.image_model = SentenceTransformer(
                self.image_model_name,
                device=self.device
            )
            logger.info("CLIP图像模型加载成功")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    def _load_or_create_index(self):
        """加载或创建FAISS索引"""
        try:
            if os.path.exists(self.faiss_index_path):
                logger.info("加载现有FAISS索引...")
                self.faiss_index = faiss.read_index(self.faiss_index_path)
                logger.info(f"FAISS索引加载成功，包含 {self.faiss_index.ntotal} 个向量")
            else:
                logger.info("创建新的FAISS索引...")
                # 创建内积索引（用于余弦相似度）
                self.faiss_index = faiss.IndexFlatIP(self.fusion_dim)
                logger.info("新FAISS索引创建成功")
                
        except Exception as e:
            logger.error(f"FAISS索引操作失败: {e}")
            # 创建新索引
            self.faiss_index = faiss.IndexFlatIP(self.fusion_dim)
    
    def _load_documents(self):
        """加载文档"""
        try:
            if os.path.exists(self.documents_path):
                logger.info("加载现有文档...")
                with open(self.documents_path, 'r', encoding='utf-8') as f:
                    docs_data = json.load(f)
                
                self.documents = [Document.from_dict(doc_data) for doc_data in docs_data]
                logger.info(f"加载了 {len(self.documents)} 个文档")
            else:
                logger.info("创建新的文档列表...")
                self.documents = []
                
        except Exception as e:
            logger.error(f"文档加载失败: {e}")
            self.documents = []
    
    def _save_index(self):
        """保存FAISS索引"""
        try:
            os.makedirs(os.path.dirname(self.faiss_index_path), exist_ok=True)
            faiss.write_index(self.faiss_index, self.faiss_index_path)
            logger.info("FAISS索引保存成功")
        except Exception as e:
            logger.error(f"FAISS索引保存失败: {e}")
    
    def _save_documents(self):
        """保存文档"""
        try:
            os.makedirs(os.path.dirname(self.documents_path), exist_ok=True)
            docs_data = [doc.to_dict() for doc in self.documents]
            
            with open(self.documents_path, 'w', encoding='utf-8') as f:
                json.dump(docs_data, f, ensure_ascii=False, indent=2)
            
            logger.info("文档保存成功")
        except Exception as e:
            logger.error(f"文档保存失败: {e}")
    
    def encode_text(self, text: str) -> np.ndarray:
        """编码文本"""
        try:
            # BGE模型需要特殊处理
            if "bge" in self.text_model_name.lower():
                # 添加指令前缀
                instruction = "为这个句子生成表示以用于检索相关文章："
                text_with_instruction = f"{instruction}{text}"
            else:
                text_with_instruction = text
            
            embedding = self.text_model.encode(text_with_instruction)
            
            # 归一化（用于余弦相似度）
            embedding = embedding / np.linalg.norm(embedding)
            
            return embedding
            
        except Exception as e:
            logger.error(f"文本编码失败: {e}")
            return np.zeros(self.text_dim)
    
    def encode_image(self, image: Union[str, Image.Image]) -> np.ndarray:
        """编码图像"""
        try:
            if isinstance(image, str):
                image_pil = Image.open(image).convert('RGB')
            else:
                image_pil = image.convert('RGB')
            
            embedding = self.image_model.encode(image_pil)
            
            # 归一化
            embedding = embedding / np.linalg.norm(embedding)
            
            return embedding
            
        except Exception as e:
            logger.error(f"图像编码失败: {e}")
            return np.zeros(self.image_dim)
    
    def fuse_embeddings(self, 
                       text_embedding: np.ndarray, 
                       image_embedding: Optional[np.ndarray] = None) -> np.ndarray:
        """融合文本和图像嵌入"""
        try:
            if image_embedding is not None:
                # 拼接并投影到融合维度
                combined = np.concatenate([text_embedding, image_embedding])
                
                # 简单的线性投影（实际应用中可以使用更复杂的融合方法）
                if len(combined) < self.fusion_dim:
                    # 填充到目标维度
                    padding = np.zeros(self.fusion_dim - len(combined))
                    fused = np.concatenate([combined, padding])
                else:
                    # 截断到目标维度
                    fused = combined[:self.fusion_dim]
                
                # 归一化
                fused = fused / np.linalg.norm(fused)
                
            else:
                # 只有文本嵌入
                if len(text_embedding) < self.fusion_dim:
                    padding = np.zeros(self.fusion_dim - len(text_embedding))
                    fused = np.concatenate([text_embedding, padding])
                else:
                    fused = text_embedding[:self.fusion_dim]
                
                fused = fused / np.linalg.norm(fused)
            
            return fused
            
        except Exception as e:
            logger.error(f"嵌入融合失败: {e}")
            return np.zeros(self.fusion_dim)
    
    def add_documents(self, documents: List[Document]):
        """添加文档到RAG系统"""
        try:
            logger.info(f"开始添加 {len(documents)} 个文档...")
            
            new_embeddings = []
            
            for i, doc in enumerate(documents):
                logger.info(f"处理文档 {i+1}/{len(documents)}")
                
                # 编码文本
                text_embedding = self.encode_text(doc.content)
                
                # 编码图像（如果有）
                image_embedding = None
                if doc.metadata.get("image_path"):
                    image_path = doc.metadata["image_path"]
                    if os.path.exists(image_path):
                        image_embedding = self.encode_image(image_path)
                
                # 融合嵌入
                fused_embedding = self.fuse_embeddings(text_embedding, image_embedding)
                
                # 更新文档
                doc.embedding = text_embedding
                doc.image_embedding = image_embedding
                doc.doc_id = doc.doc_id or f"doc_{len(self.documents) + i}"
                
                new_embeddings.append(fused_embedding)
            
            # 添加到FAISS索引
            if new_embeddings:
                embeddings_matrix = np.vstack(new_embeddings).astype('float32')
                self.faiss_index.add(embeddings_matrix)
                logger.info(f"向FAISS索引添加了 {len(new_embeddings)} 个向量")
            
            # 添加到文档列表
            self.documents.extend(documents)
            
            # 保存
            self._save_index()
            self._save_documents()
            
            logger.info("文档添加完成")
            
        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            raise
    
    def retrieve_documents(self, 
                          query: str,
                          image: Optional[Union[str, Image.Image]] = None,
                          top_k: int = None,
                          use_image: bool = True,
                          similarity_threshold: float = None) -> List[Dict[str, Any]]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            image: 查询图像
            top_k: 返回文档数量
            use_image: 是否使用图像
            similarity_threshold: 相似度阈值
            
        Returns:
            相关文档列表
        """
        try:
            if not self.documents:
                logger.warning("没有可检索的文档")
                return []
            
            top_k = top_k or self.default_top_k
            similarity_threshold = similarity_threshold or self.similarity_threshold
            
            # 编码查询
            query_text_embedding = self.encode_text(query)
            
            query_image_embedding = None
            if image and use_image:
                query_image_embedding = self.encode_image(image)
            
            # 融合查询嵌入
            query_fused_embedding = self.fuse_embeddings(
                query_text_embedding, 
                query_image_embedding
            )
            
            # FAISS检索
            query_vector = query_fused_embedding.reshape(1, -1).astype('float32')
            similarities, indices = self.faiss_index.search(query_vector, top_k)
            
            # 过滤和排序结果
            results = []
            for similarity, idx in zip(similarities[0], indices[0]):
                if idx < len(self.documents) and similarity >= similarity_threshold:
                    doc = self.documents[idx]
                    results.append({
                        'content': doc.content,
                        'metadata': doc.metadata,
                        'doc_id': doc.doc_id,
                        'similarity': float(similarity),
                        'text_similarity': float(cosine_similarity(
                            query_text_embedding.reshape(1, -1),
                            doc.embedding.reshape(1, -1)
                        )[0][0]) if doc.embedding is not None else 0.0
                    })
            
            # 按相似度排序
            results.sort(key=lambda x: x['similarity'], reverse=True)
            
            logger.info(f"检索到 {len(results)} 个相关文档")
            return results
            
        except Exception as e:
            logger.error(f"文档检索失败: {e}")
            return []
    
    def hybrid_retrieve(self, 
                       query: str,
                       image: Optional[Union[str, Image.Image]] = None,
                       top_k: int = 10,
                       text_weight: float = 0.7,
                       image_weight: float = 0.3) -> List[Dict[str, Any]]:
        """
        混合检索：结合向量检索和关键词检索
        
        Args:
            query: 查询文本
            image: 查询图像
            top_k: 返回文档数量
            text_weight: 文本权重
            image_weight: 图像权重
            
        Returns:
            混合检索结果
        """
        try:
            # 向量检索
            vector_results = self.retrieve_documents(
                query, image, top_k=top_k*2, use_image=True
            )
            
            # 关键词检索
            keyword_results = self._keyword_search(query, top_k=top_k*2)
            
            # 合并和重排序
            combined_results = self._merge_and_rerank(
                vector_results, keyword_results, 
                text_weight, image_weight
            )
            
            return combined_results[:top_k]
            
        except Exception as e:
            logger.error(f"混合检索失败: {e}")
            return self.retrieve_documents(query, image, top_k)
    
    def _keyword_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """关键词检索"""
        try:
            # 提取关键词
            keywords = self._extract_keywords(query)
            
            results = []
            for doc in self.documents:
                score = 0
                content_lower = doc.content.lower()
                
                for keyword in keywords:
                    if keyword.lower() in content_lower:
                        score += content_lower.count(keyword.lower())
                
                if score > 0:
                    results.append({
                        'content': doc.content,
                        'metadata': doc.metadata,
                        'doc_id': doc.doc_id,
                        'keyword_score': score,
                        'similarity': score / len(keywords)  # 归一化分数
                    })
            
            # 按关键词分数排序
            results.sort(key=lambda x: x['keyword_score'], reverse=True)
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"关键词检索失败: {e}")
            return []
    
    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词"""
        # 简单的关键词提取（实际应用中可以使用更复杂的方法）
        keywords = []
        
        # 新能源汽车相关关键词
        ev_keywords = [
            "电池", "电机", "充电", "BMS", "VCU", "故障", "诊断", "维修",
            "纯电动", "混动", "增程", "续航", "快充", "慢充", "电池包",
            "电机控制器", "IGBT", "冷却", "空调", "转向", "制动"
        ]
        
        for keyword in ev_keywords:
            if keyword in text:
                keywords.append(keyword)
        
        # 添加其他重要词汇
        words = re.findall(r'\b\w+\b', text)
        important_words = [w for w in words if len(w) > 1]
        keywords.extend(important_words[:5])  # 最多添加5个词
        
        return list(set(keywords))  # 去重
    
    def _merge_and_rerank(self, 
                         vector_results: List[Dict],
                         keyword_results: List[Dict],
                         text_weight: float = 0.7,
                         image_weight: float = 0.3) -> List[Dict]:
        """合并和重排序结果"""
        try:
            # 创建文档ID到结果的映射
            doc_scores = {}
            
            # 处理向量检索结果
            for result in vector_results:
                doc_id = result['doc_id']
                doc_scores[doc_id] = {
                    'content': result['content'],
                    'metadata': result['metadata'],
                    'doc_id': doc_id,
                    'vector_score': result['similarity'],
                    'keyword_score': 0.0
                }
            
            # 处理关键词检索结果
            for result in keyword_results:
                doc_id = result['doc_id']
                if doc_id in doc_scores:
                    doc_scores[doc_id]['keyword_score'] = result['keyword_score']
                else:
                    doc_scores[doc_id] = {
                        'content': result['content'],
                        'metadata': result['metadata'],
                        'doc_id': doc_id,
                        'vector_score': 0.0,
                        'keyword_score': result['keyword_score']
                    }
            
            # 计算综合分数
            final_results = []
            for doc_id, scores in doc_scores.items():
                combined_score = (
                    text_weight * scores['vector_score'] + 
                    image_weight * scores['keyword_score']
                )
                
                final_results.append({
                    'content': scores['content'],
                    'metadata': scores['metadata'],
                    'doc_id': doc_id,
                    'similarity': combined_score,
                    'vector_score': scores['vector_score'],
                    'keyword_score': scores['keyword_score']
                })
            
            # 按综合分数排序
            final_results.sort(key=lambda x: x['similarity'], reverse=True)
            
            return final_results
            
        except Exception as e:
            logger.error(f"合并重排序失败: {e}")
            return vector_results
    
    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        return {
            "total_documents": len(self.documents),
            "faiss_index_size": self.faiss_index.ntotal if self.faiss_index else 0,
            "text_model": self.text_model_name,
            "image_model": self.image_model_name,
            "text_dim": self.text_dim,
            "image_dim": self.image_dim,
            "fusion_dim": self.fusion_dim
        }

# 测试函数
def test_enhanced_bge_rag():
    """测试增强的BGE RAG系统"""
    print("测试增强的BGE多模态RAG系统...")
    
    # 初始化系统
    rag_system = EnhancedBGEMultimodalRAG()
    
    # 创建测试文档
    test_docs = [
        Document(
            content="新能源汽车电池管理系统(BMS)故障诊断：当BMS检测到电池组电压异常时，会触发保护机制，导致车辆无法启动。",
            metadata={"category": "电池系统", "fault_type": "BMS故障", "severity": "高"}
        ),
        Document(
            content="电机控制器IGBT故障：IGBT模块损坏会导致电机无法正常工作，出现动力中断现象。",
            metadata={"category": "电机系统", "fault_type": "IGBT故障", "severity": "高"}
        )
    ]
    
    # 添加文档
    rag_system.add_documents(test_docs)
    
    # 测试检索
    query = "电池故障导致无法启动"
    results = rag_system.retrieve_documents(query, top_k=5)
    
    print(f"查询: {query}")
    print(f"检索到 {len(results)} 个结果:")
    for i, result in enumerate(results):
        print(f"{i+1}. 相似度: {result['similarity']:.3f}")
        print(f"   内容: {result['content'][:100]}...")
        print(f"   元数据: {result['metadata']}")
        print()
    
    # 测试混合检索
    hybrid_results = rag_system.hybrid_retrieve(query, top_k=3)
    print(f"混合检索结果: {len(hybrid_results)} 个")
    
    # 获取统计信息
    stats = rag_system.get_stats()
    print("系统统计信息:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    test_enhanced_bge_rag()

