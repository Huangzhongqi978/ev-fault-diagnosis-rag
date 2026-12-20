#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新能源汽车故障诊断RAG系统
集成向量检索和Qwen多模态大模型
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import time

# 导入自定义模块
from vector_db_builder import VectorDatabaseRetriever
from qwen_multimodal import QwenMultimodalLLM

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class NewEnergyVehicleRAGSystem:
    """新能源汽车故障诊断RAG系统"""
    
    def __init__(self, 
                 vector_db_path: str = "comprehensive_vector_db",
                 qwen_model_path: str = "Qwen/Qwen2-VL-2B-Instruct",
                 device: str = "auto"):
        """
        初始化RAG系统
        
        Args:
            vector_db_path: 向量数据库路径
            qwen_model_path: Qwen模型路径
            device: 运行设备
        """
        self.vector_db_path = vector_db_path
        self.qwen_model_path = qwen_model_path
        self.device = device
        
        # 初始化组件
        self.retriever = None
        self.llm = None
        
        # 初始化系统
        self._initialize_system()
    
    def _initialize_system(self):
        """初始化系统组件"""
        logger.info("正在初始化RAG系统...")
        
        # 初始化向量检索器
        try:
            self.retriever = VectorDatabaseRetriever(self.vector_db_path)
            logger.info("向量检索器初始化成功")
        except Exception as e:
            logger.error(f"向量检索器初始化失败: {e}")
            raise
        
        # 初始化Qwen多模态模型
        try:
            self.llm = QwenMultimodalLLM(
                model_name=self.qwen_model_path,
                device=self.device
            )
            logger.info("Qwen多模态模型初始化成功")
        except Exception as e:
            logger.error(f"Qwen模型初始化失败: {e}")
            raise
        
        logger.info("RAG系统初始化完成")
    
    def retrieve_relevant_documents(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """检索相关文档"""
        try:
            results = self.retriever.search(query, top_k)
            logger.info(f"检索到 {len(results)} 个相关文档")
            return results
        except Exception as e:
            logger.error(f"文档检索失败: {e}")
            return []
    
    def format_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """格式化检索到的文档为上下文"""
        if not retrieved_docs:
            return "未找到相关文档。"
        
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            metadata = doc['metadata']
            chunk = doc['chunk']
            score = doc['score']
            
            context_part = f"""
文档 {i} (相似度: {score:.3f}):
标题: {metadata.get('title', '未知')}
分类: {metadata.get('category', '未知')}
故障类型: {metadata.get('fault_type', '未知')}
严重程度: {metadata.get('severity', '未知')}
内容: {chunk}
"""
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def generate_prompt(self, query: str, context: str, retrieved_docs: List[Dict] = None) -> str:
        """生成智能提示词"""
        # 检查检索到的文档是否与新能源汽车相关
        is_ev_related = self._is_query_ev_related(query, retrieved_docs)
        
        if is_ev_related and context.strip():
            # 如果问题与新能源汽车相关且有相关文档，使用专业诊断模式
            prompt = f"""你是一位专业的新能源汽车故障诊断专家，请根据以下相关文档内容，为用户提供准确的故障诊断建议。

用户问题: {query}

相关文档内容:
{context}

请基于以上文档内容，为用户提供详细的故障诊断分析，包括：
1. 可能的故障原因分析
2. 具体的诊断步骤和方法
3. 维修建议和注意事项
4. 预防措施

请用专业、易懂的语言回答，并提供实用的建议。如果文档中没有足够的信息来回答用户的问题，请明确说明并提供一般性的建议。"""
        else:
            # 如果问题与新能源汽车无关或没有相关文档，直接回答用户问题
            if context.strip():
                prompt = f"""请根据以下相关信息回答用户的问题。如果信息不够充分，请基于你的知识提供帮助。

用户问题: {query}

相关信息:
{context}

请直接回答用户的问题，不要强制关联到新能源汽车故障诊断。"""
            else:
                prompt = f"""请直接回答用户的问题，不要强制关联到新能源汽车故障诊断。

用户问题: {query}

请基于你的知识直接回答，如果问题与新能源汽车无关，请按照问题的实际内容来回答。"""
        
        return prompt
    
    def _is_query_ev_related(self, query: str, retrieved_docs: List[Dict] = None) -> bool:
        """判断查询是否与新能源汽车相关"""
        # 新能源汽车核心关键词（更精确的匹配）
        core_ev_keywords = [
            '新能源', '电动车', '电动汽车', '电池', '充电', '电机', '电控', 'BMS', 
            '高压', '绝缘', '续航', '快充', '慢充', '特斯拉', '比亚迪', '蔚来', 
            '小鹏', '理想', '汽车', '车辆'
        ]
        
        # 汽车相关关键词（需要结合上下文判断）
        car_keywords = [
            '故障', '诊断', '维修', '保养', '驾驶', '空调', '制动', '转向', 
            '悬挂', '轮胎', '灯光', '仪表', '音响'
        ]
        
        query_lower = query.lower()
        
        # 检查是否包含核心新能源汽车关键词
        core_keyword_count = 0
        for keyword in core_ev_keywords:
            if keyword in query_lower:
                core_keyword_count += 1
        
        # 如果包含核心关键词，直接认为相关
        if core_keyword_count >= 1:
            return True
        
        # 检查汽车相关关键词（需要更严格的判断）
        car_keyword_count = 0
        for keyword in car_keywords:
            if keyword in query_lower:
                car_keyword_count += 1
        
        # 如果只包含汽车相关关键词，需要结合检索结果判断
        if car_keyword_count >= 1:
            # 检查检索到的文档是否与新能源汽车相关
            if retrieved_docs:
                ev_relevance_count = 0
                high_similarity_count = 0
                
                for doc in retrieved_docs:
                    doc_content = doc.get('chunk', '').lower()
                    doc_score = doc.get('score', 0)
                    
                    # 检查文档内容是否包含新能源汽车关键词
                    for keyword in core_ev_keywords:
                        if keyword in doc_content:
                            ev_relevance_count += 1
                            break
                    
                    # 检查相似度分数
                    if doc_score > 0.7:  # 高相似度阈值
                        high_similarity_count += 1
                
                # 如果检索到的文档相似度都很低，且新能源汽车相关文档很少，则认为不相关
                if high_similarity_count == 0 and ev_relevance_count < len(retrieved_docs) * 0.3:
                    return False
                
                # 如果超过一半的检索文档与新能源汽车相关，则认为查询相关
                if ev_relevance_count > len(retrieved_docs) * 0.5:
                    return True
                
                # 如果检索文档相似度较高，且包含新能源汽车内容，认为相关
                if high_similarity_count > 0 and ev_relevance_count > 0:
                    return True
            
            # 如果没有检索到文档或文档不相关，则不认为是新能源汽车相关
            return False
        
        # 如果查询中不包含任何汽车相关关键词，认为不相关
        return False
    
    def smart_answer_question(self, 
                             query: str, 
                             image_path: Optional[str] = None,
                             top_k: int = 5) -> Dict[str, Any]:
        """
        智能问答方法 - 根据内容类型进行不同的处理
        
        Args:
            query: 用户问题
            image_path: 可选图片路径
            top_k: 检索文档数量
            
        Returns:
            包含答案和相关信息的字典
        """
        logger.info(f"开始智能处理用户问题: {query}")
        
        # 如果有图片，先进行图片内容分析
        if image_path and os.path.exists(image_path):
            return self._process_with_image(query, image_path, top_k)
        else:
            return self._process_text_only(query, top_k)
    
    def _process_with_image(self, query: str, image_path: str, top_k: int) -> Dict[str, Any]:
        """处理带图片的问题"""
        logger.info("开始处理图片内容...")
        
        # 首先分析图片内容
        image_analysis_prompt = """请详细分析这张图片的内容，特别关注：
1. 图片中是否包含汽车、车辆相关的内容
2. 是否有故障指示灯、警告信息
3. 是否有汽车部件（如轮胎、电池、仪表盘等）
4. 图片的整体内容和场景

请简洁地描述图片内容，并判断是否与新能源汽车故障相关。"""
        
        try:
            image_description = self.llm.generate_response(image_analysis_prompt, image_path)
            logger.info(f"图片分析结果: {image_description[:100]}...")
            
            # 判断图片是否与新能源汽车相关
            ev_keywords = ["汽车", "车辆", "电池", "充电", "故障", "仪表盘", "轮胎", "发动机", "电机", "新能源", "电动车", "混动", "警告", "指示灯", "故障码"]
            is_ev_related = any(keyword in image_description for keyword in ev_keywords)
            
            if not is_ev_related:
                # 图片不相关，直接告知用户
                result = {
                    'query': query,
                    'answer': f"我没有在这张图片中找到新能源汽车相关的内容。\n\n图片内容分析：{image_description}\n\n如果您有新能源汽车故障相关的问题，请上传相关的故障图片或直接描述问题。",
                    'retrieved_docs': [],
                    'context': "",
                    'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
                    'has_image': True,
                    'image_description': image_description,
                    'is_ev_related': False
                }
                logger.info("图片内容与新能源汽车无关，直接返回分析结果")
                return result
            
            # 图片相关，进行故障诊断
            logger.info("图片内容与新能源汽车相关，开始故障诊断")
            
            # 检索相关文档
            retrieved_docs = self.retrieve_relevant_documents(query, top_k)
            
            # 如果检索到相关文档，结合LLM生成专业回答
            if retrieved_docs:
                context = self.format_context(retrieved_docs)
                diagnosis_prompt = f"""作为新能源汽车故障诊断专家，请基于图片内容和相关技术文档，为用户提供专业的故障诊断建议。

用户问题: {query}

图片内容分析: {image_description}

相关技术文档:
{context}

请提供简洁、专业的诊断建议，包括：
1. 图片中识别到的关键问题
2. 可能的故障原因
3. 建议的处理方法

请避免冗余内容，直接给出实用的建议。"""
                
                answer = self.llm.generate_response(diagnosis_prompt, image_path)
            else:
                # 没有检索到相关文档，基于图片分析给出一般性建议
                general_prompt = f"""基于图片内容分析，为用户提供一般性的故障诊断建议。

用户问题: {query}
图片内容分析: {image_description}

请提供简洁的诊断建议，如果无法确定具体故障，请建议用户寻求专业维修服务。"""
                
                answer = self.llm.generate_response(general_prompt, image_path)
            
            result = {
                'query': query,
                'answer': answer,
                'retrieved_docs': retrieved_docs,
                'context': context if retrieved_docs else "",
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
                'has_image': True,
                'image_description': image_description,
                'is_ev_related': True
            }
            
        except Exception as e:
            logger.error(f"图片处理失败: {e}")
            result = {
                'query': query,
                'answer': "抱歉，图片处理失败。请重新上传图片或直接描述问题。",
                'retrieved_docs': [],
                'context': "",
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
                'has_image': True,
                'image_description': "",
                'is_ev_related': False
            }
        
        logger.info("图片问题处理完成")
        return result
    
    def _process_text_only(self, query: str, top_k: int) -> Dict[str, Any]:
        """处理纯文本问题"""
        logger.info("处理纯文本问题")
        
        # 首先检查问题是否与新能源汽车相关
        is_ev_related = self._is_query_ev_related_simple(query)
        
        if not is_ev_related:
            # 非汽车相关问题，进行日常对话
            logger.info("检测到非汽车相关问题，进行日常对话")
            return self._handle_small_talk(query)
        
        # 汽车相关问题，检索相关文档
        retrieved_docs = self.retrieve_relevant_documents(query, top_k)
        
        if retrieved_docs:
            # 有相关文档，使用相似度最高的内容
            context = self.format_context(retrieved_docs[:1])  # 只使用最相关的文档
            prompt = f"""作为新能源汽车故障诊断专家，请基于相关技术文档为用户提供专业的诊断建议。

用户问题: {query}

相关技术文档:
{context}

请提供简洁、专业的诊断建议，直接回答用户问题，避免冗余内容。"""
            
            answer = self.llm.generate_response(prompt)
        else:
            # 没有相关文档，给出一般性建议
            answer = f"抱歉，我没有找到与您的问题相关的技术文档。\n\n问题：{query}\n\n建议您：\n1. 提供更详细的问题描述\n2. 上传相关的故障图片\n3. 联系专业的新能源汽车维修服务"
        
        result = {
            'query': query,
            'answer': answer,
            'retrieved_docs': retrieved_docs,
            'context': context if retrieved_docs else "",
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'has_image': False,
            'image_description': "",
            'is_ev_related': True
        }
        
        logger.info("纯文本问题处理完成")
        return result
        
    def _is_query_ev_related_simple(self, query: str) -> bool:
        """简单的问题相关性检测"""
        # 新能源汽车相关关键词
        ev_keywords = [
            "汽车", "车辆", "电池", "充电", "故障", "仪表盘", "轮胎", "发动机", "电机", 
            "新能源", "电动车", "混动", "警告", "指示灯", "故障码", "维修", "保养",
            "理想", "蔚来", "小鹏", "比亚迪", "特斯拉", "宝马", "奔驰", "奥迪",
            "动力", "电控", "CAN", "DC-DC", "BMS", "OBC", "PTC", "压缩机",
            "空调", "制动", "转向", "悬挂", "传动", "变速器", "差速器",
            "高压", "低压", "绝缘", "漏电", "短路", "过流", "过压", "欠压",
            "温度", "冷却", "加热", "保温", "散热", "风扇", "水泵",
            "传感器", "控制器", "执行器", "继电器", "保险丝", "线束",
            "诊断", "检测", "测试", "调试", "标定", "匹配", "学习"
        ]
        
        # 日常对话关键词
        small_talk_keywords = [
            "你好", "您好", "早上好", "下午好", "晚上好", "再见", "拜拜",
            "谢谢", "不客气", "没关系", "对不起", "抱歉", "不好意思",
            "天气", "今天", "明天", "昨天", "时间", "日期", "星期",
            "吃饭", "睡觉", "工作", "学习", "休息", "娱乐", "运动",
            "电影", "音乐", "游戏", "旅游", "购物", "美食", "健康",
            "家庭", "朋友", "同事", "同学", "老师", "医生", "警察",
            "新闻", "政治", "经济", "文化", "历史", "地理", "科学"
        ]
        
        query_lower = query.lower()
        
        # 检查是否包含日常对话关键词
        if any(keyword in query_lower for keyword in small_talk_keywords):
            return False
        
        # 检查是否包含新能源汽车关键词
        return any(keyword in query_lower for keyword in ev_keywords)
    
    def _handle_small_talk(self, query: str) -> Dict[str, Any]:
        """处理日常对话"""
        logger.info("处理日常对话")
        
        # 简单的日常对话回复
        greetings = ["你好", "您好", "早上好", "下午好", "晚上好"]
        farewells = ["再见", "拜拜", "再见", "拜拜"]
        
        query_lower = query.lower()
        
        if any(greeting in query_lower for greeting in greetings):
            answer = "您好！我是新能源汽车故障诊断助手。如果您有关于新能源汽车的故障问题，我很乐意为您提供帮助。"
        elif any(farewell in query_lower for farewell in farewells):
            answer = "再见！如果以后有新能源汽车故障问题，随时可以找我帮忙。"
        elif "谢谢" in query_lower or "感谢" in query_lower:
            answer = "不客气！很高兴能帮助您。如果还有其他新能源汽车相关的问题，随时可以咨询我。"
        else:
            answer = f"您好！我是专门处理新能源汽车故障诊断的AI助手。\n\n您的问题：{query}\n\n如果您有关于新能源汽车的故障、维修、保养等问题，我很乐意为您提供专业的诊断建议。"
        
        result = {
            'query': query,
            'answer': answer,
            'retrieved_docs': [],
            'context': "",
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'has_image': False,
            'image_description': "",
            'is_ev_related': False
        }
        
        logger.info("日常对话处理完成")
        return result
    
    def _generate_multimodal_prompt(self, query: str, context: str, retrieved_docs: List[Dict], image_path: str) -> str:
        """生成多模态提示词"""
        
        # 检查是否是图片内容识别问题
        image_description_keywords = ["图片内容", "图片是什么", "图片显示", "图片中", "这张图片", "图片描述", "图片里", "这个图片"]
        is_image_description_query = any(keyword in query for keyword in image_description_keywords)
        
        if is_image_description_query:
            # 专门的图片内容识别模式
            prompt = f"""请详细描述这张图片的内容。请包括：

1. 图片中显示的所有文字内容（如果有的话）
2. 图片中的物体、场景、人物等
3. 图片的整体布局和构图
4. 图片的颜色、风格等视觉特征
5. 图片可能表达的含义或信息

请用清晰、详细的语言描述图片内容，不要添加与图片无关的信息。"""
        else:
            # 检查查询和图片是否与新能源汽车相关
            is_ev_related = self._is_query_ev_related(query, retrieved_docs)
            
            if is_ev_related and context.strip():
                # 新能源汽车相关，使用专业诊断模式
                prompt = f"""你是一位专业的新能源汽车故障诊断专家。请分析用户提供的图片和问题，结合相关文档内容，为用户提供准确的故障诊断建议。

用户问题: {query}

相关文档内容:
{context}

请基于图片内容和以上文档，为用户提供详细的故障诊断分析，包括：
1. 图片中显示的问题分析
2. 可能的故障原因分析
3. 具体的诊断步骤和方法
4. 维修建议和注意事项
5. 预防措施

请用专业、易懂的语言回答，并提供实用的建议。"""
            else:
                # 非新能源汽车相关，直接回答用户问题
                if context.strip():
                    prompt = f"""请分析用户提供的图片和问题，结合相关信息回答。如果信息不够充分，请基于你的知识提供帮助。

用户问题: {query}

相关信息:
{context}

请直接回答用户的问题，不要强制关联到新能源汽车故障诊断。如果图片内容与新能源汽车无关，请按照图片的实际内容来回答。"""
                else:
                    prompt = f"""请分析用户提供的图片和问题，直接回答用户的问题。

用户问题: {query}

请基于图片内容和你的知识直接回答。如果问题与新能源汽车无关，请按照问题的实际内容来回答，不要强制关联到汽车故障诊断。"""
        
        return prompt
    
    def batch_answer_questions(self, questions: List[str]) -> List[Dict[str, Any]]:
        """批量回答问题"""
        results = []
        for i, question in enumerate(questions, 1):
            logger.info(f"处理第 {i}/{len(questions)} 个问题")
            result = self.answer_question(question)
            results.append(result)
        return results
    
    def get_system_info(self) -> Dict[str, Any]:
        """获取系统信息"""
        info = {
            'vector_db_path': self.vector_db_path,
            'qwen_model_path': self.qwen_model_path,
            'device': self.device,
            'vector_db_loaded': self.retriever is not None,
            'llm_loaded': self.llm is not None
        }
        
        if self.retriever:
            info.update({
                'total_chunks': len(self.retriever.chunks),
                'vector_dimension': self.retriever.index.d,
                'model_name': self.retriever.config['model_name']
            })
        
        return info

def main():
    """主函数 - 测试RAG系统"""
    logger.info("开始测试新能源汽车故障诊断RAG系统...")
    
    # 检查必要文件
    if not os.path.exists("vector_db/config.json"):
        logger.error("向量数据库不存在，请先运行 vector_db_builder.py")
        return
    
    if not os.path.exists("data/new_energy_vehicle_faults.json"):
        logger.error("数据文件不存在，请先运行 data_collector.py")
        return
    
    # 初始化RAG系统
    try:
        rag_system = NewEnergyVehicleRAGSystem()
        logger.info("RAG系统初始化成功")
    except Exception as e:
        logger.error(f"RAG系统初始化失败: {e}")
        return
    
    # 显示系统信息
    system_info = rag_system.get_system_info()
    logger.info(f"系统信息: {json.dumps(system_info, ensure_ascii=False, indent=2)}")
    
    # 测试问题
    test_questions = [
        "我的新能源汽车电池显示故障，可能是什么原因？",
        "充电时出现异常，应该怎么检查？",
        "电机异响是什么原因？",
        "空调不制冷怎么办？"
    ]
    
    logger.info("开始测试问答...")
    
    for i, question in enumerate(test_questions, 1):
        logger.info(f"\n=== 测试问题 {i} ===")
        logger.info(f"问题: {question}")
        
        result = rag_system.answer_question(question)
        
        logger.info(f"答案: {result['answer'][:200]}...")
        logger.info(f"检索到 {len(result['retrieved_docs'])} 个相关文档")
    
    logger.info("\nRAG系统测试完成！")

if __name__ == "__main__":
    main()
