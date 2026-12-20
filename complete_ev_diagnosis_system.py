"""
完整的新能源汽车故障诊断系统
集成Qwen多模态LLM、增强BGE-RAG、全面数据集
提供完整的故障诊断、外观检查、维修建议功能
"""

import os
import json
import streamlit as st
import pandas as pd
from PIL import Image
import numpy as np
from typing import List, Dict, Any, Optional, Union
import logging
from datetime import datetime
import traceback

# 导入自定义模块
from qwen_multimodal import QwenMultimodalLLM
from enhanced_bge_rag import EnhancedBGEMultimodalRAG, Document
from unified_dataset_builder import UnifiedEVDatasetBuilder

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CompleteEVFaultDiagnosisSystem:
    """完整的新能源汽车故障诊断系统"""
    
    def __init__(self, 
                 model_dir: str = "models",
                 data_dir: str = "ev_data",
                 use_local_qwen: bool = True,
                 qwen_api_key: str = None):
        """
        初始化完整系统
        
        Args:
            model_dir: 模型保存目录
            data_dir: 数据保存目录
            use_local_qwen: 是否使用本地Qwen模型
            qwen_api_key: Qwen API密钥
        """
        self.model_dir = model_dir
        self.data_dir = data_dir
        self.use_local_qwen = use_local_qwen
        self.qwen_api_key = qwen_api_key
        
        # 创建目录
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(data_dir, exist_ok=True)
        
        # 初始化组件
        self.qwen_llm = None
        self.rag_system = None
        self.dataset_builder = None
        
        # 系统状态
        self.is_initialized = False
        self.initialization_error = None
        
        # 初始化系统
        self._initialize_system()
    
    def _initialize_system(self):
        """初始化系统组件"""
        try:
            logger.info("开始初始化完整系统...")
            
            # 1. 初始化Qwen多模态LLM
            logger.info("初始化Qwen多模态LLM...")
            self.qwen_llm = QwenMultimodalLLM(
                model_name="Qwen/Qwen2-VL-2B-Instruct",
                use_local=self.use_local_qwen,
                api_config={"api_key": self.qwen_api_key} if self.qwen_api_key else None
            )
            
            # 2. 初始化增强BGE-RAG系统
            logger.info("初始化增强BGE-RAG系统...")
            self.rag_system = EnhancedBGEMultimodalRAG(
                faiss_index_path=os.path.join(self.model_dir, "faiss_index.bin"),
                documents_path=os.path.join(self.model_dir, "documents.json")
            )
            
            # 3. 初始化统一数据集构建器
            logger.info("初始化统一数据集构建器...")
            self.dataset_builder = UnifiedEVDatasetBuilder(
                data_dir=self.data_dir
            )
            
            # 4. 构建知识库
            self._build_knowledge_base()
            
            self.is_initialized = True
            logger.info("系统初始化完成")
            
        except Exception as e:
            self.initialization_error = str(e)
            logger.error(f"系统初始化失败: {e}")
            logger.error(traceback.format_exc())
    
    def _build_knowledge_base(self):
        """构建知识库"""
        try:
            logger.info("构建知识库...")
            
            # 检查是否已有统一数据集
            unified_data_path = os.path.join(self.data_dir, "unified_fault_cases.json")
            
            # 构建统一数据集
            if not os.path.exists(unified_data_path):
                logger.info("构建统一数据集...")
                fault_cases = self.dataset_builder.generate_unified_dataset(num_cases=5000)
                qa_pairs = self.dataset_builder.create_qa_pairs(fault_cases)
                self.dataset_builder.save_unified_dataset(fault_cases, qa_pairs)
            
            # 加载数据到RAG系统
            self._load_data_to_rag()
            
            logger.info("知识库构建完成")
            
        except Exception as e:
            logger.error(f"知识库构建失败: {e}")
            raise
    
    def _load_data_to_rag(self):
        """加载数据到RAG系统"""
        try:
            logger.info("加载数据到RAG系统...")
            
            documents = []
            
            # 加载统一故障数据
            unified_data_path = os.path.join(self.data_dir, "unified_fault_cases.json")
            if os.path.exists(unified_data_path):
                with open(unified_data_path, 'r', encoding='utf-8') as f:
                    fault_cases = json.load(f)
                
                for case in fault_cases:
                    content = f"""
故障ID：{case['fault_id']}
故障码：{case['fault_code']}
故障名称：{case['fault_name']}
故障分类：{case['category']}-{case['subcategory']}
故障位置：{case['location']}
车辆信息：{case['vehicle_info']['brand']} {case['vehicle_info']['model']} ({case['vehicle_info']['year']})
故障症状：{', '.join(case['symptoms'])}
可能原因：{', '.join(case['causes'])}
解决方案：{', '.join(case['solutions'])}
诊断步骤：{', '.join(case['diagnostic_steps'])}
预防建议：{', '.join(case['prevention_tips'])}
严重程度：{case['severity']}
紧急程度：{case['urgency']}
维修时间：{case['repair_time']}
成本等级：{case['cost_level']}
安全影响：{case['safety_impact']}
故障类型：{case['fault_type']}
"""
                    
                    # 添加视觉指标（如果有）
                    if case.get('visual_indicators'):
                        content += f"视觉指标：{', '.join(case['visual_indicators'])}\n"
                    
                    # 添加检查方法（如果有）
                    if case.get('inspection_methods'):
                        content += f"检查方法：{', '.join(case['inspection_methods'])}\n"
                    
                    # 添加测量数据（如果有）
                    if case.get('measurement_data'):
                        content += f"测量数据：{json.dumps(case['measurement_data'], ensure_ascii=False)}\n"
                    
                    doc = Document(
                        content=content.strip(),
                        metadata={
                            "fault_id": case['fault_id'],
                            "fault_code": case['fault_code'],
                            "fault_name": case['fault_name'],
                            "category": case['category'],
                            "subcategory": case['subcategory'],
                            "location": case['location'],
                            "brand": case['vehicle_info']['brand'],
                            "model": case['vehicle_info']['model'],
                            "year": case['vehicle_info']['year'],
                            "severity": case['severity'],
                            "urgency": case['urgency'],
                            "fault_type": case['fault_type']
                        }
                    )
                    documents.append(doc)
            
            # 添加到RAG系统
            if documents:
                self.rag_system.add_documents(documents)
                logger.info(f"成功加载 {len(documents)} 个文档到RAG系统")
            
        except Exception as e:
            logger.error(f"数据加载失败: {e}")
            raise
    
    def diagnose_fault(self, 
                      question: str, 
                      image: Optional[Image.Image] = None,
                      use_hybrid_retrieval: bool = True,
                      top_k: int = 5) -> Dict[str, Any]:
        """
        故障诊断主函数
        
        Args:
            question: 用户问题
            image: 图像输入
            use_hybrid_retrieval: 是否使用混合检索
            top_k: 检索文档数量
            
        Returns:
            诊断结果
        """
        try:
            if not self.is_initialized:
                return {
                    "error": "系统未初始化",
                    "details": self.initialization_error
                }
            
            logger.info(f"开始故障诊断: {question}")
            
            # 检索相关文档
            if use_hybrid_retrieval:
                relevant_docs = self.rag_system.hybrid_retrieve(
                    question, image, top_k=top_k
                )
            else:
                relevant_docs = self.rag_system.retrieve_documents(
                    question, image, top_k=top_k
                )
            
            # 构建上下文
            context = "\n\n".join([doc['content'] for doc in relevant_docs])
            
            # 构建诊断提示词
            diagnosis_prompt = f"""
你是一位专业的新能源汽车故障诊断专家。请基于以下检索到的故障信息，为用户提供准确的诊断建议。

检索到的相关信息：
{context}

用户问题：{question}

请按照以下格式回答：
1. 故障分析：基于症状分析可能的故障原因
2. 诊断建议：推荐具体的检查步骤
3. 解决方案：提供可行的维修方案
4. 注意事项：提醒安全注意事项
5. 建议：是否需要专业维修

请用专业但易懂的语言回答，避免过于技术化的术语。
"""
            
            # 调用Qwen生成诊断结果
            diagnosis_result = self.qwen_llm.generate_response(
                diagnosis_prompt, image
            )
            
            return {
                'question': question,
                'diagnosis': diagnosis_result,
                'relevant_docs': relevant_docs,
                'context': context,
                'has_image': bool(image),
                'timestamp': datetime.now().isoformat(),
                'system_info': self.get_system_info()
            }
            
        except Exception as e:
            logger.error(f"故障诊断失败: {e}")
            return {
                "error": "诊断失败",
                "details": str(e)
            }
    
    def get_system_info(self) -> Dict[str, Any]:
        """获取系统信息"""
        try:
            rag_stats = self.rag_system.get_stats() if self.rag_system else {}
            
            return {
                "initialization_status": self.is_initialized,
                "initialization_error": self.initialization_error,
                "qwen_model_status": "已加载" if self.qwen_llm else "未加载",
                "rag_system_stats": rag_stats,
                "data_directory": self.data_dir,
                "model_directory": self.model_dir
            }
        except Exception as e:
            return {
                "error": str(e)
            }
    
    def batch_diagnose(self, questions: List[str]) -> List[Dict[str, Any]]:
        """批量诊断"""
        results = []
        for question in questions:
            result = self.diagnose_fault(question)
            results.append(result)
        return results

# Streamlit Web界面
def create_complete_web_interface():
    """创建完整的Web界面"""
    st.set_page_config(
        page_title="新能源汽车故障诊断系统",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🚗 新能源汽车故障诊断智能问答系统")
    st.markdown("基于Qwen多模态LLM与增强BGE-RAG的完整故障诊断平台")
    
    # 侧边栏
    with st.sidebar:
        st.header("系统配置")
        
        # API密钥配置
        qwen_api_key = st.text_input(
            "Qwen API密钥（可选）", 
            type="password",
            help="如果使用API模式，请输入API密钥"
        )
        
        # 检索参数
        st.subheader("检索参数")
        top_k = st.slider("检索文档数量", 1, 20, 5)
        use_hybrid = st.checkbox("使用混合检索", value=True)
        
        # 系统状态
        st.subheader("系统状态")
        if 'diagnosis_system' in st.session_state:
            system_info = st.session_state.diagnosis_system.get_system_info()
            if system_info.get("initialization_status"):
                st.success("✅ 系统已初始化")
                st.info(f"📊 文档数量: {system_info.get('rag_system_stats', {}).get('total_documents', 0)}")
            else:
                st.error("❌ 系统初始化失败")
                st.error(system_info.get("initialization_error", "未知错误"))
        else:
            st.warning("⚠️ 系统未初始化")
        
        # 初始化按钮
        if st.button("初始化系统", type="primary"):
            with st.spinner("正在初始化系统..."):
                try:
                    st.session_state.diagnosis_system = CompleteEVFaultDiagnosisSystem(
                        qwen_api_key=qwen_api_key
                    )
                    st.success("系统初始化成功！")
                    st.rerun()
                except Exception as e:
                    st.error(f"初始化失败: {e}")
    
    # 主界面
    if 'diagnosis_system' not in st.session_state:
        st.warning("请先在侧边栏初始化系统")
        return
    
    diagnosis_system = st.session_state.diagnosis_system
    
    # 创建标签页
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔍 故障诊断", 
        "📊 数据分析", 
        "📚 知识库", 
        "🛠️ 系统管理", 
        "📖 使用说明"
    ])
    
    with tab1:
        st.header("故障诊断")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # 问题输入
            question = st.text_area(
                "请输入您的问题",
                placeholder="例如：我的特斯拉Model 3无法启动，仪表盘显示电池故障，这是什么原因？",
                height=100
            )
            
            # 图像上传
            uploaded_image = st.file_uploader(
                "上传故障相关图片（可选）",
                type=['png', 'jpg', 'jpeg'],
                help="可以上传仪表盘显示、故障部位照片等"
            )
            
            # 诊断按钮
            if st.button("开始诊断", type="primary"):
                if question:
                    with st.spinner("正在分析诊断..."):
                        try:
                            # 处理图像
                            image = None
                            if uploaded_image:
                                image = Image.open(uploaded_image)
                            
                            # 执行诊断
                            result = diagnosis_system.diagnose_fault(
                                question, 
                                image, 
                                use_hybrid_retrieval=use_hybrid,
                                top_k=top_k
                            )
                            
                            if "error" in result:
                                st.error(f"诊断失败: {result['error']}")
                                if "details" in result:
                                    st.error(f"详细信息: {result['details']}")
                            else:
                                # 显示诊断结果
                                st.success("诊断完成！")
                                
                                st.subheader("诊断结果")
                                st.markdown(result['diagnosis'])
                                
                                # 显示相关文档
                                if result['relevant_docs']:
                                    st.subheader("相关文档")
                                    for i, doc in enumerate(result['relevant_docs']):
                                        with st.expander(f"文档 {i+1} (相似度: {doc['similarity']:.3f})"):
                                            st.markdown(doc['content'][:500] + "...")
                                            st.json(doc['metadata'])
                                
                                # 显示系统信息
                                st.subheader("诊断信息")
                                st.json({
                                    "问题": result['question'],
                                    "是否有图像": result['has_image'],
                                    "检索文档数": len(result['relevant_docs']),
                                    "诊断时间": result['timestamp']
                                })
                        except Exception as e:
                            st.error(f"诊断异常: {e}")
                else:
                    st.warning("请输入问题后再进行诊断")
        
        with col2:
            st.subheader("诊断历史")
            st.info("诊断历史记录将显示在这里")
            
            # 示例问题
            st.subheader("示例问题")
            example_questions = [
                "电池故障导致无法启动",
                "电机异响是什么原因",
                "充电异常如何处理",
                "车身划痕如何修复",
                "BMS故障诊断方法"
            ]
            
            for i, example in enumerate(example_questions):
                if st.button(f"示例 {i+1}: {example}", key=f"example_{i}"):
                    st.session_state.example_question = example
                    st.rerun()
    
    with tab2:
        st.header("数据分析")
        
        # 系统统计信息
        system_info = diagnosis_system.get_system_info()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "总文档数", 
                system_info.get('rag_system_stats', {}).get('total_documents', 0)
            )
        
        with col2:
            st.metric(
                "FAISS索引大小", 
                system_info.get('rag_system_stats', {}).get('faiss_index_size', 0)
            )
        
        with col3:
            st.metric(
                "系统状态", 
                "正常" if system_info.get('initialization_status') else "异常"
            )
        
        # 数据分布图表
        st.subheader("数据分布")
        
        # 这里可以添加更多数据可视化
        st.info("数据可视化功能开发中...")
    
    with tab3:
        st.header("知识库管理")
        
        st.subheader("知识库统计")
        system_info = diagnosis_system.get_system_info()
        rag_stats = system_info.get('rag_system_stats', {})
        
        st.json(rag_stats)
        
        st.subheader("知识库操作")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("重新构建知识库"):
                with st.spinner("重新构建知识库..."):
                    try:
                        diagnosis_system._build_knowledge_base()
                        st.success("知识库重建完成！")
                        st.rerun()
                    except Exception as e:
                        st.error(f"知识库重建失败: {e}")
        
        with col2:
            if st.button("刷新系统状态"):
                st.rerun()
    
    with tab4:
        st.header("系统管理")
        
        st.subheader("系统信息")
        system_info = diagnosis_system.get_system_info()
        st.json(system_info)
        
        st.subheader("日志信息")
        st.info("日志功能开发中...")
        
        st.subheader("数据管理")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("清理临时文件"):
                st.info("临时文件清理功能开发中...")
        
        with col2:
            if st.button("导出诊断报告"):
                st.info("报告导出功能开发中...")
    
    with tab5:
        st.header("使用说明")
        
        st.markdown("""
        ## 系统使用指南
        
        ### 1. 系统初始化
        - 首次使用需要点击"初始化系统"按钮
        - 系统会自动下载和配置必要的模型
        - 初始化过程可能需要几分钟时间
        
        ### 2. 故障诊断
        - 在"故障诊断"标签页输入问题
        - 可以上传相关图片辅助诊断
        - 系统会提供详细的诊断建议
        
        ### 3. 检索参数
        - 调整检索文档数量以获得更多或更精确的结果
        - 使用混合检索可以获得更好的检索效果
        
        ### 4. 支持的问题类型
        - 故障现象询问
        - 故障码查询
        - 维修方案咨询
        - 外观检查指导
        - 预防措施建议
        
        ### 5. 注意事项
        - 系统诊断结果仅供参考
        - 复杂故障建议联系专业维修人员
        - 定期更新知识库以获得最新信息
        """)

def main():
    """主函数"""
    create_complete_web_interface()

if __name__ == "__main__":
    main()
