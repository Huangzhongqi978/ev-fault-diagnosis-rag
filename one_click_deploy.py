"""
一键部署和运行脚本
自动安装依赖、下载模型、构建数据集、启动系统
"""

import os
import sys
import subprocess
import json
import time
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OneClickDeployer:
    """一键部署器"""
    
    def __init__(self):
        self.project_root = os.getcwd()
        self.requirements_file = "requirements.txt"
        self.deployment_log = []
        
    def log_step(self, step: str, status: str, details: str = ""):
        """记录部署步骤"""
        log_entry = {
            "step": step,
            "status": status,
            "details": details,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        self.deployment_log.append(log_entry)
        
        if status == "success":
            logger.info(f"✅ {step}: {details}")
        elif status == "error":
            logger.error(f"❌ {step}: {details}")
        elif status == "warning":
            logger.warning(f"⚠️ {step}: {details}")
        else:
            logger.info(f"ℹ️ {step}: {details}")
    
    def check_python_version(self) -> bool:
        """检查Python版本"""
        try:
            version = sys.version_info
            if version.major == 3 and version.minor >= 8:
                self.log_step("Python版本检查", "success", f"Python {version.major}.{version.minor}.{version.micro}")
                return True
            else:
                self.log_step("Python版本检查", "error", f"需要Python 3.8+，当前版本: {version.major}.{version.minor}")
                return False
        except Exception as e:
            self.log_step("Python版本检查", "error", str(e))
            return False
    
    def install_dependencies(self) -> bool:
        """安装依赖包"""
        try:
            self.log_step("安装依赖包", "info", "开始安装...")
            
            # 升级pip
            subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], 
                         check=True, capture_output=True)
            
            # 安装requirements.txt中的包
            if os.path.exists(self.requirements_file):
                subprocess.run([sys.executable, "-m", "pip", "install", "-r", self.requirements_file], 
                             check=True, capture_output=True)
                self.log_step("安装依赖包", "success", "所有依赖包安装完成")
                return True
            else:
                self.log_step("安装依赖包", "error", f"未找到 {self.requirements_file}")
                return False
                
        except subprocess.CalledProcessError as e:
            self.log_step("安装依赖包", "error", f"安装失败: {e.stderr.decode()}")
            return False
        except Exception as e:
            self.log_step("安装依赖包", "error", str(e))
            return False
    
    def create_directories(self) -> bool:
        """创建必要目录"""
        try:
            directories = [
                "models",
                "ev_data",
                "ev_data/comprehensive",
                "ev_data/appearance", 
                "ev_data/external",
                "logs",
                "temp_images",
                "data/raw",
                "data/processed"
            ]
            
            for directory in directories:
                os.makedirs(directory, exist_ok=True)
            
            self.log_step("创建目录", "success", f"创建了 {len(directories)} 个目录")
            return True
            
        except Exception as e:
            self.log_step("创建目录", "error", str(e))
            return False
    
    def download_models(self) -> bool:
        """下载预训练模型"""
        try:
            self.log_step("下载模型", "info", "开始下载预训练模型...")
            
            # 下载BGE模型
            try:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer("BAAI/bge-large-zh-v1.5")
                self.log_step("下载BGE模型", "success", "BGE模型下载完成")
            except Exception as e:
                self.log_step("下载BGE模型", "error", str(e))
                return False
            
            # 下载CLIP模型
            try:
                clip_model = SentenceTransformer("clip-ViT-B-32")
                self.log_step("下载CLIP模型", "success", "CLIP模型下载完成")
            except Exception as e:
                self.log_step("下载CLIP模型", "error", str(e))
                return False
            
            # 下载Qwen模型（如果使用本地模式）
            try:
                from transformers import Qwen2VLProcessor, Qwen2VLForConditionalGeneration
                processor = Qwen2VLProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct", trust_remote_code=True)
                self.log_step("下载Qwen模型", "success", "Qwen模型下载完成")
            except Exception as e:
                self.log_step("下载Qwen模型", "warning", f"Qwen模型下载失败: {e}")
            
            return True
            
        except Exception as e:
            self.log_step("下载模型", "error", str(e))
            return False
    
    def build_datasets(self) -> bool:
        """构建数据集"""
        try:
            self.log_step("构建数据集", "info", "开始构建数据集...")
            
            # 构建统一数据集
            try:
                from unified_dataset_builder import UnifiedEVDatasetBuilder
                builder = UnifiedEVDatasetBuilder("ev_data")
                fault_cases = builder.generate_unified_dataset(num_cases=5000)
                qa_pairs = builder.create_qa_pairs(fault_cases)
                builder.save_unified_dataset(fault_cases, qa_pairs)
                self.log_step("构建统一数据集", "success", f"生成了 {len(fault_cases)} 个故障案例")
            except Exception as e:
                self.log_step("构建统一数据集", "error", str(e))
                return False
            
            return True
            
        except Exception as e:
            self.log_step("构建数据集", "error", str(e))
            return False
    
    def test_system(self) -> bool:
        """测试系统"""
        try:
            self.log_step("测试系统", "info", "开始测试系统...")
            
            # 测试Qwen集成
            try:
                from qwen_multimodal import QwenMultimodalLLM
                qwen_llm = QwenMultimodalLLM(use_local=False)  # 使用API模式测试
                response = qwen_llm.generate_response("测试问题")
                self.log_step("测试Qwen", "success", "Qwen模型测试通过")
            except Exception as e:
                self.log_step("测试Qwen", "warning", f"Qwen测试失败: {e}")
            
            # 测试BGE-RAG
            try:
                from enhanced_bge_rag import EnhancedBGEMultimodalRAG
                rag_system = EnhancedBGEMultimodalRAG()
                results = rag_system.retrieve_documents("测试查询", top_k=3)
                self.log_step("测试BGE-RAG", "success", f"BGE-RAG测试通过，检索到 {len(results)} 个结果")
            except Exception as e:
                self.log_step("测试BGE-RAG", "error", str(e))
                return False
            
            return True
            
        except Exception as e:
            self.log_step("测试系统", "error", str(e))
            return False
    
    def create_startup_script(self) -> bool:
        """创建启动脚本"""
        try:
            # Windows批处理文件
            windows_script = """@echo off
echo 启动新能源汽车故障诊断系统...
python -m streamlit run complete_ev_diagnosis_system.py --server.port 8501
pause
"""
            
            with open("start_system.bat", "w", encoding="utf-8") as f:
                f.write(windows_script)
            
            # Linux/Mac shell脚本
            unix_script = """#!/bin/bash
echo "启动新能源汽车故障诊断系统..."
python -m streamlit run complete_ev_diagnosis_system.py --server.port 8501
"""
            
            with open("start_system.sh", "w", encoding="utf-8") as f:
                f.write(unix_script)
            
            # 设置执行权限
            if os.name != 'nt':  # 非Windows系统
                os.chmod("start_system.sh", 0o755)
            
            self.log_step("创建启动脚本", "success", "启动脚本创建完成")
            return True
            
        except Exception as e:
            self.log_step("创建启动脚本", "error", str(e))
            return False
    
    def generate_deployment_report(self) -> str:
        """生成部署报告"""
        report = f"""
# 新能源汽车故障诊断系统部署报告

## 部署概览
- 部署时间: {time.strftime("%Y-%m-%d %H:%M:%S")}
- 部署状态: {'成功' if all(step['status'] == 'success' for step in self.deployment_log) else '部分成功'}
- 总步骤数: {len(self.deployment_log)}

## 部署步骤详情
"""
        
        for i, step in enumerate(self.deployment_log, 1):
            status_icon = "✅" if step['status'] == 'success' else "❌" if step['status'] == 'error' else "⚠️"
            report += f"""
### {i}. {step['step']} {status_icon}
- 状态: {step['status']}
- 时间: {step['timestamp']}
- 详情: {step['details']}
"""
        
        report += """
## 系统信息
- Python版本: """ + f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}" + """
- 操作系统: """ + f"{os.name}" + """
- 项目路径: """ + f"{self.project_root}" + """

## 使用说明
1. 运行 `start_system.bat` (Windows) 或 `start_system.sh` (Linux/Mac) 启动系统
2. 在浏览器中访问 http://localhost:8501
3. 在侧边栏点击"初始化系统"按钮
4. 开始使用故障诊断功能

## 注意事项
- 首次启动可能需要几分钟时间下载模型
- 建议使用GPU加速（如果可用）
- 定期更新数据集以获得最新信息
"""
        
        return report
    
    def save_deployment_report(self):
        """保存部署报告"""
        report = self.generate_deployment_report()
        
        with open("deployment_report.md", "w", encoding="utf-8") as f:
            f.write(report)
        
        logger.info("部署报告已保存: deployment_report.md")
    
    def deploy(self) -> bool:
        """执行完整部署"""
        logger.info("开始一键部署新能源汽车故障诊断系统...")
        
        steps = [
            ("检查Python版本", self.check_python_version),
            ("创建目录", self.create_directories),
            ("安装依赖包", self.install_dependencies),
            ("下载模型", self.download_models),
            ("构建数据集", self.build_datasets),
            ("测试系统", self.test_system),
            ("创建启动脚本", self.create_startup_script)
        ]
        
        success_count = 0
        total_steps = len(steps)
        
        for step_name, step_func in steps:
            try:
                if step_func():
                    success_count += 1
                else:
                    logger.error(f"步骤 '{step_name}' 失败")
            except Exception as e:
                self.log_step(step_name, "error", str(e))
                logger.error(f"步骤 '{step_name}' 异常: {e}")
        
        # 生成部署报告
        self.save_deployment_report()
        
        # 显示部署结果
        logger.info("=" * 60)
        logger.info("部署完成！")
        logger.info("=" * 60)
        logger.info(f"成功步骤: {success_count}/{total_steps}")
        
        if success_count == total_steps:
            logger.info("🎉 系统部署完全成功！")
            logger.info("运行 start_system.bat (Windows) 或 start_system.sh (Linux/Mac) 启动系统")
        else:
            logger.warning("⚠️ 系统部署部分成功，请查看部署报告了解详情")
        
        return success_count == total_steps

def main():
    """主函数"""
    print("=" * 60)
    print("新能源汽车故障诊断系统一键部署")
    print("=" * 60)
    print()
    
    deployer = OneClickDeployer()
    
    # 确认部署
    confirm = input("是否开始部署？(y/n): ")
    if confirm.lower() != 'y':
        print("部署已取消")
        return
    
    # 执行部署
    success = deployer.deploy()
    
    if success:
        print("\n🎉 部署成功！")
        print("请运行以下命令启动系统：")
        if os.name == 'nt':
            print("start_system.bat")
        else:
            print("./start_system.sh")
    else:
        print("\n⚠️ 部署过程中遇到问题，请查看 deployment_report.md 了解详情")

if __name__ == "__main__":
    main()
