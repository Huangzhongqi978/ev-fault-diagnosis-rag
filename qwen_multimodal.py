"""
开源Qwen多模态LLM集成模块
支持Qwen-VL系列模型，包括本地部署和API调用
"""

import os
import json
import torch
import requests
import base64
from PIL import Image
import numpy as np
from typing import List, Dict, Any, Optional, Union
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor
import warnings
warnings.filterwarnings("ignore")

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 尝试导入Qwen2VL相关类，如果失败则使用AutoModel
try:
    from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
    QWEN2VL_AVAILABLE = True
except ImportError:
    QWEN2VL_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("Qwen2VL classes not available, using AutoModel instead")

class QwenMultimodalLLM:
    """开源Qwen多模态LLM集成类"""
    
    def __init__(self, 
                 model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
                 device: str = "auto",
                 use_local: bool = True,
                 api_config: Optional[Dict] = None):
        """
        初始化Qwen多模态LLM
        
        Args:
            model_name: 模型名称
            device: 设备类型 (auto, cpu, cuda)
            use_local: 是否使用本地模型
            api_config: API配置（如果不使用本地模型）
        """
        self.model_name = model_name
        self.device = device
        self.use_local = use_local
        self.api_config = api_config
        
        # 模型组件
        self.model = None
        self.processor = None
        self.tokenizer = None
        
        # 初始化模型
        if use_local:
            self._load_local_model()
        else:
            self._setup_api_config()
    
    def _load_local_model(self):
        """加载本地Qwen模型"""
        try:
            logger.info(f"正在加载本地模型: {self.model_name}")
            
            # 检查设备
            if self.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            logger.info(f"使用设备: {self.device}")
            
            # 设置本地模型路径
            local_model_path = os.path.join("models", "Qwen2-VL-2B-Instruct")
            
            # 检查snapshots目录中的实际模型路径
            snapshots_dir = os.path.join(local_model_path, "snapshots")
            if os.path.exists(snapshots_dir):
                # 获取第一个snapshot目录
                snapshot_dirs = [d for d in os.listdir(snapshots_dir) if os.path.isdir(os.path.join(snapshots_dir, d))]
                if snapshot_dirs:
                    actual_model_path = os.path.join(snapshots_dir, snapshot_dirs[0])
                    logger.info(f"找到模型文件，使用路径: {actual_model_path}")
                    local_model_path = actual_model_path
                else:
                    logger.info("本地模型不存在，开始下载...")
                    self._download_model(local_model_path)
            else:
                logger.info("本地模型不存在，开始下载...")
                self._download_model(local_model_path)
            
            # 加载处理器和模型
            if QWEN2VL_AVAILABLE:
                # 使用Qwen2VL专用类
                self.processor = Qwen2VLProcessor.from_pretrained(
                    local_model_path,
                    trust_remote_code=True
                )
                
                self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                    local_model_path,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device_map=self.device,
                    trust_remote_code=True
                )
            else:
                # 使用AutoModel作为备选
                self.processor = AutoProcessor.from_pretrained(
                    local_model_path,
                    trust_remote_code=True
                )
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    local_model_path,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device_map=self.device,
                    trust_remote_code=True
                )
            
            logger.info("Qwen模型加载成功")
            
        except Exception as e:
            logger.error(f"本地模型加载失败: {e}")
            logger.info("尝试使用API模式...")
            self.use_local = False
            self._setup_api_config()
    
    def _download_model(self, local_path: str):
        """下载Qwen模型到本地"""
        try:
            logger.info("开始下载Qwen模型...")
            
            # 创建目录
            os.makedirs(local_path, exist_ok=True)
            
            # 使用transformers下载模型
            from transformers import Qwen2VLProcessor, Qwen2VLForConditionalGeneration
            
            # 下载处理器
            processor = Qwen2VLProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                cache_dir=local_path
            )
            
            # 下载模型
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                cache_dir=local_path
            )
            
            logger.info(f"模型下载完成，保存到: {local_path}")
            
        except Exception as e:
            logger.error(f"模型下载失败: {e}")
            raise
    
    def _setup_api_config(self):
        """设置API配置"""
        if not self.api_config:
            # 默认API配置
            self.api_config = {
                "base_url": "https://dashscope.aliyuncs.com/api/v1",
                "model": "qwen-vl-plus",
                "api_key": os.getenv("QWEN_API_KEY", "")
            }
        
        logger.info("API模式配置完成")
    
    def encode_image(self, image: Union[str, Image.Image]) -> str:
        """编码图像为base64"""
        try:
            if isinstance(image, str):
                with open(image, "rb") as f:
                    image_data = f.read()
            else:
                # PIL Image
                import io
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG')
                image_data = buffer.getvalue()
            
            return base64.b64encode(image_data).decode('utf-8')
        except Exception as e:
            logger.error(f"图像编码失败: {e}")
            return None
    
    def call_local_model(self, 
                        text: str, 
                        image: Optional[Union[str, Image.Image]] = None,
                        max_length: int = 512,  # 进一步减少生成长度以提高速度
                        temperature: float = 0.3,  # 降低温度以提高生成速度
                        do_sample: bool = False) -> str:  # 关闭采样以提高速度
        """调用本地Qwen模型"""
        try:
            logger.info(f"开始处理请求 - 文本长度: {len(text)}, 是否有图片: {image is not None}")
            
            # 准备输入
            messages = []
            
            if image:
                # 处理图像
                logger.info("开始处理图片...")
                if isinstance(image, str):
                    image_pil = Image.open(image).convert('RGB')
                    logger.info(f"从文件加载图片: {image}")
                else:
                    image_pil = image.convert('RGB')
                    logger.info("从PIL对象加载图片")
                
                logger.info(f"图片尺寸: {image_pil.size}")
                
                # 构建消息
                content = [
                    {"type": "image", "image": image_pil},
                    {"type": "text", "text": text}
                ]
            else:
                content = [{"type": "text", "text": text}]
            
            messages.append({"role": "user", "content": content})
            logger.info("消息构建完成")
            
            # 处理输入
            text_input = self.processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            # 处理输入
            if image:
                # 处理多模态输入（文本+图片）
                processor_output = self.processor(
                    text=[text_input],
                    images=[image_pil],
                    videos=None,
                    padding=True,
                    return_tensors="pt"
                )
                # 安全解包，处理可能的多种返回格式
                if isinstance(processor_output, tuple):
                    if len(processor_output) == 2:
                        image_inputs, video_inputs = processor_output
                    else:
                        # 如果返回更多值，只取前两个
                        image_inputs = processor_output[0]
                        video_inputs = processor_output[1] if len(processor_output) > 1 else None
                else:
                    # 如果返回单个对象
                    image_inputs = processor_output
                    video_inputs = None
            else:
                # 纯文本输入
                image_inputs = self.processor.tokenizer(
                    text_input,
                    padding=True,
                    return_tensors="pt"
                )
                video_inputs = None
            
            # 移动到设备
            if isinstance(image_inputs, dict):
                image_inputs = {k: v.to(self.device) for k, v in image_inputs.items()}
            elif hasattr(image_inputs, 'to'):
                image_inputs = image_inputs.to(self.device)
            
            # 生成回复
            logger.info("开始生成回复...")
            with torch.no_grad():
                # 构建生成参数，只使用兼容的参数
                generation_kwargs = {
                    **image_inputs,
                    "max_new_tokens": max_length,
                    "pad_token_id": self.processor.tokenizer.eos_token_id,
                    "repetition_penalty": 1.1,  # 添加重复惩罚
                }
                
                # 只在支持的情况下添加采样参数
                if do_sample:
                    generation_kwargs.update({
                        "do_sample": True,
                        "temperature": temperature,
                    })
                else:
                    generation_kwargs["do_sample"] = False
                
                generated_ids = self.model.generate(**generation_kwargs)
            logger.info("回复生成完成")
            
            # 解码输出
            input_ids = image_inputs.get('input_ids', image_inputs.input_ids if hasattr(image_inputs, 'input_ids') else None)
            if input_ids is not None:
                generated_ids = [
                    output_ids[len(input_ids):] for input_ids, output_ids in zip(
                        input_ids, generated_ids
                    )
                ]
            else:
                # 如果没有input_ids，直接使用生成的ids
                pass
            
            response = self.processor.batch_decode(
                generated_ids, 
                skip_special_tokens=True
            )[0]
            
            return response.strip()
            
        except Exception as e:
            logger.error(f"本地模型调用失败: {e}")
            return f"模型调用失败: {str(e)}"
    
    def call_api_model(self, 
                      text: str, 
                      image: Optional[Union[str, Image.Image]] = None,
                      max_tokens: int = 2048,
                      temperature: float = 0.7) -> str:
        """调用API模型"""
        try:
            if not self.api_config.get("api_key"):
                return "API密钥未配置，请设置QWEN_API_KEY环境变量"
            
            # 构建消息
            messages = [{"role": "user", "content": []}]
            
            # 添加图像
            if image:
                image_base64 = self.encode_image(image)
                if image_base64:
                    messages[0]["content"].append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                    })
            
            # 添加文本
            messages[0]["content"].append({"type": "text", "text": text})
            
            # 调用API
            response = requests.post(
                f"{self.api_config['base_url']}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_config['api_key']}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.api_config["model"],
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": False
                },
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                logger.error(f"API调用失败: {response.status_code}")
                return f"API调用失败: {response.status_code}"
                
        except Exception as e:
            logger.error(f"API调用异常: {e}")
            return f"API调用异常: {str(e)}"
    
    def generate_response(self, 
                         text: str, 
                         image: Optional[Union[str, Image.Image]] = None,
                         **kwargs) -> str:
        """生成回复的统一接口"""
        if self.use_local and self.model is not None:
            return self.call_local_model(text, image, **kwargs)
        else:
            return self.call_api_model(text, image, **kwargs)
    
    def batch_process(self, 
                     inputs: List[Dict[str, Any]]) -> List[str]:
        """批量处理"""
        results = []
        for input_data in inputs:
            text = input_data.get("text", "")
            image = input_data.get("image", None)
            result = self.generate_response(text, image)
            results.append(result)
        return results

# 测试函数
def test_qwen_integration():
    """测试Qwen集成"""
    print("测试Qwen多模态LLM集成...")
    
    # 初始化模型
    qwen_llm = QwenMultimodalLLM(
        model_name="Qwen/Qwen2-VL-2B-Instruct",
        use_local=True
    )
    
    # 测试文本生成
    text_prompt = "请分析这个新能源汽车的故障现象：车辆无法启动，仪表盘显示电池故障。"
    response = qwen_llm.generate_response(text_prompt)
    print(f"文本回复: {response}")
    
    # 测试图像生成（如果有图像）
    # image_path = "test_image.jpg"
    # if os.path.exists(image_path):
    #     image_response = qwen_llm.generate_response(text_prompt, image_path)
    #     print(f"图像回复: {image_response}")

if __name__ == "__main__":
    test_qwen_integration()
