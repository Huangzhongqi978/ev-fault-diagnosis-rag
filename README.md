# 新能源汽车故障诊断RAG系统使用说明

## 系统概述

本系统是一个基于RAG（检索增强生成）技术的新能源汽车故障诊断平台，集成了：
- **向量数据库**：使用FAISS和BGE-small-zh-v1.5模型构建
- **多模态大模型**：使用Qwen2-VL-2B-Instruct模型
- **Web界面**：提供友好的用户交互界面
- **RESTful API**：支持程序化调用

## 文件结构

```
rag_with_chat-main/
├── data_collector.py          # 数据收集器
├── vector_db_builder.py      # 向量数据库构建器
├── qwen_multimodal.py        # Qwen多模态模型封装
├── rag_system.py             # 核心RAG系统
├── api_server.py             # API服务器
├── requirements.txt          # 依赖包列表
├── data/                     # 数据目录
│   └── new_energy_vehicle_faults.json
└── vector_db/               # 向量数据库目录
    ├── faiss_index.bin
    ├── chunks.pkl
    ├── metadata.pkl
    └── config.json
```

## 安装步骤

### 1. 安装Python依赖

```bash
pip install -r requirements.txt
```

### 2. 下载Qwen模型（首次运行会自动下载）

系统会自动从Hugging Face下载Qwen2-VL-2B-Instruct模型，请确保网络连接正常。

## 使用步骤

### 第一步：收集数据

```bash
python data_collector.py
```

这会生成 `data/new_energy_vehicle_faults.json` 文件，包含新能源汽车故障诊断数据。

### 第二步：构建向量数据库

```bash
python vector_db_builder.py
```

这会：
- 使用BGE-small-zh-v1.5模型对文档进行向量化
- 构建FAISS索引
- 保存到 `vector_db/` 目录

### 第三步：启动API服务器

```bash
python api_server.py
```

服务器启动后，访问 `http://localhost:5000` 即可使用Web界面。

## 功能特性

### 1. 智能问答
- 支持纯文本问题
- 支持图片+文本多模态输入
- 基于向量检索找到最相关的文档
- 使用Qwen大模型生成专业诊断建议

### 2. 向量检索
- 使用BGE-small-zh-v1.5中文向量化模型
- FAISS高效相似度搜索
- 支持文档分块和元数据管理

### 3. 多模态支持
- 可以上传故障图片
- 结合图片和文本进行综合诊断
- 支持常见图片格式（PNG、JPG、JPEG等）

### 4. Web界面
- 现代化响应式设计
- 直观的用户交互
- 实时诊断结果展示
- 示例问题快速选择

## API接口

### 1. 问答接口

**POST** `/api/ask`

请求参数：
- `question` (string): 用户问题
- `image` (file, 可选): 故障图片

响应示例：
```json
{
    "success": true,
    "answer": "根据您的问题，我为您分析如下...",
    "retrieved_docs_count": 5,
    "has_image": false,
    "timestamp": "2024-01-01 12:00:00"
}
```

### 2. 系统信息接口

**GET** `/api/system/info`

响应示例：
```json
{
    "success": true,
    "info": {
        "vector_db_path": "vector_db",
        "qwen_model_path": "Qwen/Qwen2-VL-2B-Instruct",
        "device": "auto",
        "total_chunks": 1000,
        "vector_dimension": 512
    }
}
```

### 3. 健康检查接口

**GET** `/api/health`

响应示例：
```json
{
    "status": "healthy",
    "timestamp": "2024-01-01 12:00:00",
    "rag_system_loaded": true
}
```

## 使用示例

### 1. 纯文本问答

问题：`我的新能源汽车电池显示故障，可能是什么原因？`

系统会：
1. 检索相关文档
2. 生成专业诊断建议
3. 提供维修指导

### 2. 多模态问答

问题：`充电时出现异常` + 上传充电接口图片

系统会：
1. 分析图片内容
2. 结合文本问题检索相关文档
3. 提供综合诊断建议

## 技术架构

### 1. 数据层
- JSON格式的结构化故障数据
- 包含标题、分类、故障类型、严重程度、标签等信息

### 2. 向量化层
- BGE-small-zh-v1.5中文向量化模型
- 文档分块处理
- FAISS索引构建

### 3. 检索层
- 基于余弦相似度的文档检索
- 支持元数据过滤
- 可配置检索数量

### 4. 生成层
- Qwen2-VL-2B-Instruct多模态大模型
- 支持文本和图像输入
- 生成专业诊断建议

### 5. 服务层
- Flask Web框架
- RESTful API设计
- 跨域支持

## 配置说明

### 1. 模型配置
- 向量化模型：`BAAI/bge-small-zh-v1.5`
- 大语言模型：`Qwen/Qwen2-VL-2B-Instruct`
- 设备：自动选择（CPU/GPU）

### 2. 检索配置
- 默认检索数量：5个文档
- 文档分块大小：512字符
- 分块重叠：50字符

### 3. 服务器配置
- 默认端口：5000
- 主机：0.0.0.0（允许外部访问）
- 调试模式：关闭

## 故障排除

### 1. 模型下载失败
- 检查网络连接
- 确认Hugging Face访问正常
- 可以手动下载模型到本地

### 2. 向量数据库构建失败
- 确认数据文件存在
- 检查磁盘空间
- 查看错误日志

### 3. API服务器启动失败
- 检查端口5000是否被占用
- 确认所有依赖已安装
- 查看系统日志

### 4. 问答结果不准确
- 检查向量数据库是否完整
- 确认模型加载正常
- 尝试调整检索参数

## 性能优化

### 1. 硬件要求
- **最低配置**：8GB RAM，CPU运行
- **推荐配置**：16GB RAM，GPU加速
- **存储空间**：至少10GB可用空间

### 2. 优化建议
- 使用GPU加速模型推理
- 调整批处理大小
- 启用模型量化
- 使用更快的向量索引

## 扩展功能

### 1. 数据扩展
- 添加更多故障类型
- 集成实时数据源
- 支持多语言数据

### 2. 模型升级
- 使用更大的向量化模型
- 升级到更新的Qwen模型
- 集成专业领域模型

### 3. 功能增强
- 添加历史记录
- 支持批量诊断
- 集成专家系统

## 联系支持

如有问题或建议，请查看系统日志或联系开发团队。

---

**注意**：本系统仅供学习和研究使用，实际故障诊断请咨询专业技术人员。