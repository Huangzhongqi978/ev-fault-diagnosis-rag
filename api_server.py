#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新能源汽车故障诊断RAG系统 - API服务器
提供RESTful API接口
"""

import os
import json
import logging
from typing import Dict, Any, Optional
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import base64
from werkzeug.utils import secure_filename
import tempfile
import time

# 导入RAG系统
from rag_system import NewEnergyVehicleRAGSystem

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 创建Flask应用
app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 全局RAG系统实例
rag_system = None

# 允许的文件扩展名
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def initialize_rag_system():
    """初始化RAG系统"""
    global rag_system
    try:
        rag_system = NewEnergyVehicleRAGSystem()
        logger.info("RAG系统初始化成功")
        return True
    except Exception as e:
        logger.error(f"RAG系统初始化失败: {e}")
        return False

@app.route('/')
def index():
    """主页"""
    html_template = """
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>新能源汽车故障诊断RAG系统</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Microsoft YaHei', 'Segoe UI', Arial, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                overflow-x: hidden;
            }
            
            .container {
                max-width: 1400px;
                margin: 0 auto;
                padding: 20px;
                min-height: 100vh;
                display: flex;
                flex-direction: column;
            }
            
            .header {
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(10px);
                border-radius: 20px;
                padding: 30px;
                text-align: center;
                margin-bottom: 20px;
                box-shadow: 0 8px 32px rgba(0,0,0,0.1);
                border: 1px solid rgba(255, 255, 255, 0.2);
            }
            
            .header h1 {
                font-size: 2.5em;
                font-weight: 300;
                color: #2c3e50;
                margin-bottom: 10px;
                background: linear-gradient(135deg, #667eea, #764ba2);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }
            
            .header p {
                color: #666;
                font-size: 1.1em;
                opacity: 0.8;
            }
            
            .main-layout {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 20px;
                flex: 1;
                min-height: 600px;
            }
            
            .chat-area {
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(10px);
                border-radius: 20px;
                padding: 30px;
                box-shadow: 0 8px 32px rgba(0,0,0,0.1);
                border: 1px solid rgba(255, 255, 255, 0.2);
                display: flex;
                flex-direction: column;
            }
            
            .input-area {
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(10px);
                border-radius: 20px;
                padding: 30px;
                box-shadow: 0 8px 32px rgba(0,0,0,0.1);
                border: 1px solid rgba(255, 255, 255, 0.2);
                display: flex;
                flex-direction: column;
            }
            
            .chat-title {
                font-size: 1.5em;
                font-weight: 600;
                color: #2c3e50;
                margin-bottom: 20px;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            
            .input-title {
                font-size: 1.5em;
                font-weight: 600;
                color: #2c3e50;
                margin-bottom: 20px;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            
            .chat-messages {
                flex: 1;
                overflow-y: auto;
                padding: 20px;
                background: #f8f9fa;
                border-radius: 15px;
                margin-bottom: 20px;
                min-height: 400px;
                max-height: 500px;
            }
            
            .message {
                margin-bottom: 20px;
                animation: fadeInUp 0.5s ease-out;
            }
            
            .message.user {
                text-align: right;
            }
            
            .message.system {
                text-align: left;
            }
            
            .message-bubble {
                display: inline-block;
                max-width: 80%;
                padding: 15px 20px;
                border-radius: 20px;
                position: relative;
                word-wrap: break-word;
            }
            
            .message.user .message-bubble {
                background: linear-gradient(135deg, #667eea, #764ba2);
                color: white;
                border-bottom-right-radius: 5px;
            }
            
            .message.system .message-bubble {
                background: white;
                color: #2c3e50;
                border: 2px solid #e9ecef;
                border-bottom-left-radius: 5px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            
            .message-time {
                font-size: 0.8em;
                opacity: 0.7;
                margin-top: 5px;
            }
            
            .message.user .message-time {
                text-align: right;
                color: #667eea;
            }
            
            .message.system .message-time {
                text-align: left;
                color: #666;
            }
            
            .input-group {
                margin-bottom: 20px;
            }
            
            .input-group label {
                display: block;
                margin-bottom: 8px;
                font-weight: 600;
                color: #2c3e50;
                font-size: 1.1em;
            }
            
            .question-input {
                width: 100%;
                padding: 15px 20px;
                border: 2px solid #e9ecef;
                border-radius: 15px;
                font-size: 16px;
                font-family: inherit;
                transition: all 0.3s ease;
                resize: vertical;
                min-height: 100px;
                background: white;
            }
            
            .question-input:focus {
                outline: none;
                border-color: #667eea;
                box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
                transform: translateY(-2px);
            }
            
            .file-upload {
                position: relative;
                width: 100%;
            }
            
            .file-upload input[type="file"] {
                position: absolute;
                opacity: 0;
                width: 100%;
                height: 100%;
                cursor: pointer;
            }
            
            .file-upload-label {
                display: block;
                padding: 20px;
                border: 2px dashed #e9ecef;
                border-radius: 15px;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s ease;
                background: white;
                color: #666;
                font-size: 1.1em;
            }
            
            .file-upload-label:hover {
                border-color: #667eea;
                background: #f8f9ff;
                transform: translateY(-2px);
            }
            
            .file-upload-label.has-file {
                border-color: #28a745;
                background: #f0f9f0;
                color: #28a745;
            }
            
            .action-buttons {
                display: flex;
                gap: 15px;
                margin-top: 20px;
            }
            
            .btn {
                flex: 1;
                padding: 15px 25px;
                border: none;
                border-radius: 15px;
                font-size: 16px;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.3s ease;
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 8px;
            }
            
            .btn-primary {
                background: linear-gradient(135deg, #667eea, #764ba2);
                color: white;
            }
            
            .btn-primary:hover {
                transform: translateY(-3px);
                box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
            }
            
            .btn-secondary {
                background: #6c757d;
                color: white;
            }
            
            .btn-secondary:hover {
                transform: translateY(-3px);
                box-shadow: 0 8px 25px rgba(108, 117, 125, 0.3);
            }
            
            .btn:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none !important;
                box-shadow: none !important;
            }
            
            .loading {
                text-align: center;
                padding: 20px;
                color: #667eea;
                font-size: 1.1em;
            }
            
            .loading::after {
                content: '';
                display: inline-block;
                width: 20px;
                height: 20px;
                border: 2px solid #667eea;
                border-radius: 50%;
                border-top-color: transparent;
                animation: spin 1s linear infinite;
                margin-left: 10px;
            }
            
            .examples {
                margin-top: 20px;
                padding: 20px;
                background: #f8f9fa;
                border-radius: 15px;
            }
            
            .examples h3 {
                color: #2c3e50;
                margin-bottom: 15px;
                font-size: 1.2em;
            }
            
            .example-questions {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 10px;
            }
            
            .example-question {
                padding: 12px 15px;
                background: white;
                border-radius: 10px;
                cursor: pointer;
                transition: all 0.3s ease;
                border: 2px solid transparent;
                font-size: 0.9em;
            }
            
            .example-question:hover {
                border-color: #667eea;
                transform: translateY(-2px);
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.2);
            }
            
            .example-question strong {
                color: #667eea;
                display: block;
                margin-bottom: 5px;
            }
            
            .retrieved-docs {
                margin-top: 15px;
                padding: 15px;
                background: #e8f5e8;
                border-radius: 10px;
                border-left: 4px solid #28a745;
            }
            
            .retrieved-docs h4 {
                color: #28a745;
                margin-bottom: 10px;
                font-size: 1em;
            }
            
            .doc-item {
                background: white;
                padding: 10px;
                margin-bottom: 8px;
                border-radius: 8px;
                font-size: 0.9em;
                border: 1px solid #e9ecef;
            }
            
            .doc-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 5px;
            }
            
            .doc-rank {
                background: #667eea;
                color: white;
                padding: 2px 8px;
                border-radius: 10px;
                font-size: 0.8em;
                font-weight: bold;
            }
            
            .doc-score {
                background: #28a745;
                color: white;
                padding: 2px 8px;
                border-radius: 10px;
                font-size: 0.8em;
                font-weight: bold;
            }
            
            .doc-title {
                font-weight: bold;
                color: #2c3e50;
                margin-bottom: 5px;
            }
            
            .doc-content {
                color: #666;
                line-height: 1.4;
            }
            
            .footer {
                text-align: center;
                padding: 20px;
                color: rgba(255, 255, 255, 0.8);
                margin-top: 20px;
            }
            
            @keyframes fadeInUp {
                from {
                    opacity: 0;
                    transform: translateY(20px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }
            
            @keyframes spin {
                to {
                    transform: rotate(360deg);
                }
            }
            
            @media (max-width: 768px) {
                .main-layout {
                    grid-template-columns: 1fr;
                    gap: 15px;
                }
                
                .container {
                    padding: 10px;
                }
                
                .header h1 {
                    font-size: 2em;
                }
                
                .chat-messages {
                    min-height: 300px;
                    max-height: 400px;
                }
                
                .message-bubble {
                    max-width: 90%;
                }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🚗 新能源汽车故障诊断RAG系统</h1>
                <p>基于向量检索和Qwen多模态大模型的智能故障诊断平台</p>
            </div>
            
            <div class="main-layout">
                <!-- 左侧：系统回答区域 -->
                <div class="chat-area">
                    <div class="chat-title">
                        <span>🤖</span>
                        <span>AI诊断助手</span>
                    </div>
                    <div class="chat-messages" id="chatMessages">
                        <div class="message system">
                            <div class="message-bubble">
                                您好！我是新能源汽车故障诊断AI助手。请描述您遇到的问题，我可以为您提供专业的诊断建议。
                            </div>
                            <div class="message-time">系统消息</div>
                        </div>
                    </div>
                </div>
                
                <!-- 右侧：用户输入区域 -->
                <div class="input-area">
                    <div class="input-title">
                        <span>💬</span>
                        <span>问题输入</span>
                    </div>
                    
                    <div class="input-group">
                        <label for="question">请描述您遇到的问题：</label>
                        <textarea id="question" class="question-input" placeholder="例如：我的新能源汽车电池显示故障，可能是什么原因？"></textarea>
                    </div>
                    
                    <div class="input-group">
                        <label>上传故障图片（可选）：</label>
                        <div class="file-upload">
                            <input type="file" id="imageFile" accept="image/*">
                            <label for="imageFile" class="file-upload-label" id="fileLabel">
                                📷 点击选择图片或拖拽到此处
                            </label>
                        </div>
                    </div>
                    
                    <div class="action-buttons">
                        <button class="btn btn-primary" onclick="askQuestion()" id="askBtn">
                            <span>🔍</span>
                            <span>开始诊断</span>
                        </button>
                        <button class="btn btn-secondary" onclick="clearAll()">
                            <span>🗑️</span>
                            <span>清空</span>
                        </button>
                    </div>
                    
                    <div class="examples">
                        <h3>💡 示例问题</h3>
                        <div class="example-questions">
                            <div class="example-question" onclick="setQuestion('我的新能源汽车电池显示故障，可能是什么原因？')">
                                <strong>电池故障</strong>
                                电池显示故障的可能原因
                            </div>
                            <div class="example-question" onclick="setQuestion('充电时出现异常，应该怎么检查？')">
                                <strong>充电异常</strong>
                                充电系统故障诊断方法
                            </div>
                            <div class="example-question" onclick="setQuestion('电机异响是什么原因？')">
                                <strong>电机异响</strong>
                                电机系统故障分析
                            </div>
                            <div class="example-question" onclick="setQuestion('空调不制冷怎么办？')">
                                <strong>空调故障</strong>
                                空调系统故障处理
                            </div>
                            <div class="example-question" onclick="setQuestion('车辆无法启动，仪表盘显示各种故障灯')">
                                <strong>启动故障</strong>
                                车辆无法启动的诊断
                            </div>
                            <div class="example-question" onclick="setQuestion('续航里程突然下降很多')">
                                <strong>续航问题</strong>
                                电池续航异常分析
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            
            <div class="footer">
                <p>© 2024 新能源汽车故障诊断RAG系统 | 基于Qwen多模态大模型</p>
            </div>
        </div>
        
        <script>
            let chatHistory = [];
            
            function setQuestion(question) {
                document.getElementById('question').value = question;
                document.getElementById('question').focus();
            }
            
            function clearAll() {
                document.getElementById('question').value = '';
                document.getElementById('imageFile').value = '';
                document.getElementById('fileLabel').textContent = '📷 点击选择图片或拖拽到此处';
                document.getElementById('fileLabel').classList.remove('has-file');
                document.getElementById('chatMessages').innerHTML = `
                    <div class="message system">
                        <div class="message-bubble">
                            您好！我是新能源汽车故障诊断AI助手。请描述您遇到的问题，我可以为您提供专业的诊断建议。
                        </div>
                        <div class="message-time">系统消息</div>
                    </div>
                `;
                chatHistory = [];
            }
            
            function addMessage(content, isUser = false, timestamp = null, imageData = null) {
                const chatMessages = document.getElementById('chatMessages');
                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${isUser ? 'user' : 'system'}`;
                
                const time = timestamp || new Date().toLocaleTimeString();
                
                let messageContent = `<div class="message-bubble">${content}</div>`;
                
                // 如果是用户消息且有图片，显示图片
                if (isUser && imageData) {
                    messageContent += `<div class="message-image"><img src="${imageData}" alt="用户上传的图片" style="max-width: 200px; max-height: 150px; border-radius: 8px; margin-top: 8px; object-fit: cover;"></div>`;
                }
                
                messageDiv.innerHTML = `
                    ${messageContent}
                    <div class="message-time">${time}</div>
                `;
                
                chatMessages.appendChild(messageDiv);
                chatMessages.scrollTop = chatMessages.scrollHeight;
                
                // 保存到历史记录
                chatHistory.push({
                    content: content,
                    isUser: isUser,
                    timestamp: time,
                    imageData: imageData
                });
            }
            
            async function askQuestion() {
                const question = document.getElementById('question').value.trim();
                const imageFile = document.getElementById('imageFile').files[0];
                
                if (!question) {
                    alert('请输入问题！');
                    return;
                }
                
                const askBtn = document.getElementById('askBtn');
                const originalText = askBtn.innerHTML;
                
                // 禁用按钮并显示加载状态
                askBtn.disabled = true;
                askBtn.innerHTML = '<span>🔄</span><span>分析中...</span>';
                
                // 添加用户消息
                let imageData = null;
                if (imageFile) {
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        imageData = e.target.result;
                        addMessage(question, true, null, imageData);
                    };
                    reader.readAsDataURL(imageFile);
                } else {
                    addMessage(question, true);
                }
                
                // 添加加载消息
                const loadingDiv = document.createElement('div');
                loadingDiv.className = 'message system';
                loadingDiv.innerHTML = `
                    <div class="message-bubble">
                        <div class="loading">正在分析中，请稍候...</div>
                    </div>
                    <div class="message-time">AI助手</div>
                `;
                document.getElementById('chatMessages').appendChild(loadingDiv);
                document.getElementById('chatMessages').scrollTop = document.getElementById('chatMessages').scrollHeight;
                
                try {
                    const formData = new FormData();
                    formData.append('question', question);
                    if (imageFile) {
                        formData.append('image', imageFile);
                    }
                    
                    const response = await fetch('/api/ask', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    // 移除加载消息
                    loadingDiv.remove();
                    
                    if (data.success) {
                        // 构建回答内容
                        let answerContent = data.answer.replace(/\\n/g, '<br>');
                        
                        // 添加检索文档信息
                        if (data.retrieved_docs && data.retrieved_docs.length > 0) {
                            answerContent += '<div class="retrieved-docs">';
                            answerContent += '<h4>📚 参考文档</h4>';
                            data.retrieved_docs.slice(0, 3).forEach((doc, index) => {
                                answerContent += `
                                    <div class="doc-item">
                                        <div class="doc-header">
                                            <span class="doc-rank">#${index + 1}</span>
                                            <span class="doc-score">${(doc.score * 100).toFixed(1)}%</span>
                                        </div>
                                        <div class="doc-title">${doc.metadata.title || '未知标题'}</div>
                                        <div class="doc-content">${doc.chunk.substring(0, 100)}${doc.chunk.length > 100 ? '...' : ''}</div>
                                    </div>
                                `;
                            });
                            answerContent += '</div>';
                        }
                        
                        addMessage(answerContent, false);
                        
                        // 清空输入
                        document.getElementById('question').value = '';
                        document.getElementById('imageFile').value = '';
                        document.getElementById('fileLabel').textContent = '📷 点击选择图片或拖拽到此处';
                        document.getElementById('fileLabel').classList.remove('has-file');
                        
                    } else {
                        addMessage(`❌ 抱歉，分析过程中出现错误：${data.error}`, false);
                    }
                } catch (error) {
                    // 移除加载消息
                    loadingDiv.remove();
                    addMessage(`❌ 请求失败：${error.message}`, false);
                } finally {
                    // 恢复按钮状态
                    askBtn.disabled = false;
                    askBtn.innerHTML = originalText;
                }
            }
            
            // 文件选择处理
            document.getElementById('imageFile').addEventListener('change', function(e) {
                const file = e.target.files[0];
                const label = document.getElementById('fileLabel');
                if (file) {
                    label.textContent = `📷 已选择：${file.name}`;
                    label.classList.add('has-file');
                } else {
                    label.textContent = '📷 点击选择图片或拖拽到此处';
                    label.classList.remove('has-file');
                }
            });
            
            // 回车发送消息
            document.getElementById('question').addEventListener('keydown', function(e) {
                if (e.key === 'Enter' && e.ctrlKey) {
                    askQuestion();
                }
            });
        </script>
    </body>
    </html>
    """
    return html_template

@app.route('/api/ask', methods=['POST'])
def ask_question():
    """问答API接口"""
    try:
        if not rag_system:
            return jsonify({
                'success': False,
                'error': 'RAG系统未初始化'
            }), 500
        
        # 获取问题
        question = request.form.get('question', '').strip()
        if not question:
            return jsonify({
                'success': False,
                'error': '问题不能为空'
            }), 400
        
        # 获取图片
        image_file = request.files.get('image')
        image_path = None
        
        if image_file and allowed_file(image_file.filename):
            # 保存临时图片文件
            filename = secure_filename(image_file.filename)
            temp_dir = tempfile.gettempdir()
            image_path = os.path.join(temp_dir, f"{int(time.time())}_{filename}")
            image_file.save(image_path)
            logger.info(f"保存临时图片: {image_path}")
        
        # 调用RAG系统
        result = rag_system.smart_answer_question(question, image_path)
        
        # 清理临时文件
        if image_path and os.path.exists(image_path):
            try:
                os.remove(image_path)
                logger.info(f"删除临时图片: {image_path}")
            except Exception as e:
                logger.warning(f"删除临时图片失败: {e}")
        
        return jsonify({
            'success': True,
            'answer': result['answer'],
            'retrieved_docs_count': len(result['retrieved_docs']),
            'retrieved_docs': result['retrieved_docs'],  # 添加详细检索结果
            'has_image': result['has_image'],
            'timestamp': result['timestamp']
        })
        
    except Exception as e:
        logger.error(f"问答API错误: {e}")
        return jsonify({
            'success': False,
            'error': f'服务器错误: {str(e)}'
        }), 500

@app.route('/api/system/info', methods=['GET'])
def get_system_info():
    """获取系统信息API"""
    try:
        if not rag_system:
            return jsonify({
                'success': False,
                'error': 'RAG系统未初始化'
            }), 500
        
        info = rag_system.get_system_info()
        return jsonify({
            'success': True,
            'info': info
        })
        
    except Exception as e:
        logger.error(f"系统信息API错误: {e}")
        return jsonify({
            'success': False,
            'error': f'服务器错误: {str(e)}'
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查API"""
    return jsonify({
        'status': 'healthy',
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
        'rag_system_loaded': rag_system is not None
    })

if __name__ == '__main__':
    logger.info("正在启动新能源汽车故障诊断RAG系统API服务器...")
    
    # 初始化RAG系统
    if not initialize_rag_system():
        logger.error("RAG系统初始化失败，服务器启动中止")
        exit(1)
    
    # 启动服务器
    logger.info("API服务器启动成功！")
    logger.info("访问地址: http://localhost:5000")
    logger.info("API文档: http://localhost:5000/api/health")
    
    app.run(host='0.0.0.0', port=5000, debug=False)
