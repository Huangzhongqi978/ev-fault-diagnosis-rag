#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试图片识别功能
"""

import os
import sys
from qwen_multimodal import QwenMultimodalLLM

def test_image_recognition():
    """测试图片识别功能"""
    print("正在初始化Qwen多模态模型...")
    
    try:
        # 初始化模型
        qwen_llm = QwenMultimodalLLM(
            model_name="Qwen/Qwen2-VL-2B-Instruct",
            use_local=True,
            device="cpu"
        )
        print("模型初始化成功！")
        
        # 测试纯文本
        print("\n=== 测试纯文本 ===")
        text_response = qwen_llm.generate_response("你好，请介绍一下你自己")
        print(f"文本回复: {text_response}")
        
        # 测试图片识别（如果有图片文件）
        print("\n=== 测试图片识别 ===")
        
        # 查找可能的图片文件
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
        test_images = []
        
        for root, dirs, files in os.walk('.'):
            for file in files:
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    test_images.append(os.path.join(root, file))
                    if len(test_images) >= 3:  # 最多测试3张图片
                        break
            if len(test_images) >= 3:
                break
        
        if test_images:
            print(f"找到 {len(test_images)} 张测试图片")
            for i, image_path in enumerate(test_images):
                print(f"\n--- 测试图片 {i+1}: {image_path} ---")
                
                # 测试图片内容识别
                prompt = "请详细描述这张图片的内容，包括图片中显示的所有文字、物体、场景等。"
                image_response = qwen_llm.generate_response(prompt, image_path)
                print(f"图片识别结果: {image_response}")
        else:
            print("未找到测试图片文件")
            print("请将图片文件放在当前目录下，支持格式: jpg, jpeg, png, bmp, gif")
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_image_recognition()

