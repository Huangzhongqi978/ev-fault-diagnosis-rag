#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试图片识别功能
"""

import requests
import json
import os

def test_image_recognition():
    """测试图片识别API"""
    
    # 查找测试图片
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
    test_images = []
    
    for root, dirs, files in os.walk('.'):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                test_images.append(os.path.join(root, file))
                if len(test_images) >= 2:  # 最多测试2张图片
                    break
        if len(test_images) >= 2:
            break
    
    if not test_images:
        print("未找到测试图片文件")
        print("请将图片文件放在当前目录下，支持格式: jpg, jpeg, png, bmp, gif")
        return
    
    print(f"找到 {len(test_images)} 张测试图片")
    
    # 测试API
    api_url = "http://localhost:5000/api/ask"
    
    for i, image_path in enumerate(test_images):
        print(f"\n=== 测试图片 {i+1}: {image_path} ===")
        
        try:
            # 准备请求数据
            with open(image_path, 'rb') as f:
                files = {'image': f}
                data = {
                    'question': '这个图片是什么内容？请详细描述图片中的所有内容。',
                    'top_k': 3
                }
                
                # 发送请求
                response = requests.post(api_url, files=files, data=data, timeout=120)
                
                if response.status_code == 200:
                    result = response.json()
                    print(f"✅ 请求成功")
                    print(f"问题: {result.get('query', 'N/A')}")
                    print(f"回答: {result.get('answer', 'N/A')}")
                    print(f"处理时间: {result.get('timestamp', 'N/A')}")
                else:
                    print(f"❌ 请求失败: {response.status_code}")
                    print(f"错误信息: {response.text}")
                    
        except Exception as e:
            print(f"❌ 测试失败: {e}")

if __name__ == "__main__":
    print("开始测试图片识别功能...")
    test_image_recognition()

