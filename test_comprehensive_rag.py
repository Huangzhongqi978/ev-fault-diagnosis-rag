#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试comprehensive数据集RAG系统
"""

import sys
import logging
from rag_system import NewEnergyVehicleRAGSystem

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_comprehensive_rag():
    """测试comprehensive数据集RAG系统"""
    logger.info("开始测试comprehensive数据集RAG系统...")
    
    try:
        # 初始化RAG系统
        logger.info("初始化RAG系统...")
        rag_system = NewEnergyVehicleRAGSystem()
        
        # 测试查询
        test_queries = [
            "我的特斯拉Model 3充电时出现故障，无法正常充电，这是什么问题？",
            "比亚迪汉EV的电池系统出现异常，续航里程突然下降，如何诊断？",
            "蔚来ES8的电机系统在行驶过程中出现异响，可能是什么原因？",
            "理想ONE的空调系统不制冷，夏天开车很热，怎么解决？",
            "小鹏P7的智能驾驶系统出现故障，自动驾驶功能失效，如何维修？"
        ]
        
        for i, query in enumerate(test_queries, 1):
            logger.info(f"\n=== 测试查询 {i} ===")
            logger.info(f"用户问题: {query}")
            
            # 获取回答
            answer = rag_system.answer_question(query)
            logger.info(f"系统回答: {answer}")
            
            print(f"\n{'='*50}")
            print(f"测试查询 {i}: {query}")
            print(f"系统回答: {answer}")
            print(f"{'='*50}")
        
        logger.info("✅ comprehensive数据集RAG系统测试完成！")
        
    except Exception as e:
        logger.error(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_comprehensive_rag()
