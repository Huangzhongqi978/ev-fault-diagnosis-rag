#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新能源汽车故障诊断数据收集器
支持多种数据源：网页爬虫、文档解析、API接口等
"""

import os
import json
import requests
import time
import logging
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import re
from typing import List, Dict, Any
import pandas as pd
from pathlib import Path

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class NewEnergyVehicleDataCollector:
    """新能源汽车故障诊断数据收集器"""
    
    def __init__(self, output_dir: str = "data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
        # 新能源汽车相关关键词
        self.keywords = [
            "新能源汽车故障", "电动车故障", "纯电动故障", "混动故障",
            "电池故障", "电机故障", "充电故障", "BMS故障",
            "特斯拉故障", "比亚迪故障", "蔚来故障", "小鹏故障",
            "理想故障", "哪吒故障", "零跑故障", "威马故障"
        ]
        
        # 故障类型分类
        self.fault_categories = {
            "动力系统": ["电池故障", "电机故障", "电控故障", "BMS故障"],
            "充电系统": ["充电故障", "充电桩故障", "充电接口故障"],
            "车身系统": ["空调故障", "灯光故障", "门窗故障", "座椅故障"],
            "安全系统": ["ABS故障", "ESP故障", "安全气囊故障"],
            "智能系统": ["车机故障", "导航故障", "语音故障", "OTA故障"]
        }
    
    def generate_sample_data(self) -> List[Dict[str, Any]]:
        """生成新能源汽车故障诊断样本数据"""
        sample_data = []
        
        # 动力系统故障样本
        power_system_faults = [
            {
                "title": "新能源汽车电池管理系统(BMS)故障诊断",
                "content": """
                电池管理系统(BMS)是新能源汽车的核心部件，负责监控电池状态、保护电池安全、延长电池寿命。

                常见BMS故障及诊断方法：
                1. 电池单体电压异常
                   - 现象：仪表显示电池电压过高或过低
                   - 原因：电池单体损坏、连接线松动、BMS检测电路故障
                   - 诊断：使用万用表检测单体电压，检查连接线

                2. 电池温度异常
                   - 现象：电池温度过高报警
                   - 原因：散热系统故障、电池内部短路、环境温度过高
                   - 诊断：检查散热风扇、温度传感器、电池包密封性

                3. 电池SOC计算错误
                   - 现象：续航里程显示不准确
                   - 原因：电流传感器故障、算法参数错误
                   - 诊断：校准电流传感器、重新标定SOC算法

                4. 电池绝缘故障
                   - 现象：绝缘电阻过低报警
                   - 原因：电池包进水、绝缘材料老化、高压线束破损
                   - 诊断：使用绝缘电阻测试仪检测、检查电池包密封性
                """,
                "category": "动力系统",
                "fault_type": "BMS故障",
                "severity": "严重",
                "tags": ["BMS", "电池管理", "电压异常", "温度异常", "SOC"]
            },
            {
                "title": "新能源汽车电机故障诊断与维修",
                "content": """
                电机是新能源汽车的动力源，常见故障包括电机本体故障和控制器故障。

                电机本体故障：
                1. 电机绕组故障
                   - 现象：电机异响、功率下降、发热严重
                   - 原因：绕组短路、断路、绝缘老化
                   - 诊断：使用电机测试仪检测绕组电阻、绝缘电阻

                2. 电机轴承故障
                   - 现象：电机异响、振动增大
                   - 原因：轴承磨损、润滑不良、异物进入
                   - 诊断：听诊器检测异响、振动测试仪检测振动

                3. 电机转子故障
                   - 现象：电机功率下降、效率降低
                   - 原因：永磁体退磁、转子不平衡
                   - 诊断：磁通量测试、动平衡测试

                电机控制器故障：
                1. IGBT模块故障
                   - 现象：电机无法启动、功率限制
                   - 原因：IGBT击穿、驱动电路故障
                   - 诊断：万用表检测IGBT通断、示波器检测驱动信号

                2. 电流传感器故障
                   - 现象：电机控制异常、过流保护
                   - 原因：传感器损坏、信号线故障
                   - 诊断：检测传感器输出信号、校准传感器
                """,
                "category": "动力系统",
                "fault_type": "电机故障",
                "severity": "严重",
                "tags": ["电机", "绕组", "轴承", "IGBT", "控制器"]
            }
        ]
        
        # 充电系统故障样本
        charging_system_faults = [
            {
                "title": "新能源汽车充电故障诊断指南",
                "content": """
                充电系统故障是新能源汽车常见问题，涉及充电桩、车载充电机、充电接口等多个部件。

                充电桩故障：
                1. 充电桩无法启动
                   - 现象：插枪后无反应、显示屏无显示
                   - 原因：电源故障、通信故障、安全保护触发
                   - 诊断：检查电源指示灯、通信指示灯、复位充电桩

                2. 充电电流异常
                   - 现象：充电电流过小或过大
                   - 原因：充电桩功率限制、车辆BMS限制、温度保护
                   - 诊断：检查充电桩功率设置、车辆温度状态

                车载充电机故障：
                1. 充电机无法启动
                   - 现象：插枪后充电机无反应
                   - 原因：输入电压异常、通信故障、保护电路动作
                   - 诊断：检测输入电压、检查通信线、复位保护电路

                2. 充电效率低
                   - 现象：充电时间过长、发热严重
                   - 原因：散热不良、功率器件老化、控制算法问题
                   - 诊断：检查散热系统、检测功率器件、优化控制参数

                充电接口故障：
                1. 充电接口接触不良
                   - 现象：充电中断、接触电阻大
                   - 原因：接口磨损、异物进入、连接松动
                   - 诊断：清洁接口、检查接触面、紧固连接

                2. 充电接口温度过高
                   - 现象：充电时接口发热严重
                   - 原因：接触电阻大、散热不良、过流
                   - 诊断：检测接触电阻、改善散热、限制充电电流
                """,
                "category": "充电系统",
                "fault_type": "充电故障",
                "severity": "中等",
                "tags": ["充电桩", "车载充电机", "充电接口", "充电电流", "充电效率"]
            }
        ]
        
        # 车身系统故障样本
        body_system_faults = [
            {
                "title": "新能源汽车空调系统故障诊断",
                "content": """
                新能源汽车空调系统与传统汽车有所不同，采用电动压缩机，故障诊断方法也有差异。

                电动压缩机故障：
                1. 压缩机无法启动
                   - 现象：空调不制冷、压缩机不工作
                   - 原因：高压互锁故障、压缩机控制器故障、制冷剂不足
                   - 诊断：检查高压互锁状态、检测压缩机控制器、测量制冷剂压力

                2. 压缩机异响
                   - 现象：压缩机工作时有异常噪音
                   - 原因：压缩机内部磨损、制冷剂混入空气、安装松动
                   - 诊断：听诊器检测异响源、检查制冷剂纯度、紧固安装

                空调控制系统故障：
                1. 温度控制异常
                   - 现象：温度调节不准确、自动模式失效
                   - 原因：温度传感器故障、控制算法问题、执行器故障
                   - 诊断：检测温度传感器、校准控制算法、测试执行器

                2. 风量控制异常
                   - 现象：风量无法调节、出风不均匀
                   - 原因：鼓风机故障、风门执行器故障、风道堵塞
                   - 诊断：检测鼓风机、测试风门执行器、清洁风道

                热泵系统故障（部分车型）：
                1. 热泵效率低
                   - 现象：制热效果差、能耗高
                   - 原因：四通阀故障、换热器脏污、制冷剂泄漏
                   - 诊断：检测四通阀、清洁换热器、检漏制冷剂

                2. 热泵无法制热
                   - 现象：冬季无法制热、仅能制冷
                   - 原因：四通阀卡死、控制电路故障、环境温度过低
                   - 诊断：检测四通阀动作、检查控制电路、确认环境温度
                """,
                "category": "车身系统",
                "fault_type": "空调故障",
                "severity": "中等",
                "tags": ["空调", "电动压缩机", "热泵", "温度控制", "制冷剂"]
            }
        ]
        
        # 安全系统故障样本
        safety_system_faults = [
            {
                "title": "新能源汽车安全系统故障诊断",
                "content": """
                新能源汽车的安全系统包括传统安全系统和高压安全系统，故障诊断需要特别注意高压安全。

                高压安全系统故障：
                1. 高压互锁故障
                   - 现象：车辆无法启动、充电中断
                   - 原因：高压连接器松动、互锁开关故障、线束破损
                   - 诊断：检查高压连接器、测试互锁开关、检查线束

                2. 绝缘监测故障
                   - 现象：绝缘电阻报警、安全系统动作
                   - 原因：高压部件绝缘老化、电池包进水、高压线束破损
                   - 诊断：使用绝缘测试仪检测、检查密封性、更换破损部件

                3. 碰撞安全系统故障
                   - 现象：碰撞后高压系统未断开、安全气囊未弹出
                   - 原因：碰撞传感器故障、安全控制器故障、线束断开
                   - 诊断：检测碰撞传感器、测试安全控制器、检查线束连接

                传统安全系统故障：
                1. ABS系统故障
                   - 现象：ABS灯亮、制动距离增加
                   - 原因：轮速传感器故障、ABS泵故障、控制单元故障
                   - 诊断：检测轮速传感器、测试ABS泵、读取故障码

                2. ESP系统故障
                   - 现象：ESP灯亮、车辆稳定性差
                   - 原因：转向角传感器故障、横摆率传感器故障、ESP泵故障
                   - 诊断：检测传感器信号、测试ESP泵、校准传感器

                3. 安全气囊故障
                   - 现象：安全气囊灯亮、碰撞时不弹出
                   - 原因：碰撞传感器故障、气囊模块故障、线束故障
                   - 诊断：检测碰撞传感器、测试气囊模块、检查线束
                """,
                "category": "安全系统",
                "fault_type": "安全系统故障",
                "severity": "严重",
                "tags": ["高压安全", "绝缘监测", "碰撞安全", "ABS", "ESP", "安全气囊"]
            }
        ]
        
        # 智能系统故障样本
        intelligent_system_faults = [
            {
                "title": "新能源汽车智能网联系统故障诊断",
                "content": """
                新能源汽车的智能网联系统包括车机系统、导航系统、语音系统、OTA升级等，故障诊断需要结合软件和硬件。

                车机系统故障：
                1. 车机无法启动
                   - 现象：屏幕黑屏、系统无响应
                   - 原因：电源故障、系统文件损坏、硬件故障
                   - 诊断：检查电源供应、重装系统、检测硬件

                2. 车机卡顿死机
                   - 现象：操作响应慢、系统卡死
                   - 原因：内存不足、CPU过热、软件冲突
                   - 诊断：清理内存、检查散热、卸载冲突软件

                3. 触摸屏失灵
                   - 现象：触摸无反应、触摸偏移
                   - 原因：触摸屏损坏、驱动故障、校准错误
                   - 诊断：更换触摸屏、重装驱动、重新校准

                导航系统故障：
                1. GPS定位异常
                   - 现象：定位不准确、无法定位
                   - 原因：GPS天线故障、信号干扰、地图数据错误
                   - 诊断：检查GPS天线、测试信号强度、更新地图

                2. 导航路线错误
                   - 现象：路线规划不合理、导航错误
                   - 原因：地图数据过期、算法错误、路况信息不准确
                   - 诊断：更新地图数据、优化算法、获取实时路况

                语音系统故障：
                1. 语音识别率低
                   - 现象：语音指令识别错误、无法识别
                   - 原因：麦克风故障、噪音干扰、语音模型问题
                   - 诊断：检测麦克风、降噪处理、更新语音模型

                2. 语音合成异常
                   - 现象：语音播放异常、音质差
                   - 原因：扬声器故障、音频处理问题、语音库损坏
                   - 诊断：检测扬声器、测试音频处理、重装语音库

                OTA升级故障：
                1. 升级失败
                   - 现象：升级过程中断、升级后系统异常
                   - 原因：网络不稳定、升级包损坏、存储空间不足
                   - 诊断：检查网络连接、验证升级包、清理存储空间

                2. 升级后功能异常
                   - 现象：升级后部分功能失效、性能下降
                   - 原因：兼容性问题、配置错误、软件bug
                   - 诊断：回滚版本、检查配置、报告bug
                """,
                "category": "智能系统",
                "fault_type": "智能系统故障",
                "severity": "中等",
                "tags": ["车机", "导航", "语音", "OTA", "GPS", "触摸屏"]
            }
        ]
        
        # 合并所有样本数据
        all_faults = (power_system_faults + charging_system_faults + 
                     body_system_faults + safety_system_faults + 
                     intelligent_system_faults)
        
        # 为每个样本添加唯一ID和时间戳
        for i, fault in enumerate(all_faults):
            fault["id"] = f"fault_{i+1:04d}"
            fault["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
            fault["source"] = "generated"
            sample_data.append(fault)
        
        return sample_data
    
    def save_data_to_json(self, data: List[Dict[str, Any]], filename: str = "new_energy_vehicle_faults.json"):
        """保存数据到JSON文件"""
        filepath = self.output_dir / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"数据已保存到: {filepath}")
        return filepath
    
    def save_data_to_txt(self, data: List[Dict[str, Any]], filename: str = "new_energy_vehicle_faults.txt"):
        """保存数据到TXT文件"""
        filepath = self.output_dir / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(f"标题: {item['title']}\n")
                f.write(f"分类: {item['category']}\n")
                f.write(f"故障类型: {item['fault_type']}\n")
                f.write(f"严重程度: {item['severity']}\n")
                f.write(f"标签: {', '.join(item['tags'])}\n")
                f.write(f"内容:\n{item['content']}\n")
                f.write("-" * 80 + "\n\n")
        logger.info(f"数据已保存到: {filepath}")
        return filepath
    
    def collect_data(self):
        """收集新能源汽车故障诊断数据"""
        logger.info("开始收集新能源汽车故障诊断数据...")
        
        # 生成样本数据
        sample_data = self.generate_sample_data()
        
        # 保存为JSON格式
        json_file = self.save_data_to_json(sample_data)
        
        # 保存为TXT格式
        txt_file = self.save_data_to_txt(sample_data)
        
        logger.info(f"数据收集完成！共收集 {len(sample_data)} 条故障诊断数据")
        logger.info(f"JSON文件: {json_file}")
        logger.info(f"TXT文件: {txt_file}")
        
        return sample_data

def main():
    """主函数"""
    collector = NewEnergyVehicleDataCollector()
    data = collector.collect_data()
    
    print(f"\n数据收集完成！")
    print(f"总共收集了 {len(data)} 条新能源汽车故障诊断数据")
    print(f"数据保存在 data/ 目录下")

if __name__ == "__main__":
    main()

