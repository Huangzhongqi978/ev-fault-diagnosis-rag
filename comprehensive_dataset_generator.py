#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新能源汽车故障数据集生成器
生成全面的新能源汽车故障诊断数据集，涵盖各个方面
"""

import json
import os
import pickle
import numpy as np
from datetime import datetime
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ComprehensiveDatasetGenerator:
    def __init__(self):
        self.data_dir = Path("comprehensive_data")
        self.data_dir.mkdir(exist_ok=True)
        
        # 新能源汽车故障分类体系
        self.fault_categories = {
            "动力系统": {
                "电池系统": [
                    "电池包故障", "BMS故障", "电池单体故障", "电池温度异常", 
                    "电池电压异常", "电池容量衰减", "电池绝缘故障", "电池热失控"
                ],
                "电机系统": [
                    "电机本体故障", "电机控制器故障", "电机绕组故障", "电机轴承故障",
                    "电机转子故障", "IGBT模块故障", "电流传感器故障", "电机温度异常"
                ],
                "电控系统": [
                    "整车控制器故障", "DC-DC转换器故障", "高压配电盒故障", 
                    "充电控制器故障", "能量管理系统故障", "CAN通信故障"
                ]
            },
            "充电系统": {
                "充电设备": [
                    "充电桩故障", "充电枪故障", "充电接口故障", "充电线束故障",
                    "充电桩通信故障", "充电桩安全保护故障"
                ],
                "车载充电": [
                    "车载充电机故障", "充电口故障", "充电指示灯故障", 
                    "充电电流异常", "充电电压异常", "充电效率低"
                ]
            },
            "车身系统": {
                "空调系统": [
                    "电动压缩机故障", "空调控制器故障", "温度传感器故障", 
                    "风量控制故障", "热泵系统故障", "制冷剂泄漏"
                ],
                "制动系统": [
                    "电动制动故障", "制动能量回收故障", "制动踏板故障",
                    "制动液泄漏", "制动盘磨损", "制动片故障"
                ],
                "转向系统": [
                    "电动助力转向故障", "转向角传感器故障", "转向电机故障",
                    "转向控制器故障", "转向异响", "转向沉重"
                ]
            },
            "安全系统": {
                "高压安全": [
                    "高压互锁故障", "绝缘监测故障", "碰撞安全系统故障",
                    "高压断电故障", "漏电保护故障", "高压线束故障"
                ],
                "传统安全": [
                    "ABS系统故障", "ESP系统故障", "安全气囊故障", "安全带故障",
                    "胎压监测故障", "倒车雷达故障", "盲区监测故障"
                ]
            },
            "智能系统": {
                "车机系统": [
                    "中控屏故障", "触摸屏故障", "系统卡顿", "系统死机",
                    "应用闪退", "系统更新失败", "蓝牙连接故障"
                ],
                "导航系统": [
                    "GPS定位故障", "导航路线错误", "地图数据错误", "语音导航故障",
                    "实时路况异常", "导航卡顿", "定位漂移"
                ],
                "语音系统": [
                    "语音识别故障", "语音合成故障", "麦克风故障", "扬声器故障",
                    "噪音干扰", "语音指令错误", "语音唤醒失败"
                ],
                "网联系统": [
                    "4G/5G连接故障", "WiFi连接故障", "OTA升级故障", "远程控制故障",
                    "车联网服务故障", "数据同步故障", "账号登录故障"
                ]
            },
            "外观内饰": {
                "外观系统": [
                    "车身钣金故障", "车漆损伤", "玻璃故障", "密封条故障",
                    "灯光系统故障", "雨刷器故障", "后视镜故障"
                ],
                "内饰系统": [
                    "座椅故障", "仪表盘故障", "方向盘故障", "门板故障",
                    "天窗故障", "音响系统故障", "氛围灯故障"
                ]
            }
        }
        
        # 新能源汽车品牌和车型
        self.vehicle_brands = {
            "特斯拉": ["Model 3", "Model Y", "Model S", "Model X"],
            "比亚迪": ["汉EV", "唐EV", "秦PLUS EV", "宋PLUS EV", "海豚", "海豹"],
            "蔚来": ["ES6", "ES7", "ES8", "ET5", "ET7", "EC6"],
            "理想": ["理想ONE", "理想L9", "理想L8", "理想L7"],
            "小鹏": ["P7", "P5", "G3", "G9"],
            "哪吒": ["哪吒V", "哪吒U", "哪吒S", "哪吒GT"],
            "零跑": ["T03", "C11", "C01", "S01"],
            "威马": ["EX5", "EX6", "W6"],
            "极氪": ["001", "009"],
            "岚图": ["FREE", "梦想家"],
            "问界": ["M5", "M7"],
            "阿维塔": ["11", "12"]
        }
        
        # 故障严重程度
        self.severity_levels = ["轻微", "中等", "严重", "危险"]
        
        # 故障现象
        self.symptoms = {
            "功能异常": ["无法启动", "功能失效", "性能下降", "响应异常", "控制失效"],
            "外观异常": ["异响", "振动", "发热", "冒烟", "异味", "漏液"],
            "显示异常": ["故障灯亮", "显示错误", "无显示", "显示异常"],
            "安全异常": ["安全系统动作", "保护功能触发", "紧急停车", "安全警告"]
        }
        
        # 故障原因
        self.causes = {
            "硬件故障": ["部件损坏", "连接松动", "磨损老化", "制造缺陷", "材料问题"],
            "软件故障": ["程序错误", "参数错误", "通信故障", "算法问题"],
            "环境因素": ["温度异常", "湿度影响", "振动冲击", "电磁干扰", "腐蚀"],
            "人为因素": ["操作错误", "维护不当", "安装错误", "使用不当"]
        }
        
        # 诊断方法
        self.diagnostic_methods = {
            "目视检查": ["外观检查", "连接检查", "密封检查", "磨损检查"],
            "功能测试": ["功能测试", "性能测试", "响应测试", "精度测试"],
            "仪器检测": ["万用表检测", "示波器检测", "诊断仪检测", "绝缘测试"],
            "数据分析": ["故障码分析", "数据流分析", "波形分析", "趋势分析"]
        }
        
        # 维修方法
        self.repair_methods = {
            "清洁保养": ["清洁", "润滑", "调整", "校准"],
            "更换维修": ["更换部件", "修复损坏", "重新安装", "重新连接"],
            "软件升级": ["程序升级", "参数调整", "标定校准", "系统重置"],
            "专业维修": ["专业检测", "专业维修", "返厂维修", "技术支援"]
        }

    def generate_fault_case(self, category, subcategory, fault_name, brand, model):
        """生成单个故障案例"""
        fault_id = f"{category[:2]}{subcategory[:2]}{fault_name[:4]}{np.random.randint(1000, 9999)}"
        
        # 随机选择症状、原因、诊断方法、维修方法
        symptom_type = np.random.choice(list(self.symptoms.keys()))
        symptom_list = self.symptoms[symptom_type]
        symptoms = np.random.choice(symptom_list, size=min(np.random.randint(2, 5), len(symptom_list)), replace=False)
        
        cause_type = np.random.choice(list(self.causes.keys()))
        cause_list = self.causes[cause_type]
        causes = np.random.choice(cause_list, size=min(np.random.randint(2, 4), len(cause_list)), replace=False)
        
        diagnostic_method = np.random.choice(list(self.diagnostic_methods.keys()))
        diagnostic_list = self.diagnostic_methods[diagnostic_method]
        diagnostic_steps = np.random.choice(diagnostic_list, size=min(np.random.randint(3, 6), len(diagnostic_list)), replace=False)
        
        repair_method = np.random.choice(list(self.repair_methods.keys()))
        repair_list = self.repair_methods[repair_method]
        repair_steps = np.random.choice(repair_list, size=min(np.random.randint(2, 5), len(repair_list)), replace=False)
        
        severity = np.random.choice(self.severity_levels)
        
        # 生成故障案例内容
        fault_case = {
            "fault_id": fault_id,
            "fault_name": fault_name,
            "category": category,
            "subcategory": subcategory,
            "brand": brand,
            "model": model,
            "severity": severity,
            "symptoms": symptoms.tolist(),
            "causes": causes.tolist(),
            "diagnostic_steps": diagnostic_steps.tolist(),
            "repair_steps": repair_steps.tolist(),
            "prevention_tips": [
                "定期检查维护",
                "正确操作使用",
                "及时处理异常",
                "专业维修保养"
            ],
            "safety_notes": [
                "高压安全注意",
                "专业工具使用",
                "安全防护措施",
                "应急处理程序"
            ],
            "generated_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return fault_case

    def generate_comprehensive_dataset(self, cases_per_fault=50):
        """生成全面的故障数据集"""
        logger.info("开始生成全面的新能源汽车故障数据集...")
        
        all_cases = []
        txt_files = []
        
        for category, subcategories in self.fault_categories.items():
            logger.info(f"生成 {category} 故障案例...")
            
            for subcategory, fault_names in subcategories.items():
                logger.info(f"  生成 {subcategory} 故障案例...")
                
                for fault_name in fault_names:
                    # 为每个故障类型生成多个案例
                    for i in range(cases_per_fault):
                        # 随机选择品牌和车型
                        brand = np.random.choice(list(self.vehicle_brands.keys()))
                        model = np.random.choice(self.vehicle_brands[brand])
                        
                        # 生成故障案例
                        fault_case = self.generate_fault_case(
                            category, subcategory, fault_name, brand, model
                        )
                        all_cases.append(fault_case)
                        
                        # 生成txt格式的故障案例
                        txt_content = self.format_fault_case_to_txt(fault_case)
                        
                        # 保存为txt文件（清理文件名中的特殊字符）
                        import re
                        safe_fault_name = re.sub(r'[<>:"/\\|?*]', '_', fault_name).replace(' ', '_')
                        txt_filename = f"{fault_case['fault_id']}_{safe_fault_name}.txt"
                        txt_filepath = self.data_dir / txt_filename
                        
                        # 确保目录存在
                        txt_filepath.parent.mkdir(parents=True, exist_ok=True)
                        
                        with open(txt_filepath, 'w', encoding='utf-8') as f:
                            f.write(txt_content)
                        
                        txt_files.append({
                            "filepath": str(txt_filepath),
                            "fault_id": fault_case['fault_id'],
                            "category": category,
                            "subcategory": subcategory,
                            "fault_name": fault_name
                        })
        
        # 保存JSON格式的完整数据集
        json_filepath = self.data_dir / "comprehensive_fault_dataset.json"
        with open(json_filepath, 'w', encoding='utf-8') as f:
            json.dump(all_cases, f, ensure_ascii=False, indent=2)
        
        # 保存文件索引
        index_filepath = self.data_dir / "file_index.json"
        with open(index_filepath, 'w', encoding='utf-8') as f:
            json.dump(txt_files, f, ensure_ascii=False, indent=2)
        
        # 生成统计信息
        stats = self.generate_statistics(all_cases)
        stats_filepath = self.data_dir / "dataset_statistics.json"
        with open(stats_filepath, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        logger.info(f"数据集生成完成！")
        logger.info(f"总故障案例数: {len(all_cases)}")
        logger.info(f"txt文件数: {len(txt_files)}")
        logger.info(f"数据保存位置: {self.data_dir}")
        
        return all_cases, txt_files, stats

    def format_fault_case_to_txt(self, fault_case):
        """将故障案例格式化为txt文本"""
        content = f"""标题: {fault_case['fault_name']}
分类: {fault_case['category']}
子分类: {fault_case['subcategory']}
品牌: {fault_case['brand']}
车型: {fault_case['model']}
故障ID: {fault_case['fault_id']}
严重程度: {fault_case['severity']}

故障现象:
"""
        for i, symptom in enumerate(fault_case['symptoms'], 1):
            content += f"{i}. {symptom}\n"
        
        content += f"""
故障原因:
"""
        for i, cause in enumerate(fault_case['causes'], 1):
            content += f"{i}. {cause}\n"
        
        content += f"""
诊断步骤:
"""
        for i, step in enumerate(fault_case['diagnostic_steps'], 1):
            content += f"{i}. {step}\n"
        
        content += f"""
维修步骤:
"""
        for i, step in enumerate(fault_case['repair_steps'], 1):
            content += f"{i}. {step}\n"
        
        content += f"""
预防措施:
"""
        for i, tip in enumerate(fault_case['prevention_tips'], 1):
            content += f"{i}. {tip}\n"
        
        content += f"""
安全注意事项:
"""
        for i, note in enumerate(fault_case['safety_notes'], 1):
            content += f"{i}. {note}\n"
        
        content += f"""
生成时间: {fault_case['generated_time']}
"""
        
        return content

    def generate_statistics(self, all_cases):
        """生成数据集统计信息"""
        stats = {
            "total_cases": len(all_cases),
            "generation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "category_distribution": {},
            "subcategory_distribution": {},
            "brand_distribution": {},
            "severity_distribution": {},
            "fault_types": list(self.fault_categories.keys())
        }
        
        # 统计各类别分布
        for case in all_cases:
            category = case['category']
            subcategory = case['subcategory']
            brand = case['brand']
            severity = case['severity']
            
            stats['category_distribution'][category] = stats['category_distribution'].get(category, 0) + 1
            stats['subcategory_distribution'][subcategory] = stats['subcategory_distribution'].get(subcategory, 0) + 1
            stats['brand_distribution'][brand] = stats['brand_distribution'].get(brand, 0) + 1
            stats['severity_distribution'][severity] = stats['severity_distribution'].get(severity, 0) + 1
        
        return stats

    def build_vector_database(self, txt_files):
        """构建向量数据库"""
        logger.info("开始构建向量数据库...")
        
        try:
            from sentence_transformers import SentenceTransformer
            import faiss
        except ImportError:
            logger.error("请先安装必要的依赖: pip install sentence-transformers faiss-cpu")
            return False
        
        # 加载嵌入模型
        model_name = "BAAI/bge-small-zh-v1.5"
        logger.info(f"加载嵌入模型: {model_name}")
        model = SentenceTransformer(model_name)
        
        # 读取所有txt文件内容
        documents = []
        metadata = []
        
        for file_info in txt_files:
            try:
                with open(file_info['filepath'], 'r', encoding='utf-8') as f:
                    content = f.read()
                    documents.append(content)
                    metadata.append({
                        'filepath': file_info['filepath'],
                        'fault_id': file_info['fault_id'],
                        'category': file_info['category'],
                        'subcategory': file_info['subcategory'],
                        'fault_name': file_info['fault_name']
                    })
            except Exception as e:
                logger.warning(f"读取文件失败 {file_info['filepath']}: {e}")
        
        logger.info(f"成功读取 {len(documents)} 个文档")
        
        # 生成文档嵌入
        logger.info("生成文档嵌入...")
        embeddings = model.encode(documents, show_progress_bar=True)
        
        # 创建FAISS索引
        dimension = embeddings.shape[1]
        logger.info(f"向量维度: {dimension}")
        
        index = faiss.IndexFlatIP(dimension)  # 使用内积相似度
        index.add(embeddings.astype('float32'))
        
        # 保存向量数据库
        vector_db_dir = Path("comprehensive_vector_db")
        vector_db_dir.mkdir(exist_ok=True)
        
        # 保存FAISS索引
        faiss.write_index(index, str(vector_db_dir / "faiss_index.bin"))
        
        # 保存文档和元数据
        with open(vector_db_dir / "documents.pkl", 'wb') as f:
            pickle.dump(documents, f)
        
        with open(vector_db_dir / "metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)
        
        # 保存配置
        config = {
            "model_name": model_name,
            "dimension": dimension,
            "total_vectors": len(documents),
            "index_type": "IndexFlatIP",
            "created_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open(vector_db_dir / "config.json", 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        logger.info(f"向量数据库构建完成！")
        logger.info(f"总文档数: {len(documents)}")
        logger.info(f"向量维度: {dimension}")
        logger.info(f"保存位置: {vector_db_dir}")
        
        return True

def main():
    """主函数"""
    generator = ComprehensiveDatasetGenerator()
    
    # 生成数据集（每个故障类型100个案例）
    logger.info("开始生成全面的新能源汽车故障数据集...")
    all_cases, txt_files, stats = generator.generate_comprehensive_dataset(cases_per_fault=100)
    
    # 构建向量数据库
    logger.info("开始构建向量数据库...")
    success = generator.build_vector_database(txt_files)
    
    if success:
        logger.info("✅ 数据集生成和向量数据库构建完成！")
        logger.info(f"📁 数据集位置: {generator.data_dir}")
        logger.info(f"📊 总故障案例数: {len(all_cases)}")
        logger.info(f"📄 txt文件数: {len(txt_files)}")
        logger.info(f"🗄️ 向量数据库位置: comprehensive_vector_db")
    else:
        logger.error("❌ 向量数据库构建失败！")

if __name__ == "__main__":
    main()
