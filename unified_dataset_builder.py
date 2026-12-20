"""
统一的新能源汽车故障诊断数据集构建器
整合所有数据集功能：综合故障、外观检查、资源收集
"""

import os
import json
import random
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
import logging
from dataclasses import dataclass
from datetime import datetime
import requests
from PIL import Image
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class UnifiedFaultCase:
    """统一的故障案例数据结构"""
    fault_id: str
    fault_code: str
    fault_name: str
    category: str
    subcategory: str
    location: str
    symptoms: List[str]
    causes: List[str]
    solutions: List[str]
    vehicle_info: Dict[str, str]  # brand, model, year
    severity: str
    urgency: str
    cost_level: str
    repair_time: str
    safety_impact: str
    diagnostic_steps: List[str]
    prevention_tips: List[str]
    visual_indicators: List[str] = None
    inspection_methods: List[str] = None
    measurement_data: Dict[str, Any] = None
    image_paths: List[str] = None
    video_paths: List[str] = None
    fault_type: str = "comprehensive"  # comprehensive, appearance, system

class UnifiedEVDatasetBuilder:
    """统一的新能源汽车故障数据集构建器"""
    
    def __init__(self, data_dir: str = "ev_data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        # 故障分类体系
        self.fault_categories = {
            "电池系统": {
                "BMS故障": ["BMS通信异常", "SOC计算错误", "电池管理异常"],
                "电池包故障": ["单体电池异常", "电池组不平衡", "电池包漏液"],
                "充电系统": ["充电故障", "快充异常", "慢充异常", "充电枪故障"]
            },
            "电机系统": {
                "电机故障": ["电机过热", "电机异响", "电机振动", "电机失速"],
                "控制器故障": ["IGBT故障", "控制逻辑异常", "过流保护"],
                "冷却系统": ["水泵故障", "散热器故障", "冷却液泄漏"]
            },
            "电控系统": {
                "VCU故障": ["整车控制器故障", "VCU通信异常", "控制策略错误"],
                "MCU故障": ["电机控制器故障", "MCU通信异常", "控制信号异常"],
                "BMS故障": ["电池管理故障", "BMS通信异常", "保护功能异常"]
            },
            "车身外观": {
                "车身损伤": ["划痕", "凹陷", "裂纹", "变形", "锈蚀"],
                "玻璃故障": ["挡风玻璃裂纹", "侧窗玻璃破损", "天窗故障"],
                "灯光系统": ["大灯故障", "尾灯故障", "转向灯故障", "日间行车灯故障"],
                "轮胎系统": ["轮胎磨损", "轮胎鼓包", "轮胎漏气", "轮毂损伤"]
            },
            "内饰系统": {
                "座椅故障": ["座椅调节故障", "座椅加热故障", "座椅通风故障"],
                "空调系统": ["制冷故障", "制热故障", "风量异常", "异味"],
                "音响系统": ["音响故障", "导航故障", "蓝牙连接故障"]
            }
        }
        
        # 车辆品牌和型号
        self.vehicle_brands = {
            "特斯拉": ["Model S", "Model 3", "Model X", "Model Y"],
            "比亚迪": ["秦EV", "汉EV", "唐EV", "宋EV", "元EV"],
            "蔚来": ["ES8", "ES6", "EC6", "ET7", "ET5"],
            "小鹏": ["P7", "G3", "P5", "G9"],
            "理想": ["理想ONE", "L9", "L8", "L7"],
            "威马": ["EX5", "EX6", "W6"],
            "哪吒": ["U", "V", "S"],
            "零跑": ["T03", "C11", "C01"]
        }
        
        # 故障严重程度
        self.severity_levels = ["低", "中", "高", "严重"]
        
        # 成本等级
        self.cost_levels = ["低", "中", "高", "极高"]
        
        # 维修时间
        self.repair_times = ["30分钟内", "1-2小时", "半天", "1天", "2-3天", "1周以上"]
    
    def generate_unified_dataset(self, num_cases: int = 5000) -> List[UnifiedFaultCase]:
        """生成统一的数据集"""
        logger.info(f"开始生成 {num_cases} 个故障案例...")
        
        fault_cases = []
        
        for i in range(num_cases):
            try:
                # 随机选择故障类型
                fault_type = random.choice(["comprehensive", "appearance", "system"])
                
                if fault_type == "comprehensive":
                    case = self._generate_comprehensive_fault(i)
                elif fault_type == "appearance":
                    case = self._generate_appearance_fault(i)
                else:
                    case = self._generate_system_fault(i)
                
                fault_cases.append(case)
                
                if (i + 1) % 500 == 0:
                    logger.info(f"已生成 {i + 1} 个故障案例")
                    
            except Exception as e:
                logger.error(f"生成第 {i} 个案例时出错: {e}")
                continue
        
        logger.info(f"数据集生成完成，共 {len(fault_cases)} 个案例")
        return fault_cases
    
    def _generate_comprehensive_fault(self, index: int) -> UnifiedFaultCase:
        """生成综合故障案例"""
        # 随机选择故障分类
        category = random.choice(list(self.fault_categories.keys()))
        subcategory = random.choice(list(self.fault_categories[category].keys()))
        fault_names = self.fault_categories[category][subcategory]
        fault_name = random.choice(fault_names)
        
        # 随机选择车辆信息
        brand = random.choice(list(self.vehicle_brands.keys()))
        model = random.choice(self.vehicle_brands[brand])
        year = str(random.randint(2018, 2024))
        
        # 生成故障码
        fault_code = f"{category[:2]}{subcategory[:2]}{index:04d}"
        
        # 生成症状
        symptoms = self._generate_symptoms(category, subcategory)
        
        # 生成原因
        causes = self._generate_causes(category, subcategory)
        
        # 生成解决方案
        solutions = self._generate_solutions(category, subcategory)
        
        # 生成诊断步骤
        diagnostic_steps = self._generate_diagnostic_steps(category, subcategory)
        
        # 生成预防建议
        prevention_tips = self._generate_prevention_tips(category, subcategory)
        
        return UnifiedFaultCase(
            fault_id=f"COMP_{index:06d}",
            fault_code=fault_code,
            fault_name=fault_name,
            category=category,
            subcategory=subcategory,
            location="系统内部",
            symptoms=symptoms,
            causes=causes,
            solutions=solutions,
            vehicle_info={"brand": brand, "model": model, "year": year},
            severity=random.choice(self.severity_levels),
            urgency=random.choice(["低", "中", "高"]),
            cost_level=random.choice(self.cost_levels),
            repair_time=random.choice(self.repair_times),
            safety_impact=random.choice(["无影响", "轻微影响", "严重影响", "危险"]),
            diagnostic_steps=diagnostic_steps,
            prevention_tips=prevention_tips,
            fault_type="comprehensive"
        )
    
    def _generate_appearance_fault(self, index: int) -> UnifiedFaultCase:
        """生成外观故障案例"""
        # 外观故障主要集中在车身外观分类
        category = "车身外观"
        subcategory = random.choice(list(self.fault_categories[category].keys()))
        fault_names = self.fault_categories[category][subcategory]
        fault_name = random.choice(fault_names)
        
        # 随机选择车辆信息
        brand = random.choice(list(self.vehicle_brands.keys()))
        model = random.choice(self.vehicle_brands[brand])
        year = str(random.randint(2018, 2024))
        
        # 生成故障码
        fault_code = f"APP_{index:04d}"
        
        # 生成外观描述
        visual_indicators = self._generate_visual_indicators(subcategory)
        
        # 生成检查方法
        inspection_methods = self._generate_inspection_methods(subcategory)
        
        # 生成测量数据
        measurement_data = self._generate_measurement_data(subcategory)
        
        # 生成症状、原因、解决方案
        symptoms = self._generate_symptoms(category, subcategory)
        causes = self._generate_causes(category, subcategory)
        solutions = self._generate_solutions(category, subcategory)
        
        return UnifiedFaultCase(
            fault_id=f"APP_{index:06d}",
            fault_code=fault_code,
            fault_name=fault_name,
            category=category,
            subcategory=subcategory,
            location=self._get_fault_location(subcategory),
            symptoms=symptoms,
            causes=causes,
            solutions=solutions,
            vehicle_info={"brand": brand, "model": model, "year": year},
            severity=random.choice(self.severity_levels),
            urgency=random.choice(["低", "中", "高"]),
            cost_level=random.choice(self.cost_levels),
            repair_time=random.choice(self.repair_times),
            safety_impact=random.choice(["无影响", "轻微影响", "严重影响", "危险"]),
            diagnostic_steps=self._generate_diagnostic_steps(category, subcategory),
            prevention_tips=self._generate_prevention_tips(category, subcategory),
            visual_indicators=visual_indicators,
            inspection_methods=inspection_methods,
            measurement_data=measurement_data,
            fault_type="appearance"
        )
    
    def _generate_system_fault(self, index: int) -> UnifiedFaultCase:
        """生成系统故障案例"""
        # 系统故障主要集中在电池、电机、电控系统
        system_categories = ["电池系统", "电机系统", "电控系统"]
        category = random.choice(system_categories)
        subcategory = random.choice(list(self.fault_categories[category].keys()))
        fault_names = self.fault_categories[category][subcategory]
        fault_name = random.choice(fault_names)
        
        # 随机选择车辆信息
        brand = random.choice(list(self.vehicle_brands.keys()))
        model = random.choice(self.vehicle_brands[brand])
        year = str(random.randint(2018, 2024))
        
        # 生成故障码
        fault_code = f"SYS_{index:04d}"
        
        # 生成症状、原因、解决方案
        symptoms = self._generate_symptoms(category, subcategory)
        causes = self._generate_causes(category, subcategory)
        solutions = self._generate_solutions(category, subcategory)
        
        return UnifiedFaultCase(
            fault_id=f"SYS_{index:06d}",
            fault_code=fault_code,
            fault_name=fault_name,
            category=category,
            subcategory=subcategory,
            location="系统内部",
            symptoms=symptoms,
            causes=causes,
            solutions=solutions,
            vehicle_info={"brand": brand, "model": model, "year": year},
            severity=random.choice(self.severity_levels),
            urgency=random.choice(["低", "中", "高"]),
            cost_level=random.choice(self.cost_levels),
            repair_time=random.choice(self.repair_times),
            safety_impact=random.choice(["无影响", "轻微影响", "严重影响", "危险"]),
            diagnostic_steps=self._generate_diagnostic_steps(category, subcategory),
            prevention_tips=self._generate_prevention_tips(category, subcategory),
            fault_type="system"
        )
    
    def _generate_symptoms(self, category: str, subcategory: str) -> List[str]:
        """生成故障症状"""
        symptom_templates = {
            "电池系统": [
                "电池电量显示异常", "充电速度变慢", "续航里程下降", 
                "电池温度过高", "充电时出现异常声音", "仪表盘显示电池故障"
            ],
            "电机系统": [
                "电机异响", "加速无力", "电机过热", "车辆抖动", 
                "动力输出不稳定", "电机控制器报警"
            ],
            "电控系统": [
                "系统报警", "功能异常", "通信故障", "控制逻辑错误", 
                "保护功能触发", "系统重启"
            ],
            "车身外观": [
                "外观损伤", "功能异常", "密封不良", "异响", 
                "操作困难", "显示异常"
            ],
            "内饰系统": [
                "功能异常", "操作困难", "显示异常", "异响", 
                "温度异常", "连接故障"
            ]
        }
        
        base_symptoms = symptom_templates.get(category, ["功能异常", "操作困难"])
        return random.sample(base_symptoms, min(3, len(base_symptoms)))
    
    def _generate_causes(self, category: str, subcategory: str) -> List[str]:
        """生成故障原因"""
        cause_templates = {
            "电池系统": [
                "电池老化", "充电器故障", "BMS故障", "电池包损坏", 
                "温度传感器故障", "充电接口故障"
            ],
            "电机系统": [
                "电机老化", "控制器故障", "冷却系统故障", "机械磨损", 
                "电气连接故障", "软件故障"
            ],
            "电控系统": [
                "软件故障", "硬件故障", "通信故障", "传感器故障", 
                "电源故障", "环境因素"
            ],
            "车身外观": [
                "外力损伤", "材料老化", "制造缺陷", "使用磨损", 
                "环境腐蚀", "安装不当"
            ],
            "内饰系统": [
                "机械磨损", "电气故障", "软件故障", "使用不当", 
                "环境因素", "材料老化"
            ]
        }
        
        base_causes = cause_templates.get(category, ["材料老化", "使用磨损"])
        return random.sample(base_causes, min(3, len(base_causes)))
    
    def _generate_solutions(self, category: str, subcategory: str) -> List[str]:
        """生成解决方案"""
        solution_templates = {
            "电池系统": [
                "更换电池包", "维修BMS", "更换充电器", "清洁充电接口", 
                "更新软件", "检查电气连接"
            ],
            "电机系统": [
                "更换电机", "维修控制器", "更换冷却液", "清洁散热器", 
                "检查电气连接", "更新软件"
            ],
            "电控系统": [
                "更新软件", "更换硬件", "检查通信线路", "更换传感器", 
                "检查电源", "重新标定"
            ],
            "车身外观": [
                "钣金修复", "更换部件", "重新喷漆", "调整间隙", 
                "更换密封条", "清洁保养"
            ],
            "内饰系统": [
                "更换部件", "维修电机", "更新软件", "清洁保养", 
                "调整设置", "检查连接"
            ]
        }
        
        base_solutions = solution_templates.get(category, ["更换部件", "维修保养"])
        return random.sample(base_solutions, min(3, len(base_solutions)))
    
    def _generate_diagnostic_steps(self, category: str, subcategory: str) -> List[str]:
        """生成诊断步骤"""
        diagnostic_templates = {
            "电池系统": [
                "检查电池电压", "测试充电功能", "检查BMS状态", 
                "测量电池温度", "检查充电接口", "读取故障码"
            ],
            "电机系统": [
                "检查电机温度", "测试电机性能", "检查控制器状态", 
                "检查冷却系统", "检查电气连接", "读取故障码"
            ],
            "电控系统": [
                "读取故障码", "检查通信状态", "测试传感器", 
                "检查电源电压", "检查软件版本", "功能测试"
            ],
            "车身外观": [
                "目视检查", "测量尺寸", "检查功能", 
                "测试密封性", "检查安装状态", "评估损伤程度"
            ],
            "内饰系统": [
                "功能测试", "检查连接", "检查电源", 
                "软件诊断", "机械检查", "环境测试"
            ]
        }
        
        base_steps = diagnostic_templates.get(category, ["功能测试", "检查连接"])
        return random.sample(base_steps, min(4, len(base_steps)))
    
    def _generate_prevention_tips(self, category: str, subcategory: str) -> List[str]:
        """生成预防建议"""
        prevention_templates = {
            "电池系统": [
                "定期检查电池状态", "避免过度充电", "保持适宜温度", 
                "使用原装充电器", "定期保养", "避免深度放电"
            ],
            "电机系统": [
                "定期检查电机温度", "保持冷却系统清洁", "避免超负荷运行", 
                "定期保养", "检查电气连接", "及时更换磨损部件"
            ],
            "电控系统": [
                "定期更新软件", "保持系统清洁", "避免电磁干扰", 
                "定期检查连接", "及时处理故障", "保持适宜环境"
            ],
            "车身外观": [
                "定期清洁保养", "避免外力损伤", "及时处理小问题", 
                "保持干燥环境", "定期检查", "使用保护用品"
            ],
            "内饰系统": [
                "定期清洁保养", "避免过度使用", "保持适宜环境", 
                "及时处理故障", "定期检查", "正确操作"
            ]
        }
        
        base_tips = prevention_templates.get(category, ["定期保养", "正确使用"])
        return random.sample(base_tips, min(3, len(base_tips)))
    
    def _generate_visual_indicators(self, subcategory: str) -> List[str]:
        """生成视觉指标"""
        visual_templates = {
            "车身损伤": ["划痕", "凹陷", "裂纹", "变形", "锈蚀"],
            "玻璃故障": ["裂纹", "破损", "模糊", "起雾", "脱落"],
            "灯光系统": ["不亮", "闪烁", "亮度不足", "颜色异常", "破损"],
            "轮胎系统": ["磨损", "鼓包", "漏气", "裂纹", "变形"]
        }
        
        return visual_templates.get(subcategory, ["外观异常", "功能异常"])
    
    def _generate_inspection_methods(self, subcategory: str) -> List[str]:
        """生成检查方法"""
        inspection_templates = {
            "车身损伤": ["目视检查", "触摸检查", "测量检查", "功能测试"],
            "玻璃故障": ["目视检查", "触摸检查", "透光检查", "功能测试"],
            "灯光系统": ["功能测试", "亮度测试", "目视检查", "电路检查"],
            "轮胎系统": ["目视检查", "压力测试", "磨损检查", "平衡测试"]
        }
        
        return inspection_templates.get(subcategory, ["目视检查", "功能测试"])
    
    def _generate_measurement_data(self, subcategory: str) -> Dict[str, Any]:
        """生成测量数据"""
        measurement_templates = {
            "车身损伤": {
                "长度": f"{random.uniform(1, 50):.1f}cm",
                "深度": f"{random.uniform(0.1, 5):.1f}mm",
                "面积": f"{random.uniform(1, 100):.1f}cm²"
            },
            "玻璃故障": {
                "裂纹长度": f"{random.uniform(1, 30):.1f}cm",
                "破损面积": f"{random.uniform(1, 50):.1f}cm²",
                "透光率": f"{random.uniform(70, 100):.1f}%"
            },
            "灯光系统": {
                "亮度": f"{random.uniform(100, 1000):.0f}lm",
                "电压": f"{random.uniform(10, 15):.1f}V",
                "电流": f"{random.uniform(1, 10):.1f}A"
            },
            "轮胎系统": {
                "胎压": f"{random.uniform(2.0, 3.5):.1f}bar",
                "磨损深度": f"{random.uniform(1, 8):.1f}mm",
                "温度": f"{random.uniform(20, 80):.1f}°C"
            }
        }
        
        return measurement_templates.get(subcategory, {
            "数值1": f"{random.uniform(1, 100):.1f}",
            "数值2": f"{random.uniform(1, 100):.1f}"
        })
    
    def _get_fault_location(self, subcategory: str) -> str:
        """获取故障位置"""
        location_map = {
            "车身损伤": "车身表面",
            "玻璃故障": "车窗玻璃",
            "灯光系统": "车灯位置",
            "轮胎系统": "轮胎位置"
        }
        
        return location_map.get(subcategory, "车辆外部")
    
    def create_qa_pairs(self, fault_cases: List[UnifiedFaultCase]) -> List[Dict[str, Any]]:
        """创建问答对"""
        logger.info("开始创建问答对...")
        
        qa_pairs = []
        
        for case in fault_cases:
            # 基础问题
            basic_questions = [
                f"什么是{case.fault_name}？",
                f"{case.fault_name}的症状有哪些？",
                f"{case.fault_name}的原因是什么？",
                f"如何解决{case.fault_name}？",
                f"如何预防{case.fault_name}？"
            ]
            
            # 详细问题
            detailed_questions = [
                f"{case.vehicle_info['brand']} {case.vehicle_info['model']}出现{case.fault_name}应该如何处理？",
                f"故障码{case.fault_code}代表什么故障？",
                f"{case.fault_name}的严重程度如何？",
                f"{case.fault_name}需要多长时间维修？",
                f"{case.fault_name}的维修成本如何？"
            ]
            
            # 诊断问题
            diagnostic_questions = [
                f"如何诊断{case.fault_name}？",
                f"{case.fault_name}的诊断步骤是什么？",
                f"诊断{case.fault_name}需要哪些工具？",
                f"{case.fault_name}的诊断注意事项有哪些？"
            ]
            
            all_questions = basic_questions + detailed_questions + diagnostic_questions
            
            for question in all_questions:
                answer = self._generate_answer(question, case)
                
                qa_pair = {
                    "question": question,
                    "answer": answer,
                    "fault_id": case.fault_id,
                    "fault_code": case.fault_code,
                    "fault_name": case.fault_name,
                    "category": case.category,
                    "subcategory": case.subcategory,
                    "fault_type": case.fault_type,
                    "vehicle_info": case.vehicle_info,
                    "severity": case.severity,
                    "metadata": {
                        "symptoms": case.symptoms,
                        "causes": case.causes,
                        "solutions": case.solutions,
                        "diagnostic_steps": case.diagnostic_steps,
                        "prevention_tips": case.prevention_tips
                    }
                }
                
                qa_pairs.append(qa_pair)
        
        logger.info(f"问答对创建完成，共 {len(qa_pairs)} 对")
        return qa_pairs
    
    def _generate_answer(self, question: str, case: UnifiedFaultCase) -> str:
        """生成答案"""
        if "什么是" in question:
            return f"{case.fault_name}是{case.category}中的{case.subcategory}故障，主要表现为{', '.join(case.symptoms)}。"
        
        elif "症状" in question:
            return f"{case.fault_name}的主要症状包括：{', '.join(case.symptoms)}。"
        
        elif "原因" in question:
            return f"{case.fault_name}的可能原因有：{', '.join(case.causes)}。"
        
        elif "解决" in question or "处理" in question:
            return f"{case.fault_name}的解决方案包括：{', '.join(case.solutions)}。"
        
        elif "预防" in question:
            return f"预防{case.fault_name}的建议：{', '.join(case.prevention_tips)}。"
        
        elif "诊断" in question:
            return f"诊断{case.fault_name}的步骤：{', '.join(case.diagnostic_steps)}。"
        
        elif "严重程度" in question:
            return f"{case.fault_name}的严重程度为{case.severity}，安全影响为{case.safety_impact}。"
        
        elif "维修时间" in question:
            return f"{case.fault_name}的预计维修时间为{case.repair_time}。"
        
        elif "成本" in question:
            return f"{case.fault_name}的维修成本等级为{case.cost_level}。"
        
        else:
            return f"关于{case.fault_name}：症状包括{', '.join(case.symptoms)}，原因可能是{', '.join(case.causes)}，解决方案有{', '.join(case.solutions)}。"
    
    def save_unified_dataset(self, fault_cases: List[UnifiedFaultCase], qa_pairs: List[Dict[str, Any]]):
        """保存统一数据集"""
        logger.info("保存统一数据集...")
        
        # 保存故障案例
        cases_data = []
        for case in fault_cases:
            case_dict = {
                "fault_id": case.fault_id,
                "fault_code": case.fault_code,
                "fault_name": case.fault_name,
                "category": case.category,
                "subcategory": case.subcategory,
                "location": case.location,
                "symptoms": case.symptoms,
                "causes": case.causes,
                "solutions": case.solutions,
                "vehicle_info": case.vehicle_info,
                "severity": case.severity,
                "urgency": case.urgency,
                "cost_level": case.cost_level,
                "repair_time": case.repair_time,
                "safety_impact": case.safety_impact,
                "diagnostic_steps": case.diagnostic_steps,
                "prevention_tips": case.prevention_tips,
                "visual_indicators": case.visual_indicators,
                "inspection_methods": case.inspection_methods,
                "measurement_data": case.measurement_data,
                "fault_type": case.fault_type
            }
            cases_data.append(case_dict)
        
        # 保存到文件
        cases_file = os.path.join(self.data_dir, "unified_fault_cases.json")
        with open(cases_file, 'w', encoding='utf-8') as f:
            json.dump(cases_data, f, ensure_ascii=False, indent=2)
        
        # 保存问答对
        qa_file = os.path.join(self.data_dir, "unified_qa_pairs.json")
        with open(qa_file, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, ensure_ascii=False, indent=2)
        
        # 生成统计报告
        self._generate_statistics_report(fault_cases, qa_pairs)
        
        logger.info(f"数据集保存完成：")
        logger.info(f"- 故障案例: {cases_file}")
        logger.info(f"- 问答对: {qa_file}")
    
    def _generate_statistics_report(self, fault_cases: List[UnifiedFaultCase], qa_pairs: List[Dict[str, Any]]):
        """生成统计报告"""
        report = {
            "dataset_info": {
                "total_cases": len(fault_cases),
                "total_qa_pairs": len(qa_pairs),
                "generation_time": datetime.now().isoformat()
            },
            "category_distribution": {},
            "brand_distribution": {},
            "severity_distribution": {},
            "fault_type_distribution": {}
        }
        
        # 统计分类分布
        for case in fault_cases:
            category = case.category
            report["category_distribution"][category] = report["category_distribution"].get(category, 0) + 1
            
            brand = case.vehicle_info["brand"]
            report["brand_distribution"][brand] = report["brand_distribution"].get(brand, 0) + 1
            
            severity = case.severity
            report["severity_distribution"][severity] = report["severity_distribution"].get(severity, 0) + 1
            
            fault_type = case.fault_type
            report["fault_type_distribution"][fault_type] = report["fault_type_distribution"].get(fault_type, 0) + 1
        
        # 保存报告
        report_file = os.path.join(self.data_dir, "dataset_statistics.json")
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        logger.info(f"统计报告已保存: {report_file}")

def main():
    """主函数"""
    print("=" * 60)
    print("统一的新能源汽车故障诊断数据集构建器")
    print("=" * 60)
    
    # 创建构建器
    builder = UnifiedEVDatasetBuilder("ev_data")
    
    # 生成数据集
    print("开始生成数据集...")
    fault_cases = builder.generate_unified_dataset(num_cases=5000)
    
    # 创建问答对
    print("创建问答对...")
    qa_pairs = builder.create_qa_pairs(fault_cases)
    
    # 保存数据集
    print("保存数据集...")
    builder.save_unified_dataset(fault_cases, qa_pairs)
    
    print("=" * 60)
    print("数据集构建完成！")
    print(f"故障案例数量: {len(fault_cases)}")
    print(f"问答对数量: {len(qa_pairs)}")
    print("=" * 60)

if __name__ == "__main__":
    main()

