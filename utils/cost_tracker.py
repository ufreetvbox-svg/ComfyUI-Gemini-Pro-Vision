"""
成本追踪器 - 监控和计算Gemini API使用成本
"""

import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import os
from pathlib import Path


@dataclass
class CostRecord:
    """成本记录"""
    timestamp: float
    operation: str
    model: str
    cost: float
    details: Dict = field(default_factory=dict)


class CostTracker:
    """成本追踪器"""
    
    # Gemini API定价（美元）- 基于2024年最新定价
    PRICING = {
        "gemini-2.0-flash-exp": {
            "input_1k_tokens": 0.075,
            "output_1k_tokens": 0.30,
            "image_generation": 0.039,
            "image_edit": 0.025,
            "image_analysis": 0.015
        },
        "gemini-pro-vision": {
            "input_1k_tokens": 0.25,
            "output_1k_tokens": 0.50,
            "image_generation": 0.050,
            "image_edit": 0.035,
            "image_analysis": 0.020
        },
        "gemini-1.5-flash": {
            "input_1k_tokens": 0.035,
            "output_1k_tokens": 0.14,
            "image_generation": 0.030,
            "image_edit": 0.020,
            "image_analysis": 0.012
        },
        "gemini-1.5-pro": {
            "input_1k_tokens": 0.125,
            "output_1k_tokens": 0.375,
            "image_generation": 0.045,
            "image_edit": 0.030,
            "image_analysis": 0.018
        }
    }
    
    def __init__(self, storage_path: Optional[str] = None):
        """
        初始化成本追踪器
        
        Args:
            storage_path: 成本记录存储路径
        """
        self.storage_path = storage_path or os.path.join(os.getcwd(), ".gemini_cost_tracking")
        self.records: List[CostRecord] = []
        self.daily_budgets: Dict[str, float] = {}  # 日期 -> 预算
        self.monthly_budgets: Dict[str, float] = {}  # 月份 -> 预算
        
        # 创建存储目录
        Path(self.storage_path).mkdir(parents=True, exist_ok=True)
        
        # 加载历史记录
        self.load_records()
    
    def calculate_generation_cost(
        self, 
        model: str, 
        image_count: int = 1,
        prompt_tokens: int = 100,
        response_tokens: int = 50
    ) -> float:
        """
        计算图像生成成本
        
        Args:
            model: 模型名称
            image_count: 生成图像数量
            prompt_tokens: 输入token数量
            response_tokens: 响应token数量
            
        Returns:
            成本（美元）
        """
        if model not in self.PRICING:
            model = "gemini-2.0-flash-exp"  # 默认模型
        
        pricing = self.PRICING[model]
        
        # 计算token成本
        input_cost = (prompt_tokens / 1000) * pricing["input_1k_tokens"]
        output_cost = (response_tokens / 1000) * pricing["output_1k_tokens"]
        
        # 计算图像生成成本
        image_cost = image_count * pricing["image_generation"]
        
        total_cost = input_cost + output_cost + image_cost
        
        # 记录成本
        self.add_record(
            operation="image_generation",
            model=model,
            cost=total_cost,
            details={
                "image_count": image_count,
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "input_cost": input_cost,
                "output_cost": output_cost,
                "image_cost": image_cost
            }
        )
        
        return total_cost
    
    def calculate_edit_cost(
        self,
        model: str,
        operation: str = "regional_edit",
        prompt_tokens: int = 150,
        response_tokens: int = 30
    ) -> float:
        """
        计算图像编辑成本
        
        Args:
            model: 模型名称
            operation: 编辑操作类型
            prompt_tokens: 输入token数量
            response_tokens: 响应token数量
            
        Returns:
            成本（美元）
        """
        if model not in self.PRICING:
            model = "gemini-2.0-flash-exp"
        
        pricing = self.PRICING[model]
        
        # 计算token成本
        input_cost = (prompt_tokens / 1000) * pricing["input_1k_tokens"]
        output_cost = (response_tokens / 1000) * pricing["output_1k_tokens"]
        
        # 计算编辑成本
        edit_cost = pricing["image_edit"]
        
        # 复杂操作成本调整
        complexity_multiplier = {
            "inpaint": 1.0,
            "regional_edit": 1.2,
            "bg_replace": 1.5,
            "object_add": 1.3,
            "object_remove": 1.1,
            "enhance": 0.8
        }
        
        edit_cost *= complexity_multiplier.get(operation, 1.0)
        
        total_cost = input_cost + output_cost + edit_cost
        
        # 记录成本
        self.add_record(
            operation="image_edit",
            model=model,
            cost=total_cost,
            details={
                "edit_operation": operation,
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "input_cost": input_cost,
                "output_cost": output_cost,
                "edit_cost": edit_cost
            }
        )
        
        return total_cost
    
    def calculate_analysis_cost(
        self,
        model: str,
        analysis_type: str = "comprehensive",
        prompt_tokens: int = 200,
        response_tokens: int = 500
    ) -> float:
        """
        计算图像分析成本
        
        Args:
            model: 模型名称
            analysis_type: 分析类型
            prompt_tokens: 输入token数量
            response_tokens: 响应token数量
            
        Returns:
            成本（美元）
        """
        if model not in self.PRICING:
            model = "gemini-pro-vision"  # 分析默认使用vision模型
        
        pricing = self.PRICING[model]
        
        # 计算token成本
        input_cost = (prompt_tokens / 1000) * pricing["input_1k_tokens"]
        output_cost = (response_tokens / 1000) * pricing["output_1k_tokens"]
        
        # 计算分析成本
        analysis_cost = pricing["image_analysis"]
        
        # 分析复杂度调整
        complexity_multiplier = {
            "scene_description": 0.8,
            "object_detection": 1.0,
            "emotion_analysis": 1.1,
            "aesthetic_score": 1.2,
            "composition_analysis": 1.3,
            "color_analysis": 0.9,
            "comprehensive": 1.5
        }
        
        analysis_cost *= complexity_multiplier.get(analysis_type, 1.0)
        
        total_cost = input_cost + output_cost + analysis_cost
        
        # 记录成本
        self.add_record(
            operation="image_analysis",
            model=model,
            cost=total_cost,
            details={
                "analysis_type": analysis_type,
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "input_cost": input_cost,
                "output_cost": output_cost,
                "analysis_cost": analysis_cost
            }
        )
        
        return total_cost
    
    def add_record(self, operation: str, model: str, cost: float, details: Dict = None):
        """添加成本记录"""
        record = CostRecord(
            timestamp=time.time(),
            operation=operation,
            model=model,
            cost=cost,
            details=details or {}
        )
        self.records.append(record)
        self.save_records()
    
    def get_daily_cost(self, date: Optional[datetime] = None) -> float:
        """获取指定日期的总成本"""
        if date is None:
            date = datetime.now()
        
        start_of_day = date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_of_day = start_of_day + timedelta(days=1)
        
        daily_cost = 0.0
        for record in self.records:
            record_time = datetime.fromtimestamp(record.timestamp)
            if start_of_day <= record_time < end_of_day:
                daily_cost += record.cost
        
        return daily_cost
    
    def get_monthly_cost(self, year: int = None, month: int = None) -> float:
        """获取指定月份的总成本"""
        if year is None or month is None:
            now = datetime.now()
            year = year or now.year
            month = month or now.month
        
        start_of_month = datetime(year, month, 1)
        if month == 12:
            end_of_month = datetime(year + 1, 1, 1)
        else:
            end_of_month = datetime(year, month + 1, 1)
        
        monthly_cost = 0.0
        for record in self.records:
            record_time = datetime.fromtimestamp(record.timestamp)
            if start_of_month <= record_time < end_of_month:
                monthly_cost += record.cost
        
        return monthly_cost
    
    def set_daily_budget(self, budget: float, date: Optional[datetime] = None):
        """设置日预算"""
        if date is None:
            date = datetime.now()
        
        date_str = date.strftime("%Y-%m-%d")
        self.daily_budgets[date_str] = budget
        self.save_budgets()
    
    def set_monthly_budget(self, budget: float, year: int = None, month: int = None):
        """设置月预算"""
        if year is None or month is None:
            now = datetime.now()
            year = year or now.year
            month = month or now.month
        
        month_str = f"{year}-{month:02d}"
        self.monthly_budgets[month_str] = budget
        self.save_budgets()
    
    def check_budget_limits(self) -> Dict[str, bool]:
        """检查预算限制"""
        now = datetime.now()
        daily_exceeded = False
        monthly_exceeded = False
        
        # 检查日预算
        date_str = now.strftime("%Y-%m-%d")
        if date_str in self.daily_budgets:
            daily_cost = self.get_daily_cost(now)
            daily_exceeded = daily_cost >= self.daily_budgets[date_str]
        
        # 检查月预算
        month_str = now.strftime("%Y-%m")
        if month_str in self.monthly_budgets:
            monthly_cost = self.get_monthly_cost(now.year, now.month)
            monthly_exceeded = monthly_cost >= self.monthly_budgets[month_str]
        
        return {
            "daily_exceeded": daily_exceeded,
            "monthly_exceeded": monthly_exceeded,
            "any_exceeded": daily_exceeded or monthly_exceeded
        }
    
    def get_cost_summary(self, days: int = 30) -> Dict:
        """获取成本汇总"""
        now = datetime.now()
        start_date = now - timedelta(days=days)
        
        # 过滤指定时间范围的记录
        period_records = [
            record for record in self.records
            if datetime.fromtimestamp(record.timestamp) >= start_date
        ]
        
        # 计算汇总统计
        total_cost = sum(record.cost for record in period_records)
        operation_costs = {}
        model_costs = {}
        daily_costs = {}
        
        for record in period_records:
            # 按操作类型统计
            if record.operation not in operation_costs:
                operation_costs[record.operation] = 0
            operation_costs[record.operation] += record.cost
            
            # 按模型统计
            if record.model not in model_costs:
                model_costs[record.model] = 0
            model_costs[record.model] += record.cost
            
            # 按日期统计
            date_str = datetime.fromtimestamp(record.timestamp).strftime("%Y-%m-%d")
            if date_str not in daily_costs:
                daily_costs[date_str] = 0
            daily_costs[date_str] += record.cost
        
        return {
            "period_days": days,
            "total_cost": total_cost,
            "average_daily_cost": total_cost / days if days > 0 else 0,
            "operation_breakdown": operation_costs,
            "model_breakdown": model_costs,
            "daily_breakdown": daily_costs,
            "record_count": len(period_records)
        }
    
    def estimate_operation_cost(
        self,
        operation: str,
        model: str = "gemini-2.0-flash-exp",
        **kwargs
    ) -> float:
        """估算操作成本（不记录）"""
        if operation == "image_generation":
            return self._estimate_generation_cost(model, **kwargs)
        elif operation == "image_edit":
            return self._estimate_edit_cost(model, **kwargs)
        elif operation == "image_analysis":
            return self._estimate_analysis_cost(model, **kwargs)
        else:
            return 0.0
    
    def _estimate_generation_cost(self, model: str, **kwargs) -> float:
        """估算生成成本"""
        image_count = kwargs.get("image_count", 1)
        prompt_tokens = kwargs.get("prompt_tokens", 100)
        response_tokens = kwargs.get("response_tokens", 50)
        
        if model not in self.PRICING:
            model = "gemini-2.0-flash-exp"
        
        pricing = self.PRICING[model]
        input_cost = (prompt_tokens / 1000) * pricing["input_1k_tokens"]
        output_cost = (response_tokens / 1000) * pricing["output_1k_tokens"]
        image_cost = image_count * pricing["image_generation"]
        
        return input_cost + output_cost + image_cost
    
    def _estimate_edit_cost(self, model: str, **kwargs) -> float:
        """估算编辑成本"""
        operation = kwargs.get("operation", "regional_edit")
        prompt_tokens = kwargs.get("prompt_tokens", 150)
        response_tokens = kwargs.get("response_tokens", 30)
        
        if model not in self.PRICING:
            model = "gemini-2.0-flash-exp"
        
        pricing = self.PRICING[model]
        input_cost = (prompt_tokens / 1000) * pricing["input_1k_tokens"]
        output_cost = (response_tokens / 1000) * pricing["output_1k_tokens"]
        
        complexity_multiplier = {
            "inpaint": 1.0, "regional_edit": 1.2, "bg_replace": 1.5,
            "object_add": 1.3, "object_remove": 1.1, "enhance": 0.8
        }
        
        edit_cost = pricing["image_edit"] * complexity_multiplier.get(operation, 1.0)
        
        return input_cost + output_cost + edit_cost
    
    def _estimate_analysis_cost(self, model: str, **kwargs) -> float:
        """估算分析成本"""
        analysis_type = kwargs.get("analysis_type", "comprehensive")
        prompt_tokens = kwargs.get("prompt_tokens", 200)
        response_tokens = kwargs.get("response_tokens", 500)
        
        if model not in self.PRICING:
            model = "gemini-pro-vision"
        
        pricing = self.PRICING[model]
        input_cost = (prompt_tokens / 1000) * pricing["input_1k_tokens"]
        output_cost = (response_tokens / 1000) * pricing["output_1k_tokens"]
        
        complexity_multiplier = {
            "scene_description": 0.8, "object_detection": 1.0, "emotion_analysis": 1.1,
            "aesthetic_score": 1.2, "composition_analysis": 1.3, "color_analysis": 0.9,
            "comprehensive": 1.5
        }
        
        analysis_cost = pricing["image_analysis"] * complexity_multiplier.get(analysis_type, 1.0)
        
        return input_cost + output_cost + analysis_cost
    
    def save_records(self):
        """保存记录到文件"""
        records_file = os.path.join(self.storage_path, "cost_records.json")
        data = [
            {
                "timestamp": record.timestamp,
                "operation": record.operation,
                "model": record.model,
                "cost": record.cost,
                "details": record.details
            }
            for record in self.records
        ]
        
        with open(records_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load_records(self):
        """从文件加载记录"""
        records_file = os.path.join(self.storage_path, "cost_records.json")
        if os.path.exists(records_file):
            try:
                with open(records_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                self.records = [
                    CostRecord(
                        timestamp=item["timestamp"],
                        operation=item["operation"],
                        model=item["model"],
                        cost=item["cost"],
                        details=item.get("details", {})
                    )
                    for item in data
                ]
            except Exception as e:
                print(f"加载成本记录失败: {e}")
                self.records = []
    
    def save_budgets(self):
        """保存预算设置"""
        budgets_file = os.path.join(self.storage_path, "budgets.json")
        data = {
            "daily_budgets": self.daily_budgets,
            "monthly_budgets": self.monthly_budgets
        }
        
        with open(budgets_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load_budgets(self):
        """加载预算设置"""
        budgets_file = os.path.join(self.storage_path, "budgets.json")
        if os.path.exists(budgets_file):
            try:
                with open(budgets_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                self.daily_budgets = data.get("daily_budgets", {})
                self.monthly_budgets = data.get("monthly_budgets", {})
            except Exception as e:
                print(f"加载预算设置失败: {e}")
                self.daily_budgets = {}
                self.monthly_budgets = {}
    
    def export_records(self, filepath: str, format: str = "json"):
        """导出成本记录"""
        if format == "json":
            self.save_records()
            import shutil
            shutil.copy(
                os.path.join(self.storage_path, "cost_records.json"),
                filepath
            )
        elif format == "csv":
            import csv
            with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = ['timestamp', 'date', 'operation', 'model', 'cost']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                for record in self.records:
                    writer.writerow({
                        'timestamp': record.timestamp,
                        'date': datetime.fromtimestamp(record.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
                        'operation': record.operation,
                        'model': record.model,
                        'cost': record.cost
                    })
    
    def clear_old_records(self, days: int = 90):
        """清理旧记录"""
        cutoff_time = time.time() - (days * 24 * 3600)
        self.records = [
            record for record in self.records
            if record.timestamp > cutoff_time
        ]
        self.save_records()
    
    def __str__(self) -> str:
        """字符串表示"""
        summary = self.get_cost_summary(30)
        return f"CostTracker(total_30d=${summary['total_cost']:.4f}, records={summary['record_count']})"