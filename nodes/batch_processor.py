"""
ComfyUI-Gemini-Pro-Vision 批量处理模块
支持批量图像生成、编辑、分析等操作

核心功能：
- 批量生成 (Batch Generation)
- 批量编辑 (Batch Editing)
- 批量风格迁移 (Batch Style Transfer)
- 进度监控 (Progress Monitoring)
- 错误处理 (Error Handling)
- 结果管理 (Result Management)
"""

import torch
import numpy as np
from PIL import Image
import os
import json
import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Tuple, Dict, Any, List, Union
from dataclasses import dataclass, asdict

from ..utils.gemini_client import GeminiBaseNode, GeminiClient
from ..utils.cost_tracker import CostTracker
from ..utils.quality_controller import QualityController
from ..utils.cache_manager import CacheManager

@dataclass
class BatchJob:
    """批量作业定义"""
    job_id: str
    operation_type: str
    parameters: Dict[str, Any]
    input_data: Any
    status: str = "pending"  # pending, running, completed, failed
    progress: float = 0.0
    result: Any = None
    error_message: str = ""
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    estimated_cost: float = 0.0

@dataclass
class BatchProgress:
    """批量处理进度"""
    total_jobs: int
    completed_jobs: int
    failed_jobs: int
    running_jobs: int
    pending_jobs: int
    overall_progress: float
    estimated_total_cost: float
    actual_cost: float
    start_time: float
    estimated_completion_time: Optional[float] = None

class GeminiBatchProcessor(GeminiBaseNode):
    """
    Gemini批量处理节点
    支持大规模批量操作和进度监控
    """
    
    # 批量操作类型
    BATCH_OPERATIONS = [
        "batch_generate",       # 批量生成
        "batch_edit",          # 批量编辑
        "batch_style_transfer", # 批量风格迁移
        "batch_analyze",       # 批量分析
        "batch_fusion",        # 批量融合
        "batch_transfer",      # 批量迁移
        "batch_enhance",       # 批量增强
        "batch_convert"        # 批量转换
    ]
    
    # 并发模式
    CONCURRENCY_MODES = [
        "sequential",    # 顺序处理
        "parallel_2",    # 2个并发
        "parallel_4",    # 4个并发
        "parallel_8",    # 8个并发
        "adaptive"       # 自适应并发
    ]
    
    # 错误处理策略
    ERROR_STRATEGIES = [
        "stop_on_error",     # 遇错停止
        "skip_errors",       # 跳过错误
        "retry_failed",      # 重试失败
        "log_and_continue"   # 记录并继续
    ]
    
    # 输出格式
    OUTPUT_FORMATS = [
        "images_only",    # 仅图像
        "with_metadata",  # 包含元数据
        "detailed_report", # 详细报告
        "zip_archive"     # 压缩包
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "batch_operation": (cls.BATCH_OPERATIONS, {"default": "batch_generate"}),
                "operation_prompt": ("STRING", {
                    "multiline": True,
                    "default": "批量处理操作描述",
                    "placeholder": "描述要执行的批量操作"
                }),
                "batch_size": ("INT", {
                    "default": 4,
                    "min": 1,
                    "max": 32,
                    "step": 1
                }),
                "concurrency_mode": (cls.CONCURRENCY_MODES, {"default": "parallel_4"}),
                "error_strategy": (cls.ERROR_STRATEGIES, {"default": "skip_errors"})
            },
            "optional": {
                "input_images": ("IMAGE",),
                "prompt_list": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "每行一个提示词，用于批量生成"
                }),
                "parameter_variations": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "参数变化，JSON格式"
                }),
                "style_references": ("IMAGE",),
                "batch_config": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "批量配置，JSON格式"
                }),
                "output_format": (cls.OUTPUT_FORMATS, {"default": "with_metadata"}),
                "save_intermediates": ("BOOLEAN", {"default": False}),
                "quality_filter": ("BOOLEAN", {"default": True}),
                "cost_limit": ("FLOAT", {
                    "default": 10.0,
                    "min": 0.0,
                    "max": 1000.0,
                    "step": 0.1
                }),
                "max_retry_attempts": ("INT", {
                    "default": 2,
                    "min": 0,
                    "max": 5,
                    "step": 1
                }),
                "progress_callback": ("STRING", {"default": ""}),
                "output_directory": ("STRING", {
                    "default": "",
                    "placeholder": "输出目录路径（可选）"
                }),
                "api_key": ("STRING", {"default": ""}),
                "custom_model": ("STRING", {"default": "gemini-2.0-flash-exp"})
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("batch_results", "batch_summary", "total_cost", "progress_report", "job_metadata")
    
    FUNCTION = "process_batch"
    CATEGORY = "🌟 Gemini Nodes"

    def __init__(self):
        super().__init__()
        self.cache_manager = CacheManager()
        self.batch_jobs: Dict[str, BatchJob] = {}
        self.current_batch_id: Optional[str] = None
        self.progress_callback = None
        self._stop_processing = False

    def process_batch(self, batch_operation: str = "batch_generate", 
                     operation_prompt: str = "", batch_size: int = 4,
                     concurrency_mode: str = "parallel_4", 
                     error_strategy: str = "skip_errors", **kwargs):
        """
        主要的批量处理方法
        """
        try:
            # 生成批量作业ID
            batch_id = self.generate_batch_id()
            self.current_batch_id = batch_id
            
            # 预处理批量输入
            processed_inputs = self.preprocess_batch_inputs(
                batch_operation=batch_operation,
                operation_prompt=operation_prompt,
                batch_size=batch_size,
                concurrency_mode=concurrency_mode,
                error_strategy=error_strategy,
                **kwargs
            )
            
            # 创建批量作业
            batch_jobs = self.create_batch_jobs(processed_inputs, batch_id)
            
            # 估算总成本
            estimated_total_cost = self.estimate_batch_cost(batch_jobs)
            
            # 检查成本限制
            cost_limit = kwargs.get("cost_limit", 10.0)
            if estimated_total_cost > cost_limit:
                return self.create_error_output(
                    f"估算成本 ${estimated_total_cost:.2f} 超过限制 ${cost_limit:.2f}"
                )
            
            print(f"🚀 开始批量处理 - 任务数量: {len(batch_jobs)}, 估算成本: ${estimated_total_cost:.2f}")
            
            # 执行批量处理
            batch_results = self.execute_batch_processing(
                batch_jobs, processed_inputs, batch_id
            )
            
            # 生成批量报告
            batch_report = self.generate_batch_report(batch_results, batch_id)
            
            return self.format_batch_output(batch_results, batch_report, estimated_total_cost)
            
        except Exception as e:
            print(f"❌ 批量处理失败: {str(e)}")
            return self.create_error_output(str(e))

    def preprocess_batch_inputs(self, batch_operation: str, operation_prompt: str,
                               batch_size: int, concurrency_mode: str,
                               error_strategy: str, **kwargs) -> Dict[str, Any]:
        """预处理批量输入"""
        
        # 处理输入图像
        input_images = kwargs.get("input_images")
        processed_images = []
        
        if input_images is not None:
            if isinstance(input_images, torch.Tensor):
                if input_images.dim() == 4:
                    # 批量图像
                    for i in range(input_images.shape[0]):
                        processed_images.append(self.tensor_to_pil(input_images[i]))
                else:
                    # 单张图像
                    processed_images.append(self.tensor_to_pil(input_images))
            else:
                processed_images = [input_images] if not isinstance(input_images, list) else input_images
        
        # 处理提示词列表
        prompt_list = kwargs.get("prompt_list", "")
        prompts = []
        if prompt_list.strip():
            prompts = [p.strip() for p in prompt_list.strip().split("\n") if p.strip()]
        
        # 如果没有提示词列表，使用操作提示词生成批量
        if not prompts and batch_operation == "batch_generate":
            prompts = [operation_prompt] * batch_size
        
        # 处理参数变化
        parameter_variations = self.parse_parameter_variations(kwargs.get("parameter_variations", ""))
        
        # 处理批量配置
        batch_config = self.parse_batch_config(kwargs.get("batch_config", ""))
        
        # 处理风格参考图像
        style_references = kwargs.get("style_references")
        processed_style_refs = []
        if style_references is not None:
            if isinstance(style_references, torch.Tensor):
                if style_references.dim() == 4:
                    for i in range(style_references.shape[0]):
                        processed_style_refs.append(self.tensor_to_pil(style_references[i]))
                else:
                    processed_style_refs.append(self.tensor_to_pil(style_references))
        
        # 确定并发数量
        max_workers = self.get_max_workers(concurrency_mode)
        
        return {
            "batch_operation": batch_operation,
            "operation_prompt": operation_prompt,
            "batch_size": batch_size,
            "input_images": processed_images,
            "prompts": prompts,
            "parameter_variations": parameter_variations,
            "batch_config": batch_config,
            "style_references": processed_style_refs,
            "concurrency_mode": concurrency_mode,
            "max_workers": max_workers,
            "error_strategy": error_strategy,
            "output_format": kwargs.get("output_format", "with_metadata"),
            "save_intermediates": kwargs.get("save_intermediates", False),
            "quality_filter": kwargs.get("quality_filter", True),
            "cost_limit": kwargs.get("cost_limit", 10.0),
            "max_retry_attempts": kwargs.get("max_retry_attempts", 2),
            "output_directory": kwargs.get("output_directory", ""),
            "api_key": kwargs.get("api_key"),
            "custom_model": kwargs.get("custom_model", "gemini-2.0-flash-exp")
        }

    def create_batch_jobs(self, inputs: Dict[str, Any], batch_id: str) -> List[BatchJob]:
        """创建批量作业"""
        
        batch_jobs = []
        batch_operation = inputs["batch_operation"]
        
        if batch_operation == "batch_generate":
            # 批量生成作业
            prompts = inputs["prompts"]
            variations = inputs["parameter_variations"]
            
            for i, prompt in enumerate(prompts):
                job_params = {
                    "prompt": prompt,
                    "operation_prompt": inputs["operation_prompt"],
                    "custom_model": inputs["custom_model"],
                    "api_key": inputs["api_key"]
                }
                
                # 应用参数变化
                if i < len(variations):
                    job_params.update(variations[i])
                
                job = BatchJob(
                    job_id=f"{batch_id}_job_{i+1:03d}",
                    operation_type="generate",
                    parameters=job_params,
                    input_data=None
                )
                batch_jobs.append(job)
        
        elif batch_operation in ["batch_edit", "batch_style_transfer", "batch_analyze"]:
            # 需要输入图像的批量操作
            input_images = inputs["input_images"]
            if not input_images:
                raise ValueError(f"操作 {batch_operation} 需要输入图像")
            
            operation_type = batch_operation.replace("batch_", "")
            
            for i, image in enumerate(input_images):
                job_params = {
                    "operation_prompt": inputs["operation_prompt"],
                    "custom_model": inputs["custom_model"],
                    "api_key": inputs["api_key"]
                }
                
                # 添加风格参考
                if inputs["style_references"] and i < len(inputs["style_references"]):
                    job_params["style_reference"] = inputs["style_references"][i]
                
                # 应用参数变化
                variations = inputs["parameter_variations"]
                if i < len(variations):
                    job_params.update(variations[i])
                
                job = BatchJob(
                    job_id=f"{batch_id}_job_{i+1:03d}",
                    operation_type=operation_type,
                    parameters=job_params,
                    input_data=image
                )
                batch_jobs.append(job)
        
        return batch_jobs

    def execute_batch_processing(self, batch_jobs: List[BatchJob], 
                                inputs: Dict[str, Any], batch_id: str) -> Dict[str, Any]:
        """执行批量处理"""
        
        # 初始化进度跟踪
        progress = BatchProgress(
            total_jobs=len(batch_jobs),
            completed_jobs=0,
            failed_jobs=0,
            running_jobs=0,
            pending_jobs=len(batch_jobs),
            overall_progress=0.0,
            estimated_total_cost=0.0,
            actual_cost=0.0,
            start_time=time.time()
        )
        
        # 存储批量作业
        for job in batch_jobs:
            self.batch_jobs[job.job_id] = job
        
        results = []
        error_strategy = inputs["error_strategy"]
        max_workers = inputs["max_workers"]
        max_retries = inputs["max_retry_attempts"]
        
        # 执行批量处理
        if max_workers == 1:
            # 顺序处理
            results = self._process_sequential(batch_jobs, progress, error_strategy, max_retries)
        else:
            # 并行处理
            results = self._process_parallel(batch_jobs, progress, error_strategy, max_retries, max_workers)
        
        # 后处理结果
        if inputs["quality_filter"]:
            results = self._filter_quality_results(results)
        
        if inputs["save_intermediates"]:
            self._save_intermediate_results(results, inputs["output_directory"])
        
        return {
            "results": results,
            "progress": progress,
            "batch_id": batch_id,
            "inputs": inputs
        }

    def _process_sequential(self, batch_jobs: List[BatchJob], progress: BatchProgress,
                          error_strategy: str, max_retries: int) -> List[Dict[str, Any]]:
        """顺序处理批量作业"""
        
        results = []
        
        for i, job in enumerate(batch_jobs):
            if self._stop_processing:
                break
            
            try:
                # 更新进度
                progress.running_jobs = 1
                progress.pending_jobs = len(batch_jobs) - i - 1
                self._update_progress(progress)
                
                # 执行单个作业
                result = self._execute_single_job(job, max_retries)
                results.append(result)
                
                # 更新完成状态
                progress.completed_jobs += 1
                progress.running_jobs = 0
                
            except Exception as e:
                progress.failed_jobs += 1
                progress.running_jobs = 0
                
                error_result = {
                    "job_id": job.job_id,
                    "status": "failed",
                    "error": str(e),
                    "result": None
                }
                
                if error_strategy == "stop_on_error":
                    results.append(error_result)
                    break
                elif error_strategy == "skip_errors":
                    continue
                else:
                    results.append(error_result)
            
            # 更新总体进度
            progress.overall_progress = (progress.completed_jobs + progress.failed_jobs) / progress.total_jobs
        
        return results

    def _process_parallel(self, batch_jobs: List[BatchJob], progress: BatchProgress,
                         error_strategy: str, max_retries: int, max_workers: int) -> List[Dict[str, Any]]:
        """并行处理批量作业"""
        
        results = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有作业
            future_to_job = {
                executor.submit(self._execute_single_job, job, max_retries): job 
                for job in batch_jobs
            }
            
            # 处理完成的作业
            for future in as_completed(future_to_job):
                if self._stop_processing:
                    break
                
                job = future_to_job[future]
                
                try:
                    result = future.result()
                    results.append(result)
                    progress.completed_jobs += 1
                    
                except Exception as e:
                    progress.failed_jobs += 1
                    
                    error_result = {
                        "job_id": job.job_id,
                        "status": "failed", 
                        "error": str(e),
                        "result": None
                    }
                    
                    if error_strategy == "stop_on_error":
                        results.append(error_result)
                        # 取消剩余任务
                        for f in future_to_job:
                            f.cancel()
                        break
                    elif error_strategy != "skip_errors":
                        results.append(error_result)
                
                # 更新进度
                progress.overall_progress = (progress.completed_jobs + progress.failed_jobs) / progress.total_jobs
                self._update_progress(progress)
        
        return results

    def _execute_single_job(self, job: BatchJob, max_retries: int) -> Dict[str, Any]:
        """执行单个作业"""
        
        job.start_time = time.time()
        job.status = "running"
        
        retries = 0
        last_error = None
        
        while retries <= max_retries:
            try:
                # 根据操作类型执行相应操作
                if job.operation_type == "generate":
                    result = asyncio.run(self._execute_generate_job(job))
                elif job.operation_type == "edit":
                    result = asyncio.run(self._execute_edit_job(job))
                elif job.operation_type == "style_transfer":
                    result = asyncio.run(self._execute_style_transfer_job(job))
                elif job.operation_type == "analyze":
                    result = asyncio.run(self._execute_analyze_job(job))
                else:
                    raise ValueError(f"未知的操作类型: {job.operation_type}")
                
                # 成功完成
                job.status = "completed"
                job.result = result
                job.end_time = time.time()
                
                return {
                    "job_id": job.job_id,
                    "status": "completed",
                    "result": result,
                    "execution_time": job.end_time - job.start_time,
                    "retries": retries
                }
                
            except Exception as e:
                last_error = e
                retries += 1
                if retries <= max_retries:
                    print(f"⚠️ 作业 {job.job_id} 失败，第 {retries} 次重试: {str(e)}")
                    time.sleep(1)  # 重试前等待
        
        # 所有重试都失败
        job.status = "failed"
        job.error_message = str(last_error)
        job.end_time = time.time()
        
        raise Exception(f"作业 {job.job_id} 经过 {max_retries} 次重试后仍然失败: {str(last_error)}")

    async def _execute_generate_job(self, job: BatchJob) -> Dict[str, Any]:
        """执行图像生成作业"""
        
        client = self.get_client(job.parameters.get("api_key"))
        
        response = await client.generate_image(
            prompt=job.parameters["prompt"],
            model=job.parameters["custom_model"]
        )
        
        return {
            "image": response.get("image"),
            "prompt": job.parameters["prompt"],
            "metadata": response.get("metadata", {})
        }

    async def _execute_edit_job(self, job: BatchJob) -> Dict[str, Any]:
        """执行图像编辑作业"""
        
        client = self.get_client(job.parameters.get("api_key"))
        
        response = await client.edit_image(
            image=job.input_data,
            prompt=job.parameters["operation_prompt"],
            model=job.parameters["custom_model"]
        )
        
        return {
            "image": response.get("image"),
            "original_image": job.input_data,
            "prompt": job.parameters["operation_prompt"],
            "metadata": response.get("metadata", {})
        }

    def parse_parameter_variations(self, variations_str: str) -> List[Dict[str, Any]]:
        """解析参数变化"""
        
        variations = []
        if not variations_str.strip():
            return variations
        
        try:
            # 尝试解析JSON
            if variations_str.strip().startswith("["):
                variations = json.loads(variations_str)
            else:
                # 逐行解析
                lines = variations_str.strip().split("\n")
                for line in lines:
                    if line.strip():
                        try:
                            variation = json.loads(line.strip())
                            variations.append(variation)
                        except:
                            # 简单的key=value格式
                            if "=" in line:
                                key, value = line.split("=", 1)
                                try:
                                    value = float(value.strip())
                                except:
                                    value = value.strip()
                                variations.append({key.strip(): value})
        except Exception as e:
            print(f"⚠️ 参数变化解析失败: {str(e)}")
        
        return variations

    def get_max_workers(self, concurrency_mode: str) -> int:
        """获取最大工作线程数"""
        
        if concurrency_mode == "sequential":
            return 1
        elif concurrency_mode.startswith("parallel_"):
            return int(concurrency_mode.split("_")[1])
        elif concurrency_mode == "adaptive":
            # 根据系统资源自适应
            import multiprocessing
            return min(4, multiprocessing.cpu_count())
        else:
            return 2

    def estimate_batch_cost(self, batch_jobs: List[BatchJob]) -> float:
        """估算批量处理总成本"""
        
        total_cost = 0.0
        
        for job in batch_jobs:
            operation_type = job.operation_type
            cost = self.cost_tracker.estimate_operation_cost(
                operation=operation_type,
                quality="standard",
                complexity="medium"
            )
            total_cost += cost
            job.estimated_cost = cost
        
        return total_cost

    def generate_batch_id(self) -> str:
        """生成批量处理ID"""
        
        import uuid
        timestamp = int(time.time())
        unique_id = str(uuid.uuid4())[:8]
        return f"batch_{timestamp}_{unique_id}"

    def _update_progress(self, progress: BatchProgress):
        """更新进度"""
        
        # 估算完成时间
        if progress.completed_jobs > 0:
            elapsed_time = time.time() - progress.start_time
            avg_time_per_job = elapsed_time / progress.completed_jobs
            remaining_jobs = progress.total_jobs - progress.completed_jobs - progress.failed_jobs
            progress.estimated_completion_time = time.time() + (avg_time_per_job * remaining_jobs)
        
        # 如果有进度回调，调用它
        if self.progress_callback:
            try:
                self.progress_callback(progress)
            except:
                pass

    def format_batch_output(self, batch_results: Dict[str, Any], 
                           batch_report: Dict[str, Any], 
                           estimated_cost: float) -> Tuple:
        """格式化批量输出结果"""
        
        results = batch_results["results"]
        progress = batch_results["progress"]
        
        # 收集所有成功的图像结果
        successful_images = []
        for result in results:
            if result.get("status") == "completed" and result.get("result"):
                image = result["result"].get("image")
                if image:
                    if isinstance(image, Image.Image):
                        successful_images.append(self.pil_to_tensor(image))
                    else:
                        successful_images.append(image)
        
        # 合并为批量张量
        if successful_images:
            batch_images = torch.stack(successful_images, dim=0)
        else:
            # 创建空张量
            batch_images = torch.zeros((1, 3, 512, 512))
        
        # 生成批量摘要
        summary = f"""批量处理完成报告:
总任务数: {progress.total_jobs}
成功完成: {progress.completed_jobs}
失败任务: {progress.failed_jobs}
成功率: {(progress.completed_jobs/progress.total_jobs)*100:.1f}%
总耗时: {time.time() - progress.start_time:.1f}秒
实际成本: ${progress.actual_cost:.2f}
"""
        
        # 生成进度报告
        progress_report = json.dumps(asdict(progress), ensure_ascii=False, indent=2)
        
        # 生成作业元数据
        job_metadata = json.dumps({
            "batch_id": batch_results["batch_id"],
            "operation": batch_results["inputs"]["batch_operation"],
            "total_jobs": len(results),
            "successful_jobs": len(successful_images),
            "timestamp": time.time()
        }, ensure_ascii=False, indent=2)
        
        return (
            batch_images,
            summary,
            progress.actual_cost,
            progress_report,
            job_metadata
        )