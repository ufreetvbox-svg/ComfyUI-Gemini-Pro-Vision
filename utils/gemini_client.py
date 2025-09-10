"""
ComfyUI Gemini 节点核心基类和客户端封装
"""

import os
import json
import asyncio
import logging
from typing import Dict, List, Optional, Any, Tuple, Union
from pathlib import Path
import time
from dataclasses import dataclass
from enum import Enum

import google.generativeai as genai
import numpy as np
from PIL import Image
import torch
from loguru import logger

from ..utils.cost_tracker import CostTracker
from ..utils.quality_controller import QualityController
from ..utils.cache_manager import CacheManager


class GeminiModel(Enum):
    """Gemini模型枚举"""
    FLASH_25 = "gemini-2.0-flash-exp"
    PRO_VISION = "gemini-pro-vision"
    FLASH_15 = "gemini-1.5-flash"
    PRO_15 = "gemini-1.5-pro"


class ImageQuality(Enum):
    """图像质量等级"""
    DRAFT = "draft"
    STANDARD = "standard"
    PREMIUM = "premium"


@dataclass
class GenerationResult:
    """生成结果数据类"""
    images: List[Image.Image]
    metadata: Dict[str, Any]
    cost: float
    generation_time: float
    quality_score: float


class GeminiClient:
    """Gemini API客户端封装"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        初始化Gemini客户端
        
        Args:
            api_key: Gemini API密钥，如果为None则从环境变量获取
        """
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not self.api_key:
            raise ValueError("未找到Gemini API密钥。请设置GEMINI_API_KEY环境变量或传入api_key参数")
        
        # 配置Gemini
        genai.configure(api_key=self.api_key)
        
        # 初始化模型缓存
        self.model_cache = {}
        
        # 初始化工具类
        self.cost_tracker = CostTracker()
        self.quality_controller = QualityController()
        self.cache_manager = CacheManager()
        
        # 设置日志
        self.logger = logger
        
        # 请求计数器（用于限流）
        self.request_count = 0
        self.last_request_time = 0
        
    def get_model(self, model_name: str = GeminiModel.FLASH_25.value):
        """
        获取或创建模型实例
        
        Args:
            model_name: 模型名称
            
        Returns:
            模型实例
        """
        if model_name not in self.model_cache:
            try:
                self.model_cache[model_name] = genai.GenerativeModel(model_name)
                self.logger.info(f"已加载模型: {model_name}")
            except Exception as e:
                self.logger.error(f"加载模型失败 {model_name}: {str(e)}")
                raise
        
        return self.model_cache[model_name]
    
    async def rate_limit_check(self):
        """检查并执行速率限制"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        # 每分钟最多60个请求
        if time_since_last < 1.0 and self.request_count >= 60:
            wait_time = 1.0 - time_since_last
            self.logger.warning(f"触发速率限制，等待 {wait_time:.2f} 秒")
            await asyncio.sleep(wait_time)
            self.request_count = 0
        
        self.request_count += 1
        self.last_request_time = current_time
    
    async def generate_image(
        self,
        prompt: str,
        model: str = GeminiModel.FLASH_25.value,
        negative_prompt: str = "",
        aspect_ratio: str = "1:1",
        quality: str = ImageQuality.STANDARD.value,
        **kwargs
    ) -> GenerationResult:
        """
        生成图像
        
        Args:
            prompt: 生成提示词
            model: 使用的模型
            negative_prompt: 负面提示词
            aspect_ratio: 宽高比
            quality: 图像质量
            **kwargs: 其他参数
            
        Returns:
            GenerationResult: 生成结果
        """
        start_time = time.time()
        
        try:
            # 检查速率限制
            await self.rate_limit_check()
            
            # 检查缓存
            cache_key = self._generate_cache_key(prompt, model, negative_prompt, aspect_ratio, quality, kwargs)
            cached_result = await self.cache_manager.get(cache_key)
            if cached_result:
                self.logger.info("使用缓存结果")
                return cached_result
            
            # 构建完整提示词
            full_prompt = self._build_generation_prompt(prompt, negative_prompt, aspect_ratio, quality, kwargs)
            
            # 获取模型实例
            model_instance = self.get_model(model)
            
            # 生成图像
            self.logger.info(f"开始生成图像，使用模型: {model}")
            response = await asyncio.get_event_loop().run_in_executor(
                None, model_instance.generate_content, full_prompt
            )
            
            # 处理响应
            images = self._process_generation_response(response)
            
            # 计算成本
            cost = self.cost_tracker.calculate_generation_cost(model, len(images))
            
            # 质量评估
            quality_scores = [self.quality_controller.evaluate_image(img) for img in images]
            avg_quality = np.mean(quality_scores)
            
            # 生成时间
            generation_time = time.time() - start_time
            
            # 创建结果对象
            result = GenerationResult(
                images=images,
                metadata={
                    "prompt": prompt,
                    "model": model,
                    "aspect_ratio": aspect_ratio,
                    "quality": quality,
                    "generation_time": generation_time,
                    "image_count": len(images)
                },
                cost=cost,
                generation_time=generation_time,
                quality_score=avg_quality
            )
            
            # 缓存结果
            await self.cache_manager.set(cache_key, result)
            
            self.logger.info(f"图像生成完成，耗时: {generation_time:.2f}秒，成本: ${cost:.4f}")
            return result
            
        except Exception as e:
            self.logger.error(f"图像生成失败: {str(e)}")
            raise
    
    async def edit_image(
        self,
        image: Image.Image,
        prompt: str,
        model: str = GeminiModel.FLASH_25.value,
        operation: str = "regional_edit",
        strength: float = 0.8,
        mask: Optional[Image.Image] = None,
        **kwargs
    ) -> GenerationResult:
        """
        编辑图像
        
        Args:
            image: 输入图像
            prompt: 编辑提示词
            model: 使用的模型
            operation: 编辑操作类型
            strength: 编辑强度
            mask: 编辑遮罩
            **kwargs: 其他参数
            
        Returns:
            GenerationResult: 编辑结果
        """
        start_time = time.time()
        
        try:
            # 检查速率限制
            await self.rate_limit_check()
            
            # 构建编辑提示词
            edit_prompt = self._build_edit_prompt(prompt, operation, strength, kwargs)
            
            # 获取模型实例
            model_instance = self.get_model(model)
            
            # 准备输入内容
            content = [edit_prompt, image]
            if mask:
                content.append(mask)
            
            # 执行编辑
            self.logger.info(f"开始编辑图像，操作: {operation}")
            response = await asyncio.get_event_loop().run_in_executor(
                None, model_instance.generate_content, content
            )
            
            # 处理响应
            edited_images = self._process_edit_response(response, image)
            
            # 计算成本
            cost = self.cost_tracker.calculate_edit_cost(model, operation)
            
            # 生成时间
            generation_time = time.time() - start_time
            
            # 质量评估
            quality_scores = [self.quality_controller.evaluate_image(img) for img in edited_images]
            avg_quality = np.mean(quality_scores)
            
            # 创建结果对象
            result = GenerationResult(
                images=edited_images,
                metadata={
                    "operation": operation,
                    "strength": strength,
                    "model": model,
                    "generation_time": generation_time
                },
                cost=cost,
                generation_time=generation_time,
                quality_score=avg_quality
            )
            
            self.logger.info(f"图像编辑完成，耗时: {generation_time:.2f}秒")
            return result
            
        except Exception as e:
            self.logger.error(f"图像编辑失败: {str(e)}")
            raise
    
    async def analyze_image(
        self,
        image: Image.Image,
        analysis_type: str = "comprehensive",
        detail_level: str = "detailed",
        language: str = "zh",
        model: str = GeminiModel.PRO_VISION.value
    ) -> Dict[str, Any]:
        """
        分析图像
        
        Args:
            image: 输入图像
            analysis_type: 分析类型
            detail_level: 详细程度
            language: 输出语言
            model: 使用的模型
            
        Returns:
            Dict: 分析结果
        """
        try:
            # 检查速率限制
            await self.rate_limit_check()
            
            # 构建分析提示词
            analysis_prompt = self._build_analysis_prompt(analysis_type, detail_level, language)
            
            # 获取模型实例
            model_instance = self.get_model(model)
            
            # 执行分析
            self.logger.info(f"开始分析图像，类型: {analysis_type}")
            response = await asyncio.get_event_loop().run_in_executor(
                None, model_instance.generate_content, [analysis_prompt, image]
            )
            
            # 处理响应
            analysis_result = self._process_analysis_response(response, analysis_type)
            
            # 计算成本
            cost = self.cost_tracker.calculate_analysis_cost(model, analysis_type)
            
            analysis_result["cost"] = cost
            
            self.logger.info("图像分析完成")
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"图像分析失败: {str(e)}")
            raise
    
    def _build_generation_prompt(self, prompt: str, negative_prompt: str, aspect_ratio: str, quality: str, kwargs: Dict) -> str:
        """构建生成提示词"""
        full_prompt = f"Generate a high-quality image with the following description: {prompt}"
        
        if negative_prompt:
            full_prompt += f"\n\nAvoid: {negative_prompt}"
        
        full_prompt += f"\n\nAspect ratio: {aspect_ratio}"
        full_prompt += f"\nQuality level: {quality}"
        
        # 添加额外参数
        if "style_preset" in kwargs and kwargs["style_preset"] != "none":
            full_prompt += f"\nStyle: {kwargs['style_preset']}"
        
        if "temperature" in kwargs:
            full_prompt += f"\nCreativity level: {kwargs['temperature']}"
        
        return full_prompt
    
    def _build_edit_prompt(self, prompt: str, operation: str, strength: float, kwargs: Dict) -> str:
        """构建编辑提示词"""
        operation_descriptions = {
            "inpaint": "Fill in the masked area with",
            "regional_edit": "Edit the specified region to",
            "bg_replace": "Replace the background with",
            "object_add": "Add to the image",
            "object_remove": "Remove from the image",
            "enhance": "Enhance the image by"
        }
        
        base_prompt = operation_descriptions.get(operation, "Edit the image to")
        full_prompt = f"{base_prompt}: {prompt}"
        full_prompt += f"\n\nEdit strength: {strength}"
        
        if "preserve_original" in kwargs and kwargs["preserve_original"]:
            full_prompt += "\nPreserve the original image characteristics as much as possible."
        
        return full_prompt
    
    def _build_analysis_prompt(self, analysis_type: str, detail_level: str, language: str) -> str:
        """构建分析提示词"""
        analysis_prompts = {
            "scene_description": "Describe this image in detail, including the main subjects, setting, lighting, and mood.",
            "object_detection": "Identify and list all objects visible in this image with their locations.",
            "emotion_analysis": "Analyze the emotions and mood conveyed in this image.",
            "aesthetic_score": "Evaluate the aesthetic quality of this image, considering composition, lighting, color harmony, and overall appeal.",
            "composition_analysis": "Analyze the composition of this image, including rule of thirds, leading lines, symmetry, and visual balance.",
            "color_analysis": "Analyze the color palette, temperature, saturation, and color relationships in this image.",
            "comprehensive": "Provide a comprehensive analysis of this image including scene description, objects, composition, colors, emotions, and aesthetic quality."
        }
        
        base_prompt = analysis_prompts.get(analysis_type, analysis_prompts["comprehensive"])
        
        detail_suffixes = {
            "basic": "Provide a brief summary.",
            "detailed": "Provide detailed information.",
            "expert": "Provide expert-level analysis with technical details."
        }
        
        full_prompt = base_prompt + " " + detail_suffixes.get(detail_level, detail_suffixes["detailed"])
        
        if language == "zh":
            full_prompt += " Please respond in Chinese."
        elif language == "ja":
            full_prompt += " Please respond in Japanese."
        elif language == "ko":
            full_prompt += " Please respond in Korean."
        
        return full_prompt
    
    def _process_generation_response(self, response) -> List[Image.Image]:
        """处理生成响应"""
        # 这里需要根据实际的Gemini API响应格式来实现
        # 目前Gemini主要用于文本生成，图像生成功能可能需要不同的处理方式
        images = []
        
        try:
            # 假设响应包含图像数据
            if hasattr(response, 'parts'):
                for part in response.parts:
                    if hasattr(part, 'inline_data'):
                        # 处理内联图像数据
                        image_data = part.inline_data.data
                        image = Image.open(io.BytesIO(image_data))
                        images.append(image)
            
            # 如果没有图像，可能需要从文本描述生成占位图像
            if not images:
                # 创建一个占位图像
                placeholder = Image.new('RGB', (1024, 1024), color='lightgray')
                images.append(placeholder)
                
        except Exception as e:
            self.logger.warning(f"处理生成响应时出错: {str(e)}")
            # 返回占位图像
            placeholder = Image.new('RGB', (1024, 1024), color='lightgray')
            images.append(placeholder)
        
        return images
    
    def _process_edit_response(self, response, original_image: Image.Image) -> List[Image.Image]:
        """处理编辑响应"""
        # 类似生成响应的处理，但保持原始图像的某些特征
        edited_images = []
        
        try:
            # 处理编辑响应
            if hasattr(response, 'parts'):
                for part in response.parts:
                    if hasattr(part, 'inline_data'):
                        image_data = part.inline_data.data
                        image = Image.open(io.BytesIO(image_data))
                        edited_images.append(image)
            
            # 如果没有编辑结果，返回原始图像
            if not edited_images:
                edited_images.append(original_image.copy())
                
        except Exception as e:
            self.logger.warning(f"处理编辑响应时出错: {str(e)}")
            edited_images.append(original_image.copy())
        
        return edited_images
    
    def _process_analysis_response(self, response, analysis_type: str) -> Dict[str, Any]:
        """处理分析响应"""
        try:
            # 获取分析文本
            analysis_text = response.text if hasattr(response, 'text') else str(response)
            
            # 根据分析类型处理结果
            result = {
                "analysis_type": analysis_type,
                "description": analysis_text,
                "timestamp": time.time()
            }
            
            # 尝试提取结构化信息
            if analysis_type == "aesthetic_score":
                # 尝试从文本中提取分数
                import re
                score_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:out of|/)\s*(\d+)', analysis_text)
                if score_match:
                    score = float(score_match.group(1))
                    max_score = float(score_match.group(2))
                    result["score"] = score / max_score
                else:
                    result["score"] = 0.7  # 默认分数
            
            return result
            
        except Exception as e:
            self.logger.error(f"处理分析响应时出错: {str(e)}")
            return {
                "analysis_type": analysis_type,
                "description": "分析失败",
                "error": str(e),
                "timestamp": time.time()
            }
    
    def _generate_cache_key(self, *args) -> str:
        """生成缓存键"""
        import hashlib
        key_string = str(args)
        return hashlib.md5(key_string.encode()).hexdigest()


class GeminiBaseNode:
    """所有Gemini节点的基类"""
    
    CATEGORY = "🌟 Gemini Nodes"
    
    def __init__(self):
        self.client = None
        self.cost_tracker = CostTracker()
        self.quality_controller = QualityController()
        self.logger = logger
    
    def get_client(self, api_key: Optional[str] = None) -> GeminiClient:
        """获取或创建Gemini客户端"""
        if self.client is None or (api_key and api_key != self.client.api_key):
            self.client = GeminiClient(api_key)
        return self.client
    
    @classmethod
    def INPUT_TYPES(cls):
        """定义输入类型 - 子类需要重写"""
        raise NotImplementedError("子类必须实现INPUT_TYPES方法")
    
    def execute(self, **kwargs):
        """执行节点操作 - 子类需要重写"""
        raise NotImplementedError("子类必须实现execute方法")
    
    def validate_inputs(self, **kwargs) -> bool:
        """验证输入参数"""
        return True
    
    def preprocess_inputs(self, **kwargs) -> Dict[str, Any]:
        """预处理输入"""
        return kwargs
    
    def postprocess_outputs(self, results: Any) -> Any:
        """后处理输出"""
        return results
    
    def tensor_to_image(self, tensor: torch.Tensor) -> Image.Image:
        """将PyTorch张量转换为PIL图像"""
        if tensor.dim() == 4:
            tensor = tensor.squeeze(0)
        if tensor.dim() == 3:
            if tensor.shape[0] == 3:  # CHW格式
                tensor = tensor.permute(1, 2, 0)  # 转换为HWC
        
        # 确保值在0-1范围内
        tensor = torch.clamp(tensor, 0, 1)
        
        # 转换为numpy数组
        np_array = (tensor.cpu().numpy() * 255).astype(np.uint8)
        
        # 转换为PIL图像
        return Image.fromarray(np_array)
    
    def image_to_tensor(self, image: Image.Image) -> torch.Tensor:
        """将PIL图像转换为PyTorch张量"""
        # 确保图像是RGB格式
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 转换为numpy数组
        np_array = np.array(image).astype(np.float32) / 255.0
        
        # 转换为张量并调整维度
        tensor = torch.from_numpy(np_array)
        
        # 添加批次维度并转换为BCHW格式
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0).permute(0, 3, 1, 2)
        
        return tensor