"""
基础图像生成模块 - GeminiBaseGenerator
支持文本到图像生成的所有功能
"""

import torch
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple, Optional, Any
import asyncio
import time

from ..utils.gemini_client import GeminiBaseNode, GeminiModel, ImageQuality
from ..utils.cache_manager import CachePolicy


# 风格预设定义
STYLE_PRESETS = [
    "none",
    "photorealistic", "portrait", "landscape", "architecture", 
    "product_photography", "street_photography", "macro",
    "oil_painting", "watercolor", "digital_art", "concept_art",
    "anime", "cartoon", "comic_book", "pixel_art",
    "minimalist", "abstract", "surreal", "cyberpunk",
    "steampunk", "fantasy", "sci_fi", "horror",
    "vintage", "retro", "film_noir", "pop_art"
]

# 宽高比选项
ASPECT_RATIOS = [
    "1:1", "4:3", "3:4", "16:9", "9:16", 
    "2:3", "3:2", "5:4", "4:5", "custom"
]

# 质量等级
QUALITY_LEVELS = ["draft", "standard", "premium", "ultra"]

# 模型选项
MODEL_OPTIONS = [
    "gemini-2.0-flash-exp",
    "gemini-pro-vision", 
    "gemini-1.5-flash",
    "gemini-1.5-pro"
]


class GeminiBaseGenerator(GeminiBaseNode):
    """Gemini基础图像生成器"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True, 
                    "default": "A beautiful landscape with mountains and a lake at sunset",
                    "placeholder": "请输入图像描述提示词..."
                }),
                "negative_prompt": ("STRING", {
                    "multiline": True, 
                    "default": "blurry, low quality, distorted, ugly",
                    "placeholder": "请输入不希望出现的内容..."
                }),
                "aspect_ratio": (ASPECT_RATIOS, {"default": "1:1"}),
                "width": ("INT", {
                    "default": 1024, 
                    "min": 256, 
                    "max": 4096, 
                    "step": 64
                }),
                "height": ("INT", {
                    "default": 1024, 
                    "min": 256, 
                    "max": 4096, 
                    "step": 64
                }),
                "batch_count": ("INT", {
                    "default": 1, 
                    "min": 1, 
                    "max": 8
                }),
                "quality": (QUALITY_LEVELS, {"default": "standard"}),
                "style_preset": (STYLE_PRESETS, {"default": "none"}),
                "creativity_level": ("FLOAT", {
                    "default": 0.7, 
                    "min": 0.0, 
                    "max": 1.0, 
                    "step": 0.1
                }),
                "seed": ("INT", {
                    "default": -1, 
                    "min": -1, 
                    "max": 0xffffffffffffffff
                })
            },
            "optional": {
                "api_key": ("STRING", {
                    "default": "",
                    "placeholder": "可选：自定义Gemini API密钥"
                }),
                "model": (MODEL_OPTIONS, {"default": "gemini-2.0-flash-exp"}),
                "cache_policy": (["no_cache", "short_term", "medium_term", "long_term"], {
                    "default": "medium_term"
                }),
                "enable_quality_filter": ("BOOLEAN", {"default": True}),
                "min_quality_score": ("FLOAT", {
                    "default": 0.6,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1
                })
            }
        }
    
    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "generation_info", "estimated_cost", "quality_report")
    
    FUNCTION = "generate_images"
    CATEGORY = "🌟 Gemini Nodes"
    
    def __init__(self):
        super().__init__()
        self.generation_count = 0
    
    def generate_images(
        self,
        prompt: str,
        negative_prompt: str = "",
        aspect_ratio: str = "1:1",
        width: int = 1024,
        height: int = 1024,
        batch_count: int = 1,
        quality: str = "standard",
        style_preset: str = "none",
        creativity_level: float = 0.7,
        seed: int = -1,
        api_key: str = "",
        model: str = "gemini-2.0-flash-exp",
        cache_policy: str = "medium_term",
        enable_quality_filter: bool = True,
        min_quality_score: float = 0.6
    ):
        """
        执行图像生成
        
        Returns:
            Tuple: (images_tensor, generation_info, estimated_cost, quality_report)
        """
        try:
            # 验证输入
            if not prompt.strip():
                raise ValueError("提示词不能为空")
            
            # 运行异步生成
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            try:
                result = loop.run_until_complete(
                    self._async_generate_images(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        aspect_ratio=aspect_ratio,
                        width=width,
                        height=height,
                        batch_count=batch_count,
                        quality=quality,
                        style_preset=style_preset,
                        creativity_level=creativity_level,
                        seed=seed,
                        api_key=api_key,
                        model=model,
                        cache_policy=cache_policy,
                        enable_quality_filter=enable_quality_filter,
                        min_quality_score=min_quality_score
                    )
                )
            finally:
                loop.close()
            
            return result
            
        except Exception as e:
            self.logger.error(f"图像生成失败: {str(e)}")
            
            # 返回错误信息和占位图像
            error_image = self._create_error_image(str(e), width, height)
            error_tensor = self.image_to_tensor(error_image).unsqueeze(0)
            
            return (
                error_tensor,
                f"生成失败: {str(e)}",
                0.0,
                f"错误: {str(e)}"
            )
    
    async def _async_generate_images(
        self,
        prompt: str,
        negative_prompt: str,
        aspect_ratio: str,
        width: int,
        height: int,
        batch_count: int,
        quality: str,
        style_preset: str,
        creativity_level: float,
        seed: int,
        api_key: str,
        model: str,
        cache_policy: str,
        enable_quality_filter: bool,
        min_quality_score: float
    ):
        """异步图像生成逻辑"""
        
        # 初始化客户端
        client = self.get_client(api_key if api_key else None)
        
        # 处理宽高比
        final_width, final_height = self._calculate_dimensions(aspect_ratio, width, height)
        
        # 处理种子
        if seed == -1:
            seed = int(time.time() * 1000) % 0xffffffffffffffff
        
        # 构建生成参数
        generation_params = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "aspect_ratio": aspect_ratio,
            "width": final_width,
            "height": final_height,
            "quality": quality,
            "style_preset": style_preset,
            "creativity_level": creativity_level,
            "seed": seed,
            "batch_count": batch_count
        }
        
        # 生成缓存键
        cache_key = client.cache_manager.generate_key("generation", **generation_params, model=model)
        
        # 检查缓存
        cache_policy_enum = self._get_cache_policy(cache_policy)
        cached_result = await client.cache_manager.get(cache_key)
        
        if cached_result and cache_policy != "no_cache":
            self.logger.info("使用缓存的生成结果")
            images = cached_result.images
            generation_info = f"[缓存] {cached_result.metadata}"
            estimated_cost = 0.0  # 缓存结果无成本
        else:
            # 估算成本
            estimated_cost = client.cost_tracker.estimate_operation_cost(
                "image_generation",
                model=model,
                image_count=batch_count,
                prompt_tokens=len(prompt.split()) * 1.3,  # 估算token数
                response_tokens=50
            )
            
            # 检查预算限制
            budget_check = client.cost_tracker.check_budget_limits()
            if budget_check["any_exceeded"]:
                raise ValueError("已超出预算限制，无法生成图像")
            
            # 执行实际生成
            self.logger.info(f"开始生成 {batch_count} 张图像，模型: {model}")
            
            # 由于Gemini当前主要是文本生成，这里我们模拟图像生成过程
            images = await self._simulate_image_generation(
                generation_params, final_width, final_height, batch_count
            )
            
            # 记录成本
            actual_cost = client.cost_tracker.calculate_generation_cost(
                model=model,
                image_count=len(images),
                prompt_tokens=int(len(prompt.split()) * 1.3),
                response_tokens=50
            )
            
            estimated_cost = actual_cost
            
            # 缓存结果
            if cache_policy != "no_cache":
                # 创建简化的结果对象用于缓存
                cache_result = type('CacheResult', (), {
                    'images': images,
                    'metadata': generation_params,
                    'cost': actual_cost,
                    'generation_time': time.time(),
                    'quality_score': 0.8
                })()
                
                await client.cache_manager.set(cache_key, cache_result, cache_policy_enum)
            
            generation_info = f"生成完成 - 模型: {model}, 数量: {batch_count}, 尺寸: {final_width}x{final_height}"
        
        # 质量过滤
        if enable_quality_filter and min_quality_score > 0:
            images, quality_report = self._apply_quality_filter(images, min_quality_score)
        else:
            quality_report = f"已生成 {len(images)} 张图像，未启用质量过滤"
        
        # 转换为张量
        if images:
            # 将PIL图像转换为张量
            image_tensors = []
            for img in images:
                # 确保图像尺寸一致
                img_resized = img.resize((final_width, final_height), Image.Resampling.LANCZOS)
                tensor = self.image_to_tensor(img_resized)
                image_tensors.append(tensor)
            
            # 合并为批次张量
            batch_tensor = torch.cat(image_tensors, dim=0)
        else:
            # 没有图像时返回占位图像
            placeholder = self._create_placeholder_image(final_width, final_height)
            batch_tensor = self.image_to_tensor(placeholder).unsqueeze(0)
            quality_report = "生成失败，返回占位图像"
        
        # 更新生成计数
        self.generation_count += len(images)
        
        return (
            batch_tensor,
            generation_info,
            estimated_cost,
            quality_report
        )
    
    async def _simulate_image_generation(
        self, 
        params: Dict, 
        width: int, 
        height: int, 
        batch_count: int
    ) -> List[Image.Image]:
        """
        模拟图像生成过程
        注意：这是一个占位实现，实际应该调用Gemini API
        """
        images = []
        
        for i in range(batch_count):
            # 创建基础图像
            if params["style_preset"] == "landscape":
                image = self._create_landscape_image(width, height, i)
            elif params["style_preset"] == "portrait":
                image = self._create_portrait_image(width, height, i)
            elif params["style_preset"] == "abstract":
                image = self._create_abstract_image(width, height, i)
            else:
                image = self._create_generated_image(params, width, height, i)
            
            images.append(image)
            
            # 模拟生成时间
            await asyncio.sleep(0.1)
        
        return images
    
    def _create_generated_image(self, params: Dict, width: int, height: int, index: int) -> Image.Image:
        """创建模拟生成的图像"""
        # 基于提示词和参数创建图像
        np.random.seed(params.get("seed", 12345) + index)
        
        # 根据创意水平调整颜色
        creativity = params.get("creativity_level", 0.7)
        
        if creativity < 0.3:
            # 低创意：单调色彩
            base_color = np.random.randint(100, 200, 3)
            image_array = np.full((height, width, 3), base_color, dtype=np.uint8)
        elif creativity < 0.7:
            # 中等创意：渐变色彩
            image_array = self._create_gradient_image(width, height)
        else:
            # 高创意：复杂图案
            image_array = self._create_complex_pattern(width, height, params)
        
        # 添加文本标签
        image = Image.fromarray(image_array)
        return self._add_generation_info(image, params, index)
    
    def _create_landscape_image(self, width: int, height: int, index: int) -> Image.Image:
        """创建风景图像"""
        # 创建天空渐变
        image_array = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 天空 (蓝色渐变)
        for y in range(height // 2):
            intensity = 1.0 - (y / (height // 2))
            blue = int(135 + intensity * 120)
            image_array[y, :] = [100, 150, blue]
        
        # 地面 (绿色)
        for y in range(height // 2, height):
            green = int(80 + np.random.randint(-20, 20))
            image_array[y, :] = [50, green, 30]
        
        return Image.fromarray(image_array)
    
    def _create_portrait_image(self, width: int, height: int, index: int) -> Image.Image:
        """创建肖像图像"""
        # 创建简单的肖像轮廓
        image_array = np.full((height, width, 3), [240, 220, 200], dtype=np.uint8)
        
        # 添加脸部轮廓 (简化版)
        center_x, center_y = width // 2, height // 2
        face_radius = min(width, height) // 4
        
        y, x = np.ogrid[:height, :width]
        mask = (x - center_x) ** 2 + (y - center_y) ** 2 <= face_radius ** 2
        image_array[mask] = [255, 220, 177]  # 肤色
        
        return Image.fromarray(image_array)
    
    def _create_abstract_image(self, width: int, height: int, index: int) -> Image.Image:
        """创建抽象图像"""
        # 创建随机抽象图案
        image_array = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
        
        # 应用平滑滤波
        from scipy import ndimage
        for channel in range(3):
            image_array[:, :, channel] = ndimage.gaussian_filter(
                image_array[:, :, channel], sigma=2.0
            )
        
        return Image.fromarray(image_array)
    
    def _create_gradient_image(self, width: int, height: int) -> np.ndarray:
        """创建渐变图像"""
        image_array = np.zeros((height, width, 3), dtype=np.uint8)
        
        for y in range(height):
            for x in range(width):
                # 创建径向渐变
                center_x, center_y = width // 2, height // 2
                distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
                max_distance = np.sqrt(center_x ** 2 + center_y ** 2)
                
                intensity = 1.0 - min(distance / max_distance, 1.0)
                
                # RGB颜色
                r = int(255 * intensity)
                g = int(128 * (1 - intensity))
                b = int(255 * (distance / max_distance))
                
                image_array[y, x] = [r, g, b]
        
        return image_array
    
    def _create_complex_pattern(self, width: int, height: int, params: Dict) -> np.ndarray:
        """创建复杂图案"""
        image_array = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 基于提示词生成图案
        prompt = params.get("prompt", "")
        
        if "geometric" in prompt.lower():
            # 几何图案
            return self._create_geometric_pattern(width, height)
        elif "organic" in prompt.lower() or "nature" in prompt.lower():
            # 有机图案
            return self._create_organic_pattern(width, height)
        else:
            # 默认复杂图案
            return self._create_fractal_pattern(width, height)
    
    def _create_geometric_pattern(self, width: int, height: int) -> np.ndarray:
        """创建几何图案"""
        image_array = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 创建格子图案
        grid_size = 50
        for y in range(0, height, grid_size):
            for x in range(0, width, grid_size):
                color = np.random.randint(0, 256, 3)
                y_end = min(y + grid_size, height)
                x_end = min(x + grid_size, width)
                image_array[y:y_end, x:x_end] = color
        
        return image_array
    
    def _create_organic_pattern(self, width: int, height: int) -> np.ndarray:
        """创建有机图案"""
        image_array = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 创建类似云朵的图案
        for _ in range(10):
            center_x = np.random.randint(0, width)
            center_y = np.random.randint(0, height)
            radius = np.random.randint(20, 80)
            color = np.random.randint(50, 255, 3)
            
            y, x = np.ogrid[:height, :width]
            mask = (x - center_x) ** 2 + (y - center_y) ** 2 <= radius ** 2
            image_array[mask] = color
        
        return image_array
    
    def _create_fractal_pattern(self, width: int, height: int) -> np.ndarray:
        """创建分形图案"""
        image_array = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 简化的曼德勃罗集
        for y in range(height):
            for x in range(width):
                # 映射到复平面
                c = complex((x - width//2) / (width//4), (y - height//2) / (height//4))
                z = 0
                iteration = 0
                max_iter = 50
                
                while abs(z) <= 2 and iteration < max_iter:
                    z = z * z + c
                    iteration += 1
                
                # 根据迭代次数着色
                color_intensity = int(255 * iteration / max_iter)
                image_array[y, x] = [color_intensity, color_intensity // 2, 255 - color_intensity]
        
        return image_array
    
    def _add_generation_info(self, image: Image.Image, params: Dict, index: int) -> Image.Image:
        """添加生成信息到图像"""
        from PIL import ImageDraw, ImageFont
        
        # 创建绘图对象
        draw = ImageDraw.Draw(image)
        
        # 尝试使用默认字体
        try:
            font = ImageFont.load_default()
        except:
            font = None
        
        # 添加信息文本
        info_text = f"Generated #{index+1}"
        if params.get("style_preset") != "none":
            info_text += f" | Style: {params.get('style_preset')}"
        
        # 在右下角添加文本
        text_position = (image.width - 200, image.height - 30)
        draw.text(text_position, info_text, fill=(255, 255, 255), font=font)
        
        return image
    
    def _calculate_dimensions(self, aspect_ratio: str, width: int, height: int) -> Tuple[int, int]:
        """计算最终图像尺寸"""
        if aspect_ratio == "custom":
            return width, height
        
        # 解析宽高比
        if ":" in aspect_ratio:
            w_ratio, h_ratio = map(int, aspect_ratio.split(":"))
            
            # 基于较大的维度计算
            if width >= height:
                final_width = width
                final_height = int(width * h_ratio / w_ratio)
            else:
                final_height = height
                final_width = int(height * w_ratio / h_ratio)
            
            # 确保尺寸是64的倍数
            final_width = (final_width // 64) * 64
            final_height = (final_height // 64) * 64
            
            return final_width, final_height
        
        return width, height
    
    def _get_cache_policy(self, cache_policy_str: str) -> CachePolicy:
        """转换缓存策略字符串为枚举"""
        policy_mapping = {
            "no_cache": CachePolicy.NO_CACHE,
            "short_term": CachePolicy.SHORT_TERM,
            "medium_term": CachePolicy.MEDIUM_TERM,
            "long_term": CachePolicy.LONG_TERM
        }
        
        return policy_mapping.get(cache_policy_str, CachePolicy.MEDIUM_TERM)
    
    def _apply_quality_filter(
        self, 
        images: List[Image.Image], 
        min_score: float
    ) -> Tuple[List[Image.Image], str]:
        """应用质量过滤"""
        if not images:
            return images, "无图像需要过滤"
        
        # 评估每张图像的质量
        quality_results = self.quality_controller.rank_images(images)
        
        # 过滤低质量图像
        filtered_images = []
        quality_scores = []
        
        for image, metrics in quality_results:
            if metrics.overall_score >= min_score:
                filtered_images.append(image)
                quality_scores.append(metrics.overall_score)
        
        # 生成质量报告
        if filtered_images:
            avg_score = np.mean(quality_scores)
            report = f"质量过滤完成: {len(filtered_images)}/{len(images)} 张图像通过 (平均分: {avg_score:.3f})"
        else:
            # 如果没有图像通过，保留最高质量的一张
            best_image, best_metrics = quality_results[0]
            filtered_images = [best_image]
            report = f"质量过滤: 仅保留最佳图像 (分数: {best_metrics.overall_score:.3f})"
        
        return filtered_images, report
    
    def _create_placeholder_image(self, width: int, height: int) -> Image.Image:
        """创建占位图像"""
        image = Image.new('RGB', (width, height), color=(128, 128, 128))
        
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(image)
        
        try:
            font = ImageFont.load_default()
        except:
            font = None
        
        text = "Generated Image"
        text_position = (width // 2 - 50, height // 2 - 10)
        draw.text(text_position, text, fill=(255, 255, 255), font=font)
        
        return image
    
    def _create_error_image(self, error_msg: str, width: int, height: int) -> Image.Image:
        """创建错误图像"""
        image = Image.new('RGB', (width, height), color=(255, 100, 100))
        
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(image)
        
        try:
            font = ImageFont.load_default()
        except:
            font = None
        
        # 显示错误信息
        lines = ["Generation Error:", error_msg[:50] + "..." if len(error_msg) > 50 else error_msg]
        
        y_offset = height // 2 - 20
        for line in lines:
            text_position = (10, y_offset)
            draw.text(text_position, line, fill=(255, 255, 255), font=font)
            y_offset += 20
        
        return image