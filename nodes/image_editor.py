"""
ComfyUI-Gemini-Pro-Vision 图像编辑模块
支持智能图像修复、区域编辑、背景替换等高级编辑功能

核心功能：
- 智能图像修复 (Inpainting)
- 区域编辑 (Regional Editing)  
- 背景替换 (Background Replacement)
- 物体移除/添加 (Object Removal/Addition)
- 颜色调整 (Color Grading)
- 细节增强 (Detail Enhancement)
"""

import torch
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import cv2
from typing import Optional, Tuple, Dict, Any, List
import asyncio
import json

from ..utils.gemini_client import GeminiBaseNode, GeminiClient
from ..utils.cost_tracker import CostTracker
from ..utils.quality_controller import QualityController
from ..utils.cache_manager import CacheManager

class GeminiImageEditor(GeminiBaseNode):
    """
    Gemini图像编辑节点
    支持智能图像修复、区域编辑、背景替换等功能
    """
    
    # 编辑操作类型
    EDIT_OPERATIONS = [
        "inpaint",           # 智能修复
        "regional_edit",     # 区域编辑
        "bg_replace",        # 背景替换
        "object_add",        # 物体添加
        "object_remove",     # 物体移除
        "enhance",           # 细节增强
        "color_grade",       # 颜色调整
        "style_adjust"       # 风格调整
    ]
    
    # 编辑强度预设
    STRENGTH_PRESETS = [
        "subtle",    # 0.2-0.4
        "moderate",  # 0.4-0.7
        "strong",    # 0.7-0.9
        "dramatic"   # 0.9-1.0
    ]
    
    # 混合模式
    BLEND_MODES = [
        "natural",     # 自然混合
        "smooth",      # 平滑混合
        "sharp",       # 锐利混合
        "artistic",    # 艺术混合
        "dramatic"     # 戏剧化混合
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_image": ("IMAGE",),
                "edit_prompt": ("STRING", {
                    "multiline": True,
                    "default": "描述您想要进行的编辑操作",
                    "placeholder": "例如：移除背景中的人物，保持前景不变"
                }),
                "operation": (cls.EDIT_OPERATIONS, {"default": "regional_edit"}),
                "strength": ("FLOAT", {
                    "default": 0.7, 
                    "min": 0.1, 
                    "max": 1.0, 
                    "step": 0.05,
                    "display": "slider"
                }),
                "preserve_original": ("BOOLEAN", {"default": True}),
                "quality_level": (["draft", "standard", "premium"], {"default": "standard"})
            },
            "optional": {
                "mask": ("MASK",),
                "reference_image": ("IMAGE",),
                "region_coordinates": ("STRING", {
                    "default": "", 
                    "multiline": False,
                    "placeholder": "x1,y1,x2,y2 (可选，用于指定编辑区域)"
                }),
                "edit_instructions": ("STRING", {
                    "multiline": True, 
                    "default": "",
                    "placeholder": "详细的编辑指导说明"
                }),
                "strength_preset": (cls.STRENGTH_PRESETS, {"default": "moderate"}),
                "blend_mode": (cls.BLEND_MODES, {"default": "natural"}),
                "negative_prompt": ("STRING", {
                    "multiline": True,
                    "default": "低质量，模糊，变形，噪点",
                    "placeholder": "描述不希望出现的效果"
                }),
                "api_key": ("STRING", {"default": ""}),
                "custom_model": ("STRING", {"default": "gemini-2.0-flash-exp"})
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("edited_image", "edit_mask", "edit_description", "estimated_cost", "processing_info")
    
    FUNCTION = "edit_image"
    CATEGORY = "🌟 Gemini Nodes"

    def __init__(self):
        super().__init__()
        self.cache_manager = CacheManager()
        
        # 编辑操作的系统提示词模板
        self.edit_prompts = {
            "inpaint": "智能修复图像中的缺失或损坏部分，保持与周围区域的自然一致性",
            "regional_edit": "对图像指定区域进行精确编辑，保持其他区域不变",
            "bg_replace": "替换图像背景，保持前景物体完整和自然",
            "object_add": "在图像中添加新的物体，确保光照和透视的一致性",
            "object_remove": "移除图像中的指定物体，智能填充背景",
            "enhance": "增强图像细节，提升整体质量和清晰度",
            "color_grade": "调整图像色彩，改善色调和饱和度",
            "style_adjust": "调整图像风格，改变视觉感觉"
        }

    def edit_image(self, input_image, edit_prompt: str, operation: str = "regional_edit", 
                   strength: float = 0.7, preserve_original: bool = True, 
                   quality_level: str = "standard", **kwargs):
        """
        主要的图像编辑方法
        """
        try:
            # 预处理输入
            processed_inputs = self.preprocess_inputs(
                input_image=input_image,
                edit_prompt=edit_prompt,
                operation=operation,
                strength=strength,
                **kwargs
            )
            
            # 估算成本
            estimated_cost = self.cost_tracker.estimate_operation_cost(
                operation="image_edit",
                quality=quality_level,
                image_size=processed_inputs["image_size"]
            )
            
            # 检查缓存
            cache_key = self.generate_cache_key(processed_inputs)
            cached_result = self.cache_manager.get_cached_result(cache_key)
            
            if cached_result:
                print("🎯 使用缓存的编辑结果")
                return self.format_cached_result(cached_result, estimated_cost)
            
            # 执行编辑操作
            edit_result = asyncio.run(self.perform_edit_operation(processed_inputs))
            
            # 后处理结果
            final_result = self.postprocess_result(
                edit_result, 
                processed_inputs, 
                preserve_original
            )
            
            # 缓存结果
            self.cache_manager.cache_result(cache_key, final_result)
            
            # 记录成本
            self.cost_tracker.record_operation_cost("image_edit", estimated_cost)
            
            return self.format_output(final_result, estimated_cost)
            
        except Exception as e:
            print(f"❌ 图像编辑失败: {str(e)}")
            return self.create_error_output(str(e))

    def preprocess_inputs(self, input_image, edit_prompt: str, operation: str, 
                         strength: float, **kwargs) -> Dict[str, Any]:
        """预处理输入参数"""
        
        # 转换图像格式
        if isinstance(input_image, torch.Tensor):
            if input_image.dim() == 4:
                input_image = input_image.squeeze(0)
            pil_image = self.tensor_to_pil(input_image)
        else:
            pil_image = input_image
        
        # 获取图像尺寸
        image_size = pil_image.size
        
        # 处理遮罩
        mask = kwargs.get("mask")
        if mask is not None:
            if isinstance(mask, torch.Tensor):
                mask_pil = self.tensor_to_pil(mask, mode="L")
            else:
                mask_pil = mask
        else:
            mask_pil = self.auto_generate_mask(pil_image, operation, kwargs.get("region_coordinates", ""))
        
        # 处理参考图像
        reference_image = kwargs.get("reference_image")
        if reference_image is not None:
            if isinstance(reference_image, torch.Tensor):
                if reference_image.dim() == 4:
                    reference_image = reference_image.squeeze(0)
                reference_pil = self.tensor_to_pil(reference_image)
            else:
                reference_pil = reference_image
        else:
            reference_pil = None
        
        # 处理强度预设
        strength_preset = kwargs.get("strength_preset", "moderate")
        if strength_preset != "moderate":
            strength = self.get_strength_from_preset(strength_preset)
        
        # 构建完整提示词
        full_prompt = self.build_full_prompt(edit_prompt, operation, kwargs)
        
        return {
            "image": pil_image,
            "mask": mask_pil,
            "reference_image": reference_pil,
            "prompt": full_prompt,
            "negative_prompt": kwargs.get("negative_prompt", ""),
            "operation": operation,
            "strength": strength,
            "blend_mode": kwargs.get("blend_mode", "natural"),
            "image_size": image_size,
            "quality_level": kwargs.get("quality_level", "standard"),
            "api_key": kwargs.get("api_key"),
            "custom_model": kwargs.get("custom_model", "gemini-2.0-flash-exp")
        }

    def build_full_prompt(self, edit_prompt: str, operation: str, kwargs: Dict) -> str:
        """构建完整的编辑提示词"""
        
        # 基础操作描述
        base_instruction = self.edit_prompts.get(operation, "")
        
        # 详细指导
        edit_instructions = kwargs.get("edit_instructions", "")
        
        # 质量要求
        quality_level = kwargs.get("quality_level", "standard")
        quality_prompt = {
            "draft": "保持基本质量",
            "standard": "保持高质量，注意细节处理",
            "premium": "追求完美质量，精确处理每个细节，确保专业级别的编辑效果"
        }.get(quality_level, "")
        
        # 组合提示词
        full_prompt_parts = [
            f"操作类型：{base_instruction}",
            f"具体要求：{edit_prompt}",
        ]
        
        if edit_instructions:
            full_prompt_parts.append(f"详细指导：{edit_instructions}")
        
        full_prompt_parts.append(f"质量要求：{quality_prompt}")
        full_prompt_parts.append("请确保编辑结果自然、一致，无明显瑕疵。")
        
        return "\n".join(full_prompt_parts)

    async def perform_edit_operation(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行具体的编辑操作"""
        
        client = self.get_client(inputs.get("api_key"))
        
        try:
            # 根据操作类型选择处理方法
            operation = inputs["operation"]
            
            if operation == "inpaint":
                result = await self.perform_inpaint(client, inputs)
            elif operation == "regional_edit":
                result = await self.perform_regional_edit(client, inputs)
            elif operation == "bg_replace":
                result = await self.perform_background_replace(client, inputs)
            elif operation == "object_add":
                result = await self.perform_object_add(client, inputs)
            elif operation == "object_remove":
                result = await self.perform_object_remove(client, inputs)
            elif operation == "enhance":
                result = await self.perform_enhancement(client, inputs)
            elif operation == "color_grade":
                result = await self.perform_color_grading(client, inputs)
            elif operation == "style_adjust":
                result = await self.perform_style_adjustment(client, inputs)
            else:
                result = await self.perform_general_edit(client, inputs)
            
            return result
            
        except Exception as e:
            print(f"❌ 编辑操作执行失败: {str(e)}")
            raise

    async def perform_inpaint(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行智能修复操作"""
        
        # 使用Gemini进行智能修复
        response = await client.edit_image_with_mask(
            image=inputs["image"],
            mask=inputs["mask"],
            prompt=inputs["prompt"],
            negative_prompt=inputs["negative_prompt"],
            strength=inputs["strength"],
            model=inputs["custom_model"]
        )
        
        return {
            "edited_image": response.get("image"),
            "edit_mask": inputs["mask"],
            "description": f"智能修复完成 - {inputs['prompt'][:50]}...",
            "metadata": {
                "operation": "inpaint",
                "strength": inputs["strength"],
                "model_used": inputs["custom_model"]
            }
        }

    async def perform_regional_edit(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行区域编辑操作"""
        
        response = await client.edit_image_region(
            image=inputs["image"],
            mask=inputs["mask"],
            prompt=inputs["prompt"],
            negative_prompt=inputs["negative_prompt"],
            strength=inputs["strength"],
            blend_mode=inputs["blend_mode"],
            model=inputs["custom_model"]
        )
        
        return {
            "edited_image": response.get("image"),
            "edit_mask": inputs["mask"],
            "description": f"区域编辑完成 - {inputs['prompt'][:50]}...",
            "metadata": {
                "operation": "regional_edit",
                "strength": inputs["strength"],
                "blend_mode": inputs["blend_mode"]
            }
        }

    async def perform_background_replace(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行背景替换操作"""
        
        # 自动生成背景遮罩
        if inputs["mask"] is None:
            bg_mask = self.auto_generate_background_mask(inputs["image"])
        else:
            bg_mask = inputs["mask"]
        
        response = await client.replace_background(
            image=inputs["image"],
            background_mask=bg_mask,
            new_background_prompt=inputs["prompt"],
            reference_image=inputs["reference_image"],
            model=inputs["custom_model"]
        )
        
        return {
            "edited_image": response.get("image"),
            "edit_mask": bg_mask,
            "description": f"背景替换完成 - {inputs['prompt'][:50]}...",
            "metadata": {
                "operation": "background_replace",
                "has_reference": inputs["reference_image"] is not None
            }
        }

    async def perform_object_remove(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行物体移除操作"""
        
        response = await client.remove_object(
            image=inputs["image"],
            object_mask=inputs["mask"],
            removal_prompt=inputs["prompt"],
            inpaint_method="intelligent",
            model=inputs["custom_model"]
        )
        
        return {
            "edited_image": response.get("image"),
            "edit_mask": inputs["mask"],
            "description": f"物体移除完成 - {inputs['prompt'][:50]}...",
            "metadata": {
                "operation": "object_remove",
                "inpaint_method": "intelligent"
            }
        }

    async def perform_enhancement(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行图像增强操作"""
        
        response = await client.enhance_image(
            image=inputs["image"],
            enhancement_prompt=inputs["prompt"],
            enhancement_strength=inputs["strength"],
            quality_level=inputs["quality_level"],
            model=inputs["custom_model"]
        )
        
        return {
            "edited_image": response.get("image"),
            "edit_mask": None,
            "description": f"图像增强完成 - {inputs['prompt'][:50]}...",
            "metadata": {
                "operation": "enhance",
                "strength": inputs["strength"],
                "quality_level": inputs["quality_level"]
            }
        }

    def auto_generate_mask(self, image: Image.Image, operation: str, region_coords: str) -> Optional[Image.Image]:
        """自动生成遮罩"""
        
        if region_coords:
            try:
                # 解析坐标
                coords = [int(x.strip()) for x in region_coords.split(",")]
                if len(coords) == 4:
                    x1, y1, x2, y2 = coords
                    mask = Image.new("L", image.size, 0)
                    from PIL import ImageDraw
                    draw = ImageDraw.Draw(mask)
                    draw.rectangle([x1, y1, x2, y2], fill=255)
                    return mask
            except:
                pass
        
        # 根据操作类型生成默认遮罩
        if operation == "bg_replace":
            return self.auto_generate_background_mask(image)
        elif operation in ["object_remove", "inpaint"]:
            return self.auto_generate_object_mask(image)
        
        return None

    def auto_generate_background_mask(self, image: Image.Image) -> Image.Image:
        """自动生成背景遮罩"""
        
        # 简单的边缘检测方法生成背景遮罩
        # 在实际应用中，这里可以集成更复杂的分割算法
        
        img_array = np.array(image)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # 使用GrabCut算法进行前景背景分割
        mask = np.zeros(gray.shape[:2], np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        height, width = gray.shape
        rect = (10, 10, width-10, height-10)  # 假设前景在中央区域
        
        cv2.grabCut(img_array, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        
        # 生成背景遮罩
        bg_mask = np.where((mask == 2) | (mask == 0), 255, 0).astype(np.uint8)
        
        return Image.fromarray(bg_mask, mode="L")

    def generate_cache_key(self, inputs: Dict[str, Any]) -> str:
        """生成缓存键"""
        
        key_parts = [
            inputs["operation"],
            str(inputs["strength"]),
            inputs["prompt"][:100],  # 限制提示词长度
            str(inputs["image_size"]),
            inputs.get("blend_mode", ""),
            inputs.get("quality_level", "standard")
        ]
        
        return self.cache_manager.generate_key("image_edit", key_parts)

    def format_output(self, result: Dict[str, Any], estimated_cost: float) -> Tuple:
        """格式化输出结果"""
        
        edited_image = result["edited_image"]
        edit_mask = result.get("edit_mask")
        description = result["description"]
        metadata = result.get("metadata", {})
        
        # 转换图像格式
        if isinstance(edited_image, Image.Image):
            edited_tensor = self.pil_to_tensor(edited_image)
        else:
            edited_tensor = edited_image
        
        # 转换遮罩格式
        if edit_mask is not None:
            if isinstance(edit_mask, Image.Image):
                mask_tensor = self.pil_to_tensor(edit_mask, mode="L")
            else:
                mask_tensor = edit_mask
        else:
            # 创建空遮罩
            mask_tensor = torch.zeros((1, edited_tensor.shape[1], edited_tensor.shape[2]))
        
        # 生成处理信息
        processing_info = json.dumps({
            "operation": metadata.get("operation", "unknown"),
            "strength": metadata.get("strength", 0.0),
            "quality": metadata.get("quality_level", "standard"),
            "model": metadata.get("model_used", "gemini-2.0-flash-exp"),
            "timestamp": self.cost_tracker.get_current_timestamp()
        }, ensure_ascii=False, indent=2)
        
        return (
            edited_tensor,
            mask_tensor,
            description,
            estimated_cost,
            processing_info
        )