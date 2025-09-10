"""
ComfyUI-Gemini-Pro-Vision 风格迁移模块
支持各种艺术风格迁移和风格转换功能

核心功能：
- 艺术风格迁移 (Artistic Style Transfer)
- 摄影风格转换 (Photography Style)
- 时代风格模拟 (Era Simulation)
- 文化风格适配 (Cultural Adaptation)
- 自定义风格学习 (Custom Style Learning)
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

class GeminiStyleTransfer(GeminiBaseNode):
    """
    Gemini风格迁移节点
    支持多种风格迁移和艺术转换功能
    """
    
    # 风格类别
    STYLE_CATEGORIES = {
        "artistic": [
            "油画", "水彩", "素描", "版画", "抽象派", "印象派", 
            "立体派", "表现主义", "超现实主义", "点彩派"
        ],
        "photography": [
            "黑白摄影", "胶片风", "LOMO", "HDR", "长曝光", 
            "微距", "街头摄影", "肖像摄影", "风光摄影"
        ],
        "era": [
            "维多利亚时代", "新艺术", "装饰艺术", "现代主义", 
            "后现代", "巴洛克", "洛可可", "新古典主义"
        ],
        "cultural": [
            "中国水墨", "日式浮世绘", "欧洲古典", "美式波普", 
            "墨西哥壁画", "非洲部落", "印度细密画", "波斯细密画"
        ],
        "digital": [
            "赛博朋克", "蒸汽朋克", "低聚合", "像素艺术", 
            "霓虹风", "合成波", "故障艺术", "等距像素"
        ]
    }
    
    # 迁移强度
    TRANSFER_INTENSITY = [
        "subtle",      # 微妙 (0.2-0.4)
        "moderate",    # 适中 (0.4-0.6)
        "strong",      # 强烈 (0.6-0.8)
        "dramatic",    # 戏剧化 (0.8-1.0)
        "complete"     # 完全转换 (1.0)
    ]
    
    # 保持特性
    PRESERVATION_OPTIONS = [
        "structure",    # 保持结构
        "color",       # 保持颜色
        "texture",     # 保持纹理
        "details",     # 保持细节
        "composition", # 保持构图
        "lighting"     # 保持光照
    ]
    
    # 风格融合模式
    STYLE_BLEND_MODES = [
        "replace",     # 替换原风格
        "overlay",     # 叠加风格
        "multiply",    # 混合风格
        "screen",      # 滤色风格
        "soft_light",  # 柔光风格
        "hard_light"   # 强光风格
    ]

    @classmethod
    def INPUT_TYPES(cls):
        # 创建所有风格选项
        all_styles = []
        for category, styles in cls.STYLE_CATEGORIES.items():
            all_styles.extend([f"{category}:{style}" for style in styles])
        
        return {
            "required": {
                "input_image": ("IMAGE",),
                "style_prompt": ("STRING", {
                    "multiline": True,
                    "default": "将图像转换为油画风格",
                    "placeholder": "描述想要的风格效果"
                }),
                "style_category": (list(cls.STYLE_CATEGORIES.keys()), {"default": "artistic"}),
                "predefined_style": (["custom"] + all_styles, {"default": "custom"}),
                "transfer_intensity": (cls.TRANSFER_INTENSITY, {"default": "moderate"}),
                "quality_level": (["draft", "standard", "premium", "ultra"], {"default": "standard"})
            },
            "optional": {
                "reference_style_image": ("IMAGE",),
                "preservation_settings": (cls.PRESERVATION_OPTIONS, {"default": "structure"}),
                "style_blend_mode": (cls.STYLE_BLEND_MODES, {"default": "replace"}),
                "custom_style_strength": ("FLOAT", {
                    "default": 0.7, 
                    "min": 0.1, 
                    "max": 1.0, 
                    "step": 0.05,
                    "display": "slider"
                }),
                "detail_preservation": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "display": "slider"
                }),
                "color_adaptation": ("BOOLEAN", {"default": True}),
                "texture_enhancement": ("BOOLEAN", {"default": True}),
                "edge_preservation": ("BOOLEAN", {"default": True}),
                "multiple_styles": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "多个风格，用逗号分隔"
                }),
                "style_weight": ("STRING", {
                    "default": "1.0",
                    "placeholder": "风格权重，用逗号分隔"
                }),
                "negative_style": ("STRING", {
                    "multiline": True,
                    "default": "低质量，失真，不自然",
                    "placeholder": "不希望的风格特征"
                }),
                "api_key": ("STRING", {"default": ""}),
                "custom_model": ("STRING", {"default": "gemini-2.0-flash-exp"})
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("styled_image", "style_description", "estimated_cost", "style_analysis", "processing_info")
    
    FUNCTION = "transfer_style"
    CATEGORY = "🌟 Gemini Nodes"

    def __init__(self):
        super().__init__()
        self.cache_manager = CacheManager()
        
        # 风格描述模板
        self.style_descriptions = {
            "artistic": {
                "油画": "厚重的笔触，丰富的色彩层次，经典的油画质感",
                "水彩": "透明的颜料，柔和的色彩渐变，纸张纹理感",
                "素描": "精确的线条，细腻的明暗对比，铅笔质感",
                "版画": "强烈的对比，简洁的线条，木刻版画风格",
                "抽象派": "几何形状，纯色块，现代抽象艺术风格",
                "印象派": "光影变化，色彩斑点，19世纪印象主义风格"
            },
            "photography": {
                "黑白摄影": "经典黑白色调，丰富的灰度层次，胶片质感",
                "胶片风": "温暖色调，颗粒感，复古胶片摄影风格",
                "HDR": "高动态范围，细节丰富，饱和度增强",
                "街头摄影": "纪实风格，自然抓拍，城市街头氛围"
            },
            "digital": {
                "赛博朋克": "霓虹色彩，未来科技感，暗黑城市风格",
                "蒸汽朋克": "机械质感，复古工业风，维多利亚时代科幻",
                "像素艺术": "8位游戏风格，像素化效果，复古游戏美学"
            }
        }

    def transfer_style(self, input_image, style_prompt: str = "", 
                      style_category: str = "artistic", predefined_style: str = "custom",
                      transfer_intensity: str = "moderate", quality_level: str = "standard",
                      **kwargs):
        """
        主要的风格迁移方法
        """
        try:
            # 预处理输入
            processed_inputs = self.preprocess_style_inputs(
                input_image=input_image,
                style_prompt=style_prompt,
                style_category=style_category,
                predefined_style=predefined_style,
                transfer_intensity=transfer_intensity,
                quality_level=quality_level,
                **kwargs
            )
            
            # 估算成本
            estimated_cost = self.cost_tracker.estimate_operation_cost(
                operation="style_transfer",
                quality=quality_level,
                complexity=self.get_style_complexity(style_category, predefined_style),
                image_size=processed_inputs["image_size"]
            )
            
            # 检查缓存
            cache_key = self.generate_style_cache_key(processed_inputs)
            cached_result = self.cache_manager.get_cached_result(cache_key)
            
            if cached_result:
                print("🎯 使用缓存的风格迁移结果")
                return self.format_cached_result(cached_result, estimated_cost)
            
            # 执行风格迁移操作
            style_result = asyncio.run(self.perform_style_transfer(processed_inputs))
            
            # 后处理结果
            final_result = self.postprocess_style_result(style_result, processed_inputs)
            
            # 缓存结果
            self.cache_manager.cache_result(cache_key, final_result)
            
            # 记录成本
            self.cost_tracker.record_operation_cost("style_transfer", estimated_cost)
            
            return self.format_style_output(final_result, estimated_cost)
            
        except Exception as e:
            print(f"❌ 风格迁移失败: {str(e)}")
            return self.create_error_output(str(e))

    def preprocess_style_inputs(self, input_image, style_prompt: str, style_category: str,
                               predefined_style: str, transfer_intensity: str, 
                               quality_level: str, **kwargs) -> Dict[str, Any]:
        """预处理风格迁移输入"""
        
        # 转换图像格式
        if isinstance(input_image, torch.Tensor):
            if input_image.dim() == 4:
                input_image = input_image.squeeze(0)
            pil_image = self.tensor_to_pil(input_image)
        else:
            pil_image = input_image
        
        # 处理参考风格图像
        reference_style_image = kwargs.get("reference_style_image")
        if reference_style_image is not None:
            if isinstance(reference_style_image, torch.Tensor):
                if reference_style_image.dim() == 4:
                    reference_style_image = reference_style_image.squeeze(0)
                reference_pil = self.tensor_to_pil(reference_style_image)
            else:
                reference_pil = reference_style_image
        else:
            reference_pil = None
        
        # 处理强度设置
        intensity_value = self.get_intensity_value(transfer_intensity)
        custom_strength = kwargs.get("custom_style_strength", intensity_value)
        
        # 处理多风格设置
        multiple_styles = kwargs.get("multiple_styles", "")
        style_weights = self.parse_style_weights(kwargs.get("style_weight", "1.0"))
        
        # 构建完整风格提示词
        full_style_prompt = self.build_style_prompt(
            style_prompt, style_category, predefined_style, multiple_styles, kwargs
        )
        
        return {
            "image": pil_image,
            "reference_style_image": reference_pil,
            "style_prompt": full_style_prompt,
            "style_category": style_category,
            "predefined_style": predefined_style,
            "transfer_intensity": transfer_intensity,
            "intensity_value": custom_strength,
            "multiple_styles": multiple_styles.split(",") if multiple_styles else [],
            "style_weights": style_weights,
            "preservation_settings": kwargs.get("preservation_settings", "structure"),
            "style_blend_mode": kwargs.get("style_blend_mode", "replace"),
            "detail_preservation": kwargs.get("detail_preservation", 0.5),
            "color_adaptation": kwargs.get("color_adaptation", True),
            "texture_enhancement": kwargs.get("texture_enhancement", True),
            "edge_preservation": kwargs.get("edge_preservation", True),
            "negative_style": kwargs.get("negative_style", ""),
            "quality_level": quality_level,
            "image_size": pil_image.size,
            "api_key": kwargs.get("api_key"),
            "custom_model": kwargs.get("custom_model", "gemini-2.0-flash-exp")
        }

    def build_style_prompt(self, style_prompt: str, style_category: str, 
                          predefined_style: str, multiple_styles: str, kwargs: Dict) -> str:
        """构建完整的风格提示词"""
        
        prompt_parts = []
        
        # 基础风格描述
        if predefined_style != "custom" and ":" in predefined_style:
            category, style_name = predefined_style.split(":", 1)
            if category in self.style_descriptions and style_name in self.style_descriptions[category]:
                style_desc = self.style_descriptions[category][style_name]
                prompt_parts.append(f"风格特征：{style_desc}")
        
        # 用户自定义风格描述
        if style_prompt:
            prompt_parts.append(f"风格要求：{style_prompt}")
        
        # 多风格融合
        if multiple_styles:
            styles_list = [s.strip() for s in multiple_styles.split(",") if s.strip()]
            if styles_list:
                prompt_parts.append(f"融合风格：{', '.join(styles_list)}")
        
        # 保持特性设置
        preservation = kwargs.get("preservation_settings", "structure")
        preservation_desc = {
            "structure": "保持原图的基本结构和构图",
            "color": "保持原图的主要色彩特征", 
            "texture": "保持原图的纹理细节",
            "details": "保持原图的重要细节",
            "composition": "保持原图的构图布局",
            "lighting": "保持原图的光照效果"
        }.get(preservation, "")
        
        if preservation_desc:
            prompt_parts.append(f"保持特性：{preservation_desc}")
        
        # 质量要求
        quality_level = kwargs.get("quality_level", "standard")
        quality_desc = {
            "draft": "快速转换，保持基本质量",
            "standard": "标准质量，平衡效果和速度",
            "premium": "高质量转换，精细处理细节",
            "ultra": "超高质量，追求完美的风格转换效果"
        }.get(quality_level, "")
        
        prompt_parts.append(f"质量要求：{quality_desc}")
        
        # 特殊处理选项
        special_options = []
        if kwargs.get("color_adaptation", True):
            special_options.append("智能色彩适配")
        if kwargs.get("texture_enhancement", True):
            special_options.append("纹理增强")
        if kwargs.get("edge_preservation", True):
            special_options.append("边缘保护")
        
        if special_options:
            prompt_parts.append(f"特殊处理：{', '.join(special_options)}")
        
        return "\n".join(prompt_parts)

    def get_intensity_value(self, intensity: str) -> float:
        """获取强度数值"""
        
        intensity_map = {
            "subtle": 0.3,
            "moderate": 0.6,
            "strong": 0.8,
            "dramatic": 0.9,
            "complete": 1.0
        }
        
        return intensity_map.get(intensity, 0.6)

    def parse_style_weights(self, weight_str: str) -> List[float]:
        """解析风格权重"""
        
        try:
            weights = [float(w.strip()) for w in weight_str.split(",") if w.strip()]
            # 归一化权重
            total = sum(weights)
            if total > 0:
                return [w / total for w in weights]
            else:
                return [1.0]
        except:
            return [1.0]

    async def perform_style_transfer(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行风格迁移操作"""
        
        client = self.get_client(inputs.get("api_key"))
        
        try:
            # 根据是否有多风格选择不同的处理方式
            if inputs["multiple_styles"]:
                result = await self.perform_multi_style_transfer(client, inputs)
            elif inputs["reference_style_image"] is not None:
                result = await self.perform_reference_style_transfer(client, inputs)
            else:
                result = await self.perform_single_style_transfer(client, inputs)
            
            return result
            
        except Exception as e:
            print(f"❌ 风格迁移执行失败: {str(e)}")
            raise

    async def perform_single_style_transfer(self, client: GeminiClient, 
                                          inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行单一风格迁移"""
        
        response = await client.transfer_style(
            image=inputs["image"],
            style_prompt=inputs["style_prompt"],
            style_strength=inputs["intensity_value"],
            preservation_level=inputs["detail_preservation"],
            blend_mode=inputs["style_blend_mode"],
            negative_prompt=inputs["negative_style"],
            quality_level=inputs["quality_level"],
            model=inputs["custom_model"]
        )
        
        return {
            "styled_image": response.get("image"),
            "style_description": f"风格迁移完成 - {inputs['predefined_style']}",
            "style_analysis": response.get("style_analysis", ""),
            "metadata": {
                "operation": "single_style_transfer",
                "style": inputs["predefined_style"],
                "intensity": inputs["intensity_value"],
                "preservation": inputs["preservation_settings"]
            }
        }

    async def perform_reference_style_transfer(self, client: GeminiClient, 
                                             inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行基于参考图像的风格迁移"""
        
        response = await client.transfer_style_from_reference(
            content_image=inputs["image"],
            style_image=inputs["reference_style_image"],
            style_prompt=inputs["style_prompt"],
            style_strength=inputs["intensity_value"],
            preservation_settings=inputs["preservation_settings"],
            blend_mode=inputs["style_blend_mode"],
            model=inputs["custom_model"]
        )
        
        return {
            "styled_image": response.get("image"),
            "style_description": "基于参考图像的风格迁移完成",
            "style_analysis": response.get("style_analysis", ""),
            "metadata": {
                "operation": "reference_style_transfer",
                "has_reference": True,
                "intensity": inputs["intensity_value"]
            }
        }

    async def perform_multi_style_transfer(self, client: GeminiClient, 
                                         inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行多风格融合迁移"""
        
        styles = inputs["multiple_styles"]
        weights = inputs["style_weights"]
        
        # 确保权重数量匹配风格数量
        if len(weights) < len(styles):
            weights.extend([1.0] * (len(styles) - len(weights)))
        
        response = await client.transfer_multiple_styles(
            image=inputs["image"],
            styles=styles,
            style_weights=weights[:len(styles)],
            style_prompt=inputs["style_prompt"],
            blend_mode=inputs["style_blend_mode"],
            overall_strength=inputs["intensity_value"],
            model=inputs["custom_model"]
        )
        
        return {
            "styled_image": response.get("image"),
            "style_description": f"多风格融合完成 - {len(styles)}种风格",
            "style_analysis": response.get("style_analysis", ""),
            "metadata": {
                "operation": "multi_style_transfer",
                "style_count": len(styles),
                "styles": styles,
                "weights": weights[:len(styles)]
            }
        }

    def get_style_complexity(self, style_category: str, predefined_style: str) -> str:
        """获取风格迁移的复杂度"""
        
        complexity_map = {
            "artistic": "high",
            "photography": "medium", 
            "era": "high",
            "cultural": "high",
            "digital": "medium"
        }
        
        base_complexity = complexity_map.get(style_category, "medium")
        
        # 特殊风格的复杂度调整
        if "抽象" in predefined_style or "印象" in predefined_style:
            return "high"
        elif "像素" in predefined_style or "黑白" in predefined_style:
            return "low"
        
        return base_complexity

    def generate_style_cache_key(self, inputs: Dict[str, Any]) -> str:
        """生成风格迁移的缓存键"""
        
        key_parts = [
            inputs["style_category"],
            inputs["predefined_style"],
            str(inputs["intensity_value"]),
            inputs["style_prompt"][:100],
            str(inputs["image_size"]),
            inputs.get("preservation_settings", ""),
            inputs.get("style_blend_mode", "")
        ]
        
        return self.cache_manager.generate_key("style_transfer", key_parts)

    def format_style_output(self, result: Dict[str, Any], estimated_cost: float) -> Tuple:
        """格式化风格迁移输出结果"""
        
        styled_image = result["styled_image"]
        style_description = result["style_description"]
        style_analysis = result.get("style_analysis", "")
        metadata = result.get("metadata", {})
        
        # 转换图像格式
        if isinstance(styled_image, Image.Image):
            styled_tensor = self.pil_to_tensor(styled_image)
        else:
            styled_tensor = styled_image
        
        # 生成处理信息
        processing_info = json.dumps({
            "operation": metadata.get("operation", "style_transfer"),
            "style": metadata.get("style", "unknown"),
            "intensity": metadata.get("intensity", 0.0),
            "preservation": metadata.get("preservation", "structure"),
            "style_count": metadata.get("style_count", 1),
            "model": metadata.get("model_used", "gemini-2.0-flash-exp"),
            "timestamp": self.cost_tracker.get_current_timestamp()
        }, ensure_ascii=False, indent=2)
        
        return (
            styled_tensor,
            style_description,
            estimated_cost,
            style_analysis,
            processing_info
        )