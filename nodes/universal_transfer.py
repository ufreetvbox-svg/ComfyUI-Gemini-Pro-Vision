"""
ComfyUI-Gemini-Pro-Vision 万物迁移模块
支持各种类型的特征迁移和转换功能

核心功能：
- 人脸迁移 (Face Transfer)
- 发型迁移 (Hairstyle Transfer)
- 服装迁移 (Clothing Transfer)
- 背景迁移 (Background Transfer)
- 物品迁移 (Object Transfer)
- 姿态迁移 (Pose Transfer)
- 表情迁移 (Expression Transfer)
- 年龄迁移 (Age Transfer)
- 性别迁移 (Gender Transfer)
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

class GeminiUniversalTransfer(GeminiBaseNode):
    """
    Gemini万物迁移节点
    支持各种特征的精确迁移和转换
    """
    
    # 迁移类型
    TRANSFER_TYPES = [
        "face",         # 人脸迁移
        "hairstyle",    # 发型迁移
        "clothing",     # 服装迁移
        "background",   # 背景迁移
        "object",       # 物品迁移
        "pose",         # 姿态迁移
        "expression",   # 表情迁移
        "age",          # 年龄迁移
        "gender",       # 性别迁移
        "makeup",       # 妆容迁移
        "accessories",  # 配饰迁移
        "lighting",     # 光照迁移
        "texture",      # 纹理迁移
        "color_scheme", # 配色迁移
        "artistic_style" # 艺术风格迁移
    ]
    
    # 迁移强度
    TRANSFER_INTENSITY = [
        "minimal",      # 最小 (0.1-0.3)
        "subtle",       # 微妙 (0.3-0.5)
        "moderate",     # 适中 (0.5-0.7)
        "strong",       # 强烈 (0.7-0.9)
        "complete"      # 完全 (0.9-1.0)
    ]
    
    # 融合模式
    BLENDING_MODES = [
        "natural",      # 自然融合
        "artistic",     # 艺术化融合
        "dramatic",     # 戏剧化融合
        "seamless",     # 无缝融合
        "layered",      # 分层融合
        "gradient",     # 渐变融合
        "precise"       # 精确融合
    ]
    
    # 身份保持级别
    IDENTITY_PRESERVATION = [
        "none",         # 不保持
        "minimal",      # 最小保持
        "partial",      # 部分保持
        "strong",       # 强保持
        "complete"      # 完全保持
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_image": ("IMAGE",),
                "target_image": ("IMAGE",),
                "transfer_type": (cls.TRANSFER_TYPES, {"default": "face"}),
                "transfer_prompt": ("STRING", {
                    "multiline": True,
                    "default": "将源图像的特征迁移到目标图像",
                    "placeholder": "描述具体的迁移要求"
                }),
                "transfer_intensity": (cls.TRANSFER_INTENSITY, {"default": "moderate"}),
                "preserve_identity": (cls.IDENTITY_PRESERVATION, {"default": "strong"})
            },
            "optional": {
                "specific_region": ("STRING", {
                    "default": "",
                    "placeholder": "指定迁移区域，如'眼部'、'嘴部'等"
                }),
                "blending_mode": (cls.BLENDING_MODES, {"default": "natural"}),
                "detail_level": (["low", "medium", "high", "ultra"], {"default": "medium"}),
                "custom_intensity": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.1,
                    "max": 1.0,
                    "step": 0.05,
                    "display": "slider"
                }),
                "preservation_mask": ("MASK",),
                "reference_points": ("STRING", {
                    "default": "",
                    "placeholder": "关键点坐标，格式：x1,y1;x2,y2"
                }),
                "color_adaptation": ("BOOLEAN", {"default": True}),
                "texture_preservation": ("BOOLEAN", {"default": True}),
                "edge_smoothing": ("BOOLEAN", {"default": True}),
                "lighting_adjustment": ("BOOLEAN", {"default": True}),
                "symmetry_correction": ("BOOLEAN", {"default": False}),
                "multiple_transfers": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "多重迁移，每行一个类型:强度"
                }),
                "quality_level": (["draft", "standard", "premium", "ultra"], {"default": "standard"}),
                "negative_prompt": ("STRING", {
                    "multiline": True,
                    "default": "不自然，失真，不协调",
                    "placeholder": "不希望的效果"
                }),
                "api_key": ("STRING", {"default": ""}),
                "custom_model": ("STRING", {"default": "gemini-2.0-flash-exp"})
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("transferred_image", "transfer_mask", "transfer_description", "estimated_cost", "transfer_analysis", "processing_info")
    
    FUNCTION = "transfer_features"
    CATEGORY = "🌟 Gemini Nodes"

    def __init__(self):
        super().__init__()
        self.cache_manager = CacheManager()
        
        # 迁移类型的详细描述
        self.transfer_descriptions = {
            "face": "精确迁移面部特征，包括五官形状和肤色",
            "hairstyle": "迁移发型样式，包括发色、长度和造型",
            "clothing": "迁移服装样式，保持合适的贴合和材质",
            "background": "替换背景环境，保持前景物体完整",
            "object": "迁移特定物体，确保尺寸和位置合理",
            "pose": "迁移身体姿态，保持自然的动作",
            "expression": "迁移面部表情，保持自然的情感表达",
            "age": "调整年龄特征，如皱纹、肤质等",
            "gender": "转换性别特征，包括面部轮廓和特征",
            "makeup": "迁移妆容效果，包括眼妆、口红等",
            "accessories": "迁移配饰，如眼镜、帽子、首饰等",
            "lighting": "迁移光照效果，包括方向和色温",
            "texture": "迁移表面纹理，如皮肤质感、材质等",
            "color_scheme": "迁移整体配色方案",
            "artistic_style": "迁移艺术风格特征"
        }

    def transfer_features(self, source_image, target_image, transfer_type: str = "face",
                         transfer_prompt: str = "", transfer_intensity: str = "moderate",
                         preserve_identity: str = "strong", **kwargs):
        """
        主要的特征迁移方法
        """
        try:
            # 预处理输入
            processed_inputs = self.preprocess_transfer_inputs(
                source_image=source_image,
                target_image=target_image,
                transfer_type=transfer_type,
                transfer_prompt=transfer_prompt,
                transfer_intensity=transfer_intensity,
                preserve_identity=preserve_identity,
                **kwargs
            )
            
            # 估算成本
            estimated_cost = self.cost_tracker.estimate_operation_cost(
                operation="universal_transfer",
                transfer_type=transfer_type,
                quality=kwargs.get("quality_level", "standard"),
                complexity=self.get_transfer_complexity(transfer_type),
                image_size=processed_inputs["image_size"]
            )
            
            # 检查缓存
            cache_key = self.generate_transfer_cache_key(processed_inputs)
            cached_result = self.cache_manager.get_cached_result(cache_key)
            
            if cached_result:
                print("🎯 使用缓存的迁移结果")
                return self.format_cached_result(cached_result, estimated_cost)
            
            # 执行迁移操作
            transfer_result = asyncio.run(self.perform_transfer_operation(processed_inputs))
            
            # 后处理结果
            final_result = self.postprocess_transfer_result(transfer_result, processed_inputs)
            
            # 缓存结果
            self.cache_manager.cache_result(cache_key, final_result)
            
            # 记录成本
            self.cost_tracker.record_operation_cost("universal_transfer", estimated_cost)
            
            return self.format_transfer_output(final_result, estimated_cost)
            
        except Exception as e:
            print(f"❌ 特征迁移失败: {str(e)}")
            return self.create_error_output(str(e))

    def preprocess_transfer_inputs(self, source_image, target_image, transfer_type: str,
                                 transfer_prompt: str, transfer_intensity: str,
                                 preserve_identity: str, **kwargs) -> Dict[str, Any]:
        """预处理迁移输入"""
        
        # 转换源图像
        if isinstance(source_image, torch.Tensor):
            if source_image.dim() == 4:
                source_image = source_image.squeeze(0)
            source_pil = self.tensor_to_pil(source_image)
        else:
            source_pil = source_image
        
        # 转换目标图像
        if isinstance(target_image, torch.Tensor):
            if target_image.dim() == 4:
                target_image = target_image.squeeze(0)
            target_pil = self.tensor_to_pil(target_image)
        else:
            target_pil = target_image
        
        # 确保图像尺寸匹配
        if source_pil.size != target_pil.size:
            # 调整源图像尺寸以匹配目标图像
            source_pil = source_pil.resize(target_pil.size, Image.Resampling.LANCZOS)
        
        # 处理保持遮罩
        preservation_mask = kwargs.get("preservation_mask")
        if preservation_mask is not None:
            if isinstance(preservation_mask, torch.Tensor):
                mask_pil = self.tensor_to_pil(preservation_mask, mode="L")
            else:
                mask_pil = preservation_mask
        else:
            mask_pil = None
        
        # 处理强度值
        intensity_value = self.get_intensity_value(transfer_intensity)
        custom_intensity = kwargs.get("custom_intensity", intensity_value)
        
        # 处理多重迁移
        multiple_transfers = self.parse_multiple_transfers(kwargs.get("multiple_transfers", ""))
        
        # 处理参考点
        reference_points = self.parse_reference_points(kwargs.get("reference_points", ""))
        
        # 构建完整提示词
        full_prompt = self.build_transfer_prompt(
            transfer_prompt, transfer_type, preserve_identity, kwargs
        )
        
        return {
            "source_image": source_pil,
            "target_image": target_pil,
            "transfer_type": transfer_type,
            "transfer_prompt": full_prompt,
            "transfer_intensity": transfer_intensity,
            "intensity_value": custom_intensity,
            "preserve_identity": preserve_identity,
            "preservation_mask": mask_pil,
            "specific_region": kwargs.get("specific_region", ""),
            "blending_mode": kwargs.get("blending_mode", "natural"),
            "detail_level": kwargs.get("detail_level", "medium"),
            "reference_points": reference_points,
            "multiple_transfers": multiple_transfers,
            "color_adaptation": kwargs.get("color_adaptation", True),
            "texture_preservation": kwargs.get("texture_preservation", True),
            "edge_smoothing": kwargs.get("edge_smoothing", True),
            "lighting_adjustment": kwargs.get("lighting_adjustment", True),
            "symmetry_correction": kwargs.get("symmetry_correction", False),
            "quality_level": kwargs.get("quality_level", "standard"),
            "negative_prompt": kwargs.get("negative_prompt", ""),
            "image_size": target_pil.size,
            "api_key": kwargs.get("api_key"),
            "custom_model": kwargs.get("custom_model", "gemini-2.0-flash-exp")
        }

    def build_transfer_prompt(self, transfer_prompt: str, transfer_type: str,
                            preserve_identity: str, kwargs: Dict) -> str:
        """构建完整的迁移提示词"""
        
        prompt_parts = []
        
        # 基础迁移描述
        base_description = self.transfer_descriptions.get(transfer_type, "")
        prompt_parts.append(f"迁移类型：{base_description}")
        
        # 用户自定义描述
        if transfer_prompt:
            prompt_parts.append(f"迁移要求：{transfer_prompt}")
        
        # 特定区域
        specific_region = kwargs.get("specific_region", "")
        if specific_region:
            prompt_parts.append(f"迁移区域：{specific_region}")
        
        # 身份保持设置
        identity_desc = {
            "none": "不保持原有身份特征",
            "minimal": "最小程度保持身份特征",
            "partial": "部分保持重要身份特征",
            "strong": "强力保持身份特征",
            "complete": "完全保持原有身份"
        }.get(preserve_identity, "")
        
        prompt_parts.append(f"身份保持：{identity_desc}")
        
        # 质量和细节设置
        detail_level = kwargs.get("detail_level", "medium")
        detail_desc = {
            "low": "快速处理，保持基本质量",
            "medium": "标准细节处理",
            "high": "高精度细节处理",
            "ultra": "极致细节，完美迁移"
        }.get(detail_level, "")
        
        prompt_parts.append(f"细节水平：{detail_desc}")
        
        # 特殊处理选项
        special_options = []
        if kwargs.get("color_adaptation", True):
            special_options.append("智能色彩适配")
        if kwargs.get("texture_preservation", True):
            special_options.append("纹理保持")
        if kwargs.get("edge_smoothing", True):
            special_options.append("边缘平滑")
        if kwargs.get("lighting_adjustment", True):
            special_options.append("光照调整")
        if kwargs.get("symmetry_correction", False):
            special_options.append("对称校正")
        
        if special_options:
            prompt_parts.append(f"特殊处理：{', '.join(special_options)}")
        
        # 融合模式
        blending_mode = kwargs.get("blending_mode", "natural")
        blend_desc = {
            "natural": "自然融合，保持真实感",
            "artistic": "艺术化融合，增强视觉效果",
            "dramatic": "戏剧化融合，突出对比",
            "seamless": "无缝融合，消除边界",
            "layered": "分层融合，保持层次",
            "gradient": "渐变融合，平滑过渡",
            "precise": "精确融合，保持细节"
        }.get(blending_mode, "")
        
        prompt_parts.append(f"融合方式：{blend_desc}")
        
        return "\n".join(prompt_parts)

    def get_intensity_value(self, intensity: str) -> float:
        """获取强度数值"""
        
        intensity_map = {
            "minimal": 0.2,
            "subtle": 0.4,
            "moderate": 0.6,
            "strong": 0.8,
            "complete": 1.0
        }
        
        return intensity_map.get(intensity, 0.6)

    def parse_multiple_transfers(self, transfers_str: str) -> List[Dict[str, Any]]:
        """解析多重迁移设置"""
        
        transfers = []
        if not transfers_str.strip():
            return transfers
        
        lines = transfers_str.strip().split("\n")
        for line in lines:
            line = line.strip()
            if ":" in line:
                try:
                    transfer_type, intensity = line.split(":", 1)
                    transfers.append({
                        "type": transfer_type.strip(),
                        "intensity": float(intensity.strip())
                    })
                except:
                    continue
        
        return transfers

    def parse_reference_points(self, points_str: str) -> List[Tuple[int, int]]:
        """解析参考点坐标"""
        
        points = []
        if not points_str.strip():
            return points
        
        try:
            point_pairs = points_str.split(";")
            for pair in point_pairs:
                coords = pair.split(",")
                if len(coords) == 2:
                    x, y = int(coords[0].strip()), int(coords[1].strip())
                    points.append((x, y))
        except:
            pass
        
        return points

    async def perform_transfer_operation(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行迁移操作"""
        
        client = self.get_client(inputs.get("api_key"))
        
        try:
            transfer_type = inputs["transfer_type"]
            
            if inputs["multiple_transfers"]:
                result = await self.perform_multiple_transfers(client, inputs)
            elif transfer_type == "face":
                result = await self.perform_face_transfer(client, inputs)
            elif transfer_type == "hairstyle":
                result = await self.perform_hairstyle_transfer(client, inputs)
            elif transfer_type == "clothing":
                result = await self.perform_clothing_transfer(client, inputs)
            elif transfer_type == "pose":
                result = await self.perform_pose_transfer(client, inputs)
            elif transfer_type == "expression":
                result = await self.perform_expression_transfer(client, inputs)
            elif transfer_type == "age":
                result = await self.perform_age_transfer(client, inputs)
            elif transfer_type == "background":
                result = await self.perform_background_transfer(client, inputs)
            else:
                result = await self.perform_general_transfer(client, inputs)
            
            return result
            
        except Exception as e:
            print(f"❌ 迁移操作执行失败: {str(e)}")
            raise

    async def perform_face_transfer(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行人脸迁移"""
        
        response = await client.transfer_face(
            source_image=inputs["source_image"],
            target_image=inputs["target_image"],
            face_prompt=inputs["transfer_prompt"],
            transfer_intensity=inputs["intensity_value"],
            preserve_identity=inputs["preserve_identity"],
            specific_region=inputs["specific_region"],
            blending_mode=inputs["blending_mode"],
            reference_points=inputs["reference_points"],
            model=inputs["custom_model"]
        )
        
        return {
            "transferred_image": response.get("image"),
            "transfer_mask": response.get("face_mask"),
            "transfer_description": "人脸迁移完成",
            "transfer_analysis": response.get("analysis", ""),
            "metadata": {
                "operation": "face_transfer",
                "intensity": inputs["intensity_value"],
                "preservation": inputs["preserve_identity"],
                "region": inputs["specific_region"]
            }
        }

    async def perform_hairstyle_transfer(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行发型迁移"""
        
        response = await client.transfer_hairstyle(
            source_image=inputs["source_image"],
            target_image=inputs["target_image"],
            hair_prompt=inputs["transfer_prompt"],
            transfer_intensity=inputs["intensity_value"],
            color_adaptation=inputs["color_adaptation"],
            texture_preservation=inputs["texture_preservation"],
            model=inputs["custom_model"]
        )
        
        return {
            "transferred_image": response.get("image"),
            "transfer_mask": response.get("hair_mask"),
            "transfer_description": "发型迁移完成",
            "transfer_analysis": response.get("analysis", ""),
            "metadata": {
                "operation": "hairstyle_transfer",
                "intensity": inputs["intensity_value"],
                "color_adapted": inputs["color_adaptation"]
            }
        }

    async def perform_pose_transfer(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行姿态迁移"""
        
        response = await client.transfer_pose(
            source_image=inputs["source_image"],
            target_image=inputs["target_image"],
            pose_prompt=inputs["transfer_prompt"],
            transfer_intensity=inputs["intensity_value"],
            preserve_identity=inputs["preserve_identity"],
            symmetry_correction=inputs["symmetry_correction"],
            reference_points=inputs["reference_points"],
            model=inputs["custom_model"]
        )
        
        return {
            "transferred_image": response.get("image"),
            "transfer_mask": response.get("pose_mask"),
            "transfer_description": "姿态迁移完成",
            "transfer_analysis": response.get("analysis", ""),
            "metadata": {
                "operation": "pose_transfer",
                "intensity": inputs["intensity_value"],
                "symmetry_corrected": inputs["symmetry_correction"]
            }
        }

    async def perform_multiple_transfers(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行多重迁移"""
        
        transfers = inputs["multiple_transfers"]
        
        response = await client.transfer_multiple_features(
            source_image=inputs["source_image"],
            target_image=inputs["target_image"],
            transfers=transfers,
            base_prompt=inputs["transfer_prompt"],
            preserve_identity=inputs["preserve_identity"],
            blending_mode=inputs["blending_mode"],
            quality_level=inputs["quality_level"],
            model=inputs["custom_model"]
        )
        
        return {
            "transferred_image": response.get("image"),
            "transfer_mask": response.get("combined_mask"),
            "transfer_description": f"多重迁移完成 - {len(transfers)}种特征",
            "transfer_analysis": response.get("analysis", ""),
            "metadata": {
                "operation": "multiple_transfers",
                "transfer_count": len(transfers),
                "transfers": transfers
            }
        }

    def get_transfer_complexity(self, transfer_type: str) -> str:
        """获取迁移复杂度"""
        
        complexity_map = {
            "face": "high",
            "hairstyle": "medium",
            "clothing": "high",
            "background": "low",
            "object": "medium",
            "pose": "high",
            "expression": "medium",
            "age": "high",
            "gender": "high",
            "makeup": "medium",
            "accessories": "low",
            "lighting": "medium",
            "texture": "medium",
            "color_scheme": "low",
            "artistic_style": "medium"
        }
        
        return complexity_map.get(transfer_type, "medium")

    def generate_transfer_cache_key(self, inputs: Dict[str, Any]) -> str:
        """生成迁移操作的缓存键"""
        
        key_parts = [
            inputs["transfer_type"],
            str(inputs["intensity_value"]),
            inputs["preserve_identity"],
            inputs["transfer_prompt"][:100],
            str(inputs["image_size"]),
            inputs.get("blending_mode", ""),
            inputs.get("specific_region", "")
        ]
        
        return self.cache_manager.generate_key("universal_transfer", key_parts)

    def format_transfer_output(self, result: Dict[str, Any], estimated_cost: float) -> Tuple:
        """格式化迁移输出结果"""
        
        transferred_image = result["transferred_image"]
        transfer_mask = result.get("transfer_mask")
        transfer_description = result["transfer_description"]
        transfer_analysis = result.get("transfer_analysis", "")
        metadata = result.get("metadata", {})
        
        # 转换图像格式
        if isinstance(transferred_image, Image.Image):
            transferred_tensor = self.pil_to_tensor(transferred_image)
        else:
            transferred_tensor = transferred_image
        
        # 转换遮罩格式
        if transfer_mask is not None:
            if isinstance(transfer_mask, Image.Image):
                mask_tensor = self.pil_to_tensor(transfer_mask, mode="L")
            else:
                mask_tensor = transfer_mask
        else:
            # 创建空遮罩
            mask_tensor = torch.zeros((1, transferred_tensor.shape[1], transferred_tensor.shape[2]))
        
        # 生成处理信息
        processing_info = json.dumps({
            "operation": metadata.get("operation", "universal_transfer"),
            "transfer_type": metadata.get("transfer_type", "unknown"),
            "intensity": metadata.get("intensity", 0.0),
            "preservation": metadata.get("preservation", "strong"),
            "region": metadata.get("region", ""),
            "transfer_count": metadata.get("transfer_count", 1),
            "model": metadata.get("model_used", "gemini-2.0-flash-exp"),
            "timestamp": self.cost_tracker.get_current_timestamp()
        }, ensure_ascii=False, indent=2)
        
        return (
            transferred_tensor,
            mask_tensor,
            transfer_description,
            estimated_cost,
            transfer_analysis,
            processing_info
        )