"""
ComfyUI-Gemini-Pro-Vision 多图像融合模块
支持多图像合成、图像融合、人脸替换等高级融合功能

核心功能：
- 多图像合成 (Multi-image Composition)
- 图像融合 (Image Blending)
- 人脸替换 (Face Swap)
- 服装迁移 (Clothing Transfer)
- 场景合成 (Scene Composition)
- 智能拼接 (Smart Collaging)
"""

import torch
import numpy as np
from PIL import Image, ImageFilter, ImageChops
import cv2
from typing import Optional, Tuple, Dict, Any, List, Union
import asyncio
import json
import math

from ..utils.gemini_client import GeminiBaseNode, GeminiClient
from ..utils.cost_tracker import CostTracker
from ..utils.quality_controller import QualityController
from ..utils.cache_manager import CacheManager

class GeminiImageFusion(GeminiBaseNode):
    """
    Gemini多图像融合节点
    支持各种图像融合和合成操作
    """
    
    # 融合模式
    FUSION_MODES = [
        "composition",        # 多图像合成
        "blending",          # 图像融合
        "face_swap",         # 人脸替换
        "clothing_transfer",  # 服装迁移
        "scene_merge",       # 场景合成
        "object_insertion",  # 物体插入
        "collage",          # 智能拼接
        "panorama",         # 全景合成
        "depth_merge"       # 深度融合
    ]
    
    # 对齐模式
    ALIGNMENT_MODES = [
        "auto",           # 自动对齐
        "manual",         # 手动对齐
        "feature_match",  # 特征匹配
        "geometric",      # 几何对齐
        "optical_flow"    # 光流对齐
    ]
    
    # 融合质量
    FUSION_QUALITY = [
        "fast",      # 快速融合
        "balanced",  # 平衡质量
        "premium",   # 高质量
        "ultra"      # 超高质量
    ]
    
    # 混合算法
    BLEND_ALGORITHMS = [
        "linear",        # 线性混合
        "poisson",       # 泊松混合
        "multiband",     # 多频带混合
        "seamless",      # 无缝混合
        "gradient",      # 梯度混合
        "alpha"          # Alpha混合
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "primary_image": ("IMAGE",),
                "fusion_mode": (cls.FUSION_MODES, {"default": "composition"}),
                "fusion_prompt": ("STRING", {
                    "multiline": True,
                    "default": "将多张图像自然融合成一个整体",
                    "placeholder": "描述融合效果和风格"
                }),
                "fusion_strength": ("FLOAT", {
                    "default": 0.7, 
                    "min": 0.1, 
                    "max": 1.0, 
                    "step": 0.05,
                    "display": "slider"
                }),
                "quality_level": (cls.FUSION_QUALITY, {"default": "balanced"})
            },
            "optional": {
                "secondary_image": ("IMAGE",),
                "tertiary_image": ("IMAGE",),
                "quaternary_image": ("IMAGE",),
                "quinary_image": ("IMAGE",),
                "fusion_mask": ("MASK",),
                "alignment_mode": (cls.ALIGNMENT_MODES, {"default": "auto"}),
                "blend_algorithm": (cls.BLEND_ALGORITHMS, {"default": "seamless"}),
                "composition_layout": ("STRING", {
                    "default": "auto",
                    "placeholder": "grid, horizontal, vertical, overlap, custom"
                }),
                "output_size": ("STRING", {
                    "default": "auto",
                    "placeholder": "width,height 或 auto"
                }),
                "preserve_aspect": ("BOOLEAN", {"default": True}),
                "detail_enhancement": ("BOOLEAN", {"default": True}),
                "color_harmony": ("BOOLEAN", {"default": True}),
                "negative_prompt": ("STRING", {
                    "multiline": True,
                    "default": "不自然的融合，明显的接缝，颜色不匹配",
                    "placeholder": "描述不希望出现的融合效果"
                }),
                "api_key": ("STRING", {"default": ""}),
                "custom_model": ("STRING", {"default": "gemini-2.0-flash-exp"})
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("fused_image", "fusion_mask", "fusion_description", "estimated_cost", "processing_info")
    
    FUNCTION = "fuse_images"
    CATEGORY = "🌟 Gemini Nodes"

    def __init__(self):
        super().__init__()
        self.cache_manager = CacheManager()
        
        # 融合操作的系统提示词模板
        self.fusion_prompts = {
            "composition": "将多张图像巧妙地组合成一个连贯的整体构图",
            "blending": "无缝融合多张图像，确保边缘自然过渡",
            "face_swap": "精确替换人脸，保持自然的肤色和光照一致性",
            "clothing_transfer": "将服装从一张图像转移到另一张，保持合适的贴合和褶皱",
            "scene_merge": "合并不同的场景元素，创造新的环境",
            "object_insertion": "将物体自然地插入到新场景中",
            "collage": "创造性地拼接多张图像，形成艺术化的拼贴效果",
            "panorama": "将多张图像拼接成宽幅全景图像",
            "depth_merge": "根据深度信息智能融合图像"
        }

    def fuse_images(self, primary_image, fusion_mode: str = "composition", 
                   fusion_prompt: str = "", fusion_strength: float = 0.7,
                   quality_level: str = "balanced", **kwargs):
        """
        主要的图像融合方法
        """
        try:
            # 收集所有输入图像
            input_images = self.collect_input_images(primary_image, **kwargs)
            
            if len(input_images) < 2:
                return self.create_error_output("至少需要两张图像才能进行融合操作")
            
            # 预处理输入
            processed_inputs = self.preprocess_fusion_inputs(
                images=input_images,
                fusion_prompt=fusion_prompt,
                fusion_mode=fusion_mode,
                fusion_strength=fusion_strength,
                quality_level=quality_level,
                **kwargs
            )
            
            # 估算成本
            estimated_cost = self.cost_tracker.estimate_operation_cost(
                operation="image_fusion",
                quality=quality_level,
                image_count=len(input_images),
                complexity=self.get_fusion_complexity(fusion_mode)
            )
            
            # 检查缓存
            cache_key = self.generate_fusion_cache_key(processed_inputs)
            cached_result = self.cache_manager.get_cached_result(cache_key)
            
            if cached_result:
                print("🎯 使用缓存的融合结果")
                return self.format_cached_result(cached_result, estimated_cost)
            
            # 执行融合操作
            fusion_result = asyncio.run(self.perform_fusion_operation(processed_inputs))
            
            # 后处理结果
            final_result = self.postprocess_fusion_result(fusion_result, processed_inputs)
            
            # 缓存结果
            self.cache_manager.cache_result(cache_key, final_result)
            
            # 记录成本
            self.cost_tracker.record_operation_cost("image_fusion", estimated_cost)
            
            return self.format_fusion_output(final_result, estimated_cost)
            
        except Exception as e:
            print(f"❌ 图像融合失败: {str(e)}")
            return self.create_error_output(str(e))

    def collect_input_images(self, primary_image, **kwargs) -> List[Image.Image]:
        """收集所有输入图像"""
        
        images = []
        
        # 主图像
        if isinstance(primary_image, torch.Tensor):
            if primary_image.dim() == 4:
                primary_image = primary_image.squeeze(0)
            images.append(self.tensor_to_pil(primary_image))
        else:
            images.append(primary_image)
        
        # 其他图像
        for key in ["secondary_image", "tertiary_image", "quaternary_image", "quinary_image"]:
            img = kwargs.get(key)
            if img is not None:
                if isinstance(img, torch.Tensor):
                    if img.dim() == 4:
                        img = img.squeeze(0)
                    images.append(self.tensor_to_pil(img))
                else:
                    images.append(img)
        
        return images

    def preprocess_fusion_inputs(self, images: List[Image.Image], fusion_prompt: str,
                               fusion_mode: str, fusion_strength: float, 
                               quality_level: str, **kwargs) -> Dict[str, Any]:
        """预处理融合输入"""
        
        # 处理输出尺寸
        output_size = self.determine_output_size(images, kwargs.get("output_size", "auto"))
        
        # 调整图像尺寸
        resized_images = self.resize_images_for_fusion(images, output_size, fusion_mode, 
                                                     kwargs.get("preserve_aspect", True))
        
        # 处理融合遮罩
        fusion_mask = kwargs.get("fusion_mask")
        if fusion_mask is not None:
            if isinstance(fusion_mask, torch.Tensor):
                fusion_mask = self.tensor_to_pil(fusion_mask, mode="L")
        
        # 构建完整提示词
        full_prompt = self.build_fusion_prompt(fusion_prompt, fusion_mode, len(images), kwargs)
        
        return {
            "images": resized_images,
            "primary_image": resized_images[0],
            "secondary_images": resized_images[1:],
            "fusion_mask": fusion_mask,
            "prompt": full_prompt,
            "negative_prompt": kwargs.get("negative_prompt", ""),
            "fusion_mode": fusion_mode,
            "fusion_strength": fusion_strength,
            "quality_level": quality_level,
            "alignment_mode": kwargs.get("alignment_mode", "auto"),
            "blend_algorithm": kwargs.get("blend_algorithm", "seamless"),
            "composition_layout": kwargs.get("composition_layout", "auto"),
            "output_size": output_size,
            "detail_enhancement": kwargs.get("detail_enhancement", True),
            "color_harmony": kwargs.get("color_harmony", True),
            "api_key": kwargs.get("api_key"),
            "custom_model": kwargs.get("custom_model", "gemini-2.0-flash-exp")
        }

    def determine_output_size(self, images: List[Image.Image], size_spec: str) -> Tuple[int, int]:
        """确定输出图像尺寸"""
        
        if size_spec == "auto":
            # 自动选择最大尺寸
            max_width = max(img.width for img in images)
            max_height = max(img.height for img in images)
            return (max_width, max_height)
        
        try:
            # 解析指定尺寸
            width, height = map(int, size_spec.split(","))
            return (width, height)
        except:
            # 默认使用第一张图像的尺寸
            return images[0].size

    def resize_images_for_fusion(self, images: List[Image.Image], target_size: Tuple[int, int],
                               fusion_mode: str, preserve_aspect: bool) -> List[Image.Image]:
        """为融合操作调整图像尺寸"""
        
        resized_images = []
        
        for i, img in enumerate(images):
            if fusion_mode == "panorama":
                # 全景模式保持高度，调整宽度
                if i == 0:
                    resized_img = img.resize(target_size, Image.Resampling.LANCZOS)
                else:
                    # 保持高度比例
                    height_ratio = target_size[1] / img.height
                    new_width = int(img.width * height_ratio)
                    resized_img = img.resize((new_width, target_size[1]), Image.Resampling.LANCZOS)
            elif preserve_aspect:
                # 保持纵横比
                img.thumbnail(target_size, Image.Resampling.LANCZOS)
                # 创建目标尺寸的画布并居中放置图像
                canvas = Image.new("RGB", target_size, (255, 255, 255))
                offset = ((target_size[0] - img.width) // 2, (target_size[1] - img.height) // 2)
                canvas.paste(img, offset)
                resized_img = canvas
            else:
                # 直接缩放到目标尺寸
                resized_img = img.resize(target_size, Image.Resampling.LANCZOS)
            
            resized_images.append(resized_img)
        
        return resized_images

    def build_fusion_prompt(self, fusion_prompt: str, fusion_mode: str, 
                          image_count: int, kwargs: Dict) -> str:
        """构建完整的融合提示词"""
        
        # 基础操作描述
        base_instruction = self.fusion_prompts.get(fusion_mode, "")
        
        # 质量要求
        quality_level = kwargs.get("quality_level", "balanced")
        quality_requirements = {
            "fast": "保持基本质量，快速处理",
            "balanced": "平衡质量和效率，确保自然融合",
            "premium": "高质量处理，精确对齐和无缝融合",
            "ultra": "极致质量，完美的融合效果和细节保持"
        }.get(quality_level, "")
        
        # 特殊要求
        special_requirements = []
        
        if kwargs.get("detail_enhancement", True):
            special_requirements.append("增强细节清晰度")
        
        if kwargs.get("color_harmony", True):
            special_requirements.append("确保色彩和谐统一")
        
        composition_layout = kwargs.get("composition_layout", "auto")
        if composition_layout != "auto":
            special_requirements.append(f"采用{composition_layout}布局方式")
        
        # 组合提示词
        full_prompt_parts = [
            f"操作类型：{base_instruction}",
            f"图像数量：{image_count}张图像",
            f"融合要求：{fusion_prompt}",
            f"质量标准：{quality_requirements}"
        ]
        
        if special_requirements:
            full_prompt_parts.append(f"特殊要求：{', '.join(special_requirements)}")
        
        full_prompt_parts.append("确保融合结果自然、和谐，无明显瑕疵和不协调感。")
        
        return "\n".join(full_prompt_parts)

    async def perform_fusion_operation(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行具体的融合操作"""
        
        client = self.get_client(inputs.get("api_key"))
        
        try:
            fusion_mode = inputs["fusion_mode"]
            
            if fusion_mode == "composition":
                result = await self.perform_composition(client, inputs)
            elif fusion_mode == "blending":
                result = await self.perform_blending(client, inputs)
            elif fusion_mode == "face_swap":
                result = await self.perform_face_swap(client, inputs)
            elif fusion_mode == "clothing_transfer":
                result = await self.perform_clothing_transfer(client, inputs)
            elif fusion_mode == "scene_merge":
                result = await self.perform_scene_merge(client, inputs)
            elif fusion_mode == "object_insertion":
                result = await self.perform_object_insertion(client, inputs)
            elif fusion_mode == "collage":
                result = await self.perform_collage(client, inputs)
            elif fusion_mode == "panorama":
                result = await self.perform_panorama(client, inputs)
            elif fusion_mode == "depth_merge":
                result = await self.perform_depth_merge(client, inputs)
            else:
                result = await self.perform_general_fusion(client, inputs)
            
            return result
            
        except Exception as e:
            print(f"❌ 融合操作执行失败: {str(e)}")
            raise

    async def perform_composition(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行多图像合成"""
        
        response = await client.compose_images(
            images=inputs["images"],
            composition_prompt=inputs["prompt"],
            layout=inputs["composition_layout"],
            fusion_strength=inputs["fusion_strength"],
            quality_level=inputs["quality_level"],
            model=inputs["custom_model"]
        )
        
        return {
            "fused_image": response.get("image"),
            "fusion_mask": response.get("composition_mask"),
            "description": f"多图像合成完成 - {len(inputs['images'])}张图像",
            "metadata": {
                "operation": "composition",
                "image_count": len(inputs["images"]),
                "layout": inputs["composition_layout"]
            }
        }

    async def perform_blending(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行图像融合"""
        
        # 预处理：计算最佳融合区域
        blend_regions = self.calculate_blend_regions(inputs["images"], inputs["blend_algorithm"])
        
        response = await client.blend_images(
            primary_image=inputs["primary_image"],
            secondary_images=inputs["secondary_images"],
            blend_regions=blend_regions,
            blend_algorithm=inputs["blend_algorithm"],
            fusion_strength=inputs["fusion_strength"],
            fusion_mask=inputs["fusion_mask"],
            model=inputs["custom_model"]
        )
        
        return {
            "fused_image": response.get("image"),
            "fusion_mask": response.get("blend_mask"),
            "description": f"图像融合完成 - 使用{inputs['blend_algorithm']}算法",
            "metadata": {
                "operation": "blending",
                "algorithm": inputs["blend_algorithm"],
                "blend_regions": len(blend_regions)
            }
        }

    async def perform_face_swap(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行人脸替换"""
        
        if len(inputs["images"]) < 2:
            raise ValueError("人脸替换需要至少两张图像")
        
        source_face = inputs["images"][0]
        target_face = inputs["images"][1]
        
        response = await client.swap_faces(
            source_image=source_face,
            target_image=target_face,
            face_prompt=inputs["prompt"],
            preservation_level=inputs["fusion_strength"],
            quality_level=inputs["quality_level"],
            model=inputs["custom_model"]
        )
        
        return {
            "fused_image": response.get("image"),
            "fusion_mask": response.get("face_mask"),
            "description": "人脸替换完成",
            "metadata": {
                "operation": "face_swap",
                "preservation_level": inputs["fusion_strength"]
            }
        }

    async def perform_panorama(self, client: GeminiClient, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """执行全景拼接"""
        
        # 预处理：图像对齐和特征匹配
        aligned_images = self.align_images_for_panorama(inputs["images"])
        
        response = await client.create_panorama(
            images=aligned_images,
            panorama_prompt=inputs["prompt"],
            stitch_quality=inputs["quality_level"],
            alignment_mode=inputs["alignment_mode"],
            model=inputs["custom_model"]
        )
        
        return {
            "fused_image": response.get("image"),
            "fusion_mask": response.get("stitch_mask"),
            "description": f"全景拼接完成 - {len(inputs['images'])}张图像",
            "metadata": {
                "operation": "panorama",
                "image_count": len(inputs["images"]),
                "alignment": inputs["alignment_mode"]
            }
        }

    def calculate_blend_regions(self, images: List[Image.Image], algorithm: str) -> List[Dict]:
        """计算最佳融合区域"""
        
        regions = []
        
        if algorithm == "feature_match":
            # 基于特征匹配计算融合区域
            for i in range(1, len(images)):
                region = self.find_matching_features(images[0], images[i])
                regions.append(region)
        elif algorithm == "overlap":
            # 基于重叠区域计算
            for i in range(1, len(images)):
                region = self.find_overlap_region(images[0], images[i])
                regions.append(region)
        else:
            # 默认使用整图区域
            for img in images[1:]:
                regions.append({
                    "x": 0, "y": 0, 
                    "width": img.width, 
                    "height": img.height,
                    "blend_strength": 0.5
                })
        
        return regions

    def align_images_for_panorama(self, images: List[Image.Image]) -> List[Image.Image]:
        """为全景拼接对齐图像"""
        
        if len(images) <= 1:
            return images
        
        aligned_images = [images[0]]  # 第一张作为参考
        
        # 简化的对齐处理
        for i in range(1, len(images)):
            try:
                # 使用OpenCV进行特征匹配和对齐
                aligned_img = self.align_image_pair(images[i-1], images[i])
                aligned_images.append(aligned_img)
            except:
                # 对齐失败时使用原图
                aligned_images.append(images[i])
        
        return aligned_images

    def align_image_pair(self, img1: Image.Image, img2: Image.Image) -> Image.Image:
        """对齐两张图像"""
        
        # 转换为OpenCV格式
        cv_img1 = cv2.cvtColor(np.array(img1), cv2.COLOR_RGB2BGR)
        cv_img2 = cv2.cvtColor(np.array(img2), cv2.COLOR_RGB2BGR)
        
        # 特征检测和匹配
        sift = cv2.SIFT_create()
        
        kp1, des1 = sift.detectAndCompute(cv_img1, None)
        kp2, des2 = sift.detectAndCompute(cv_img2, None)
        
        if des1 is None or des2 is None:
            return img2  # 无法检测特征时返回原图
        
        # 特征匹配
        matcher = cv2.BFMatcher()
        matches = matcher.knnMatch(des1, des2, k=2)
        
        # 筛选好的匹配点
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < 4:
            return img2  # 匹配点不足时返回原图
        
        # 计算单应性矩阵
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        H, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
        
        if H is None:
            return img2
        
        # 应用变换
        aligned_cv = cv2.warpPerspective(cv_img2, H, (cv_img1.shape[1], cv_img1.shape[0]))
        
        # 转换回PIL格式
        aligned_rgb = cv2.cvtColor(aligned_cv, cv2.COLOR_BGR2RGB)
        return Image.fromarray(aligned_rgb)

    def get_fusion_complexity(self, fusion_mode: str) -> str:
        """获取融合操作的复杂度"""
        
        complexity_map = {
            "composition": "medium",
            "blending": "medium",
            "face_swap": "high",
            "clothing_transfer": "high",
            "scene_merge": "medium",
            "object_insertion": "medium",
            "collage": "low",
            "panorama": "high",
            "depth_merge": "high"
        }
        
        return complexity_map.get(fusion_mode, "medium")

    def generate_fusion_cache_key(self, inputs: Dict[str, Any]) -> str:
        """生成融合操作的缓存键"""
        
        key_parts = [
            inputs["fusion_mode"],
            str(inputs["fusion_strength"]),
            inputs["prompt"][:100],
            str(len(inputs["images"])),
            inputs.get("blend_algorithm", ""),
            inputs.get("quality_level", "balanced")
        ]
        
        return self.cache_manager.generate_key("image_fusion", key_parts)

    def format_fusion_output(self, result: Dict[str, Any], estimated_cost: float) -> Tuple:
        """格式化融合输出结果"""
        
        fused_image = result["fused_image"]
        fusion_mask = result.get("fusion_mask")
        description = result["description"]
        metadata = result.get("metadata", {})
        
        # 转换图像格式
        if isinstance(fused_image, Image.Image):
            fused_tensor = self.pil_to_tensor(fused_image)
        else:
            fused_tensor = fused_image
        
        # 转换遮罩格式
        if fusion_mask is not None:
            if isinstance(fusion_mask, Image.Image):
                mask_tensor = self.pil_to_tensor(fusion_mask, mode="L")
            else:
                mask_tensor = fusion_mask
        else:
            # 创建空遮罩
            mask_tensor = torch.zeros((1, fused_tensor.shape[1], fused_tensor.shape[2]))
        
        # 生成处理信息
        processing_info = json.dumps({
            "operation": metadata.get("operation", "unknown"),
            "image_count": metadata.get("image_count", 0),
            "algorithm": metadata.get("algorithm", "default"),
            "quality": metadata.get("quality_level", "balanced"),
            "model": metadata.get("model_used", "gemini-2.0-flash-exp"),
            "timestamp": self.cost_tracker.get_current_timestamp()
        }, ensure_ascii=False, indent=2)
        
        return (
            fused_tensor,
            mask_tensor,
            description,
            estimated_cost,
            processing_info
        )