"""
图像分析模块 - GeminiImageAnalyzer
提供全面的图像分析和理解功能
"""

from typing import Dict, List, Tuple, Optional, Any
import asyncio
import json
from PIL import Image
import numpy as np

from ..utils.gemini_client import GeminiBaseNode, GeminiModel


# 分析类型
ANALYSIS_TYPES = [
    "comprehensive",      # 综合分析
    "scene_description", # 场景描述
    "object_detection",  # 物体识别
    "emotion_analysis",  # 情感分析
    "aesthetic_score",   # 美学评分
    "composition_analysis", # 构图分析
    "color_analysis",    # 色彩分析
    "style_analysis",    # 风格分析
    "technical_analysis", # 技术分析
    "content_safety"     # 内容安全检测
]

# 详细程度
DETAIL_LEVELS = ["basic", "detailed", "expert", "comprehensive"]

# 输出语言
OUTPUT_LANGUAGES = ["zh", "en", "ja", "ko", "es", "fr", "de"]

# 分析模型
ANALYSIS_MODELS = [
    "gemini-pro-vision",
    "gemini-2.0-flash-exp", 
    "gemini-1.5-pro"
]


class GeminiImageAnalyzer(GeminiBaseNode):
    """Gemini图像分析器"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_image": ("IMAGE",),
                "analysis_type": (ANALYSIS_TYPES, {"default": "comprehensive"}),
                "detail_level": (DETAIL_LEVELS, {"default": "detailed"}),
                "output_language": (OUTPUT_LANGUAGES, {"default": "zh"}),
                "include_suggestions": ("BOOLEAN", {"default": True}),
                "include_metadata": ("BOOLEAN", {"default": True})
            },
            "optional": {
                "custom_prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "可选：自定义分析提示词..."
                }),
                "focus_areas": ("STRING", {
                    "default": "",
                    "placeholder": "可选：指定关注的分析重点..."
                }),
                "comparison_image": ("IMAGE",),
                "api_key": ("STRING", {"default": ""}),
                "model": (ANALYSIS_MODELS, {"default": "gemini-pro-vision"})
            }
        }
    
    RETURN_TYPES = ("STRING", "STRING", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("analysis_result", "suggestions", "quality_score", "metadata", "detailed_report")
    
    FUNCTION = "analyze_image"
    CATEGORY = "🌟 Gemini Nodes"
    
    def analyze_image(
        self,
        input_image,
        analysis_type: str = "comprehensive",
        detail_level: str = "detailed",
        output_language: str = "zh",
        include_suggestions: bool = True,
        include_metadata: bool = True,
        custom_prompt: str = "",
        focus_areas: str = "",
        comparison_image = None,
        api_key: str = "",
        model: str = "gemini-pro-vision"
    ):
        """
        执行图像分析
        
        Returns:
            Tuple: (analysis_result, suggestions, quality_score, metadata, detailed_report)
        """
        try:
            # 转换输入图像
            if isinstance(input_image, torch.Tensor):
                pil_image = self.tensor_to_image(input_image)
            else:
                pil_image = input_image
            
            comparison_pil = None
            if comparison_image is not None:
                if isinstance(comparison_image, torch.Tensor):
                    comparison_pil = self.tensor_to_image(comparison_image)
                else:
                    comparison_pil = comparison_image
            
            # 运行异步分析
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            try:
                result = loop.run_until_complete(
                    self._async_analyze_image(
                        image=pil_image,
                        analysis_type=analysis_type,
                        detail_level=detail_level,
                        output_language=output_language,
                        include_suggestions=include_suggestions,
                        include_metadata=include_metadata,
                        custom_prompt=custom_prompt,
                        focus_areas=focus_areas,
                        comparison_image=comparison_pil,
                        api_key=api_key,
                        model=model
                    )
                )
            finally:
                loop.close()
            
            return result
            
        except Exception as e:
            self.logger.error(f"图像分析失败: {str(e)}")
            
            return (
                f"分析失败: {str(e)}",
                "无建议",
                0.0,
                "{}",
                f"错误报告: {str(e)}"
            )
    
    async def _async_analyze_image(
        self,
        image: Image.Image,
        analysis_type: str,
        detail_level: str,
        output_language: str,
        include_suggestions: bool,
        include_metadata: bool,
        custom_prompt: str,
        focus_areas: str,
        comparison_image: Optional[Image.Image],
        api_key: str,
        model: str
    ):
        """异步图像分析逻辑"""
        
        # 初始化客户端
        client = self.get_client(api_key if api_key else None)
        
        # 构建分析提示词
        analysis_prompt = self._build_analysis_prompt(
            analysis_type=analysis_type,
            detail_level=detail_level,
            output_language=output_language,
            include_suggestions=include_suggestions,
            custom_prompt=custom_prompt,
            focus_areas=focus_areas,
            has_comparison=comparison_image is not None
        )
        
        # 准备输入内容
        content = [analysis_prompt, image]
        if comparison_image:
            content.append(comparison_image)
        
        # 执行分析
        self.logger.info(f"开始分析图像，类型: {analysis_type}")
        
        # 获取模型实例并生成分析
        model_instance = client.get_model(model)
        response = await asyncio.get_event_loop().run_in_executor(
            None, model_instance.generate_content, content
        )
        
        # 处理分析响应
        analysis_result = await client.analyze_image(
            image, analysis_type, detail_level, output_language, model
        )
        
        # 使用质量控制器进行技术分析
        quality_metrics = None
        if analysis_type in ["comprehensive", "technical_analysis", "aesthetic_score"]:
            quality_metrics = self.quality_controller.evaluate_image(image)
        
        # 整合结果
        integrated_result = self._integrate_analysis_results(
            gemini_result=analysis_result,
            quality_metrics=quality_metrics,
            analysis_type=analysis_type,
            include_suggestions=include_suggestions,
            include_metadata=include_metadata
        )
        
        # 记录成本
        cost = client.cost_tracker.calculate_analysis_cost(
            model=model,
            analysis_type=analysis_type,
            prompt_tokens=len(analysis_prompt.split()) * 1.3,
            response_tokens=len(str(integrated_result["analysis_result"]).split()) * 1.3
        )
        
        self.logger.info(f"图像分析完成，成本: ${cost:.4f}")
        
        return (
            integrated_result["analysis_result"],
            integrated_result["suggestions"],
            integrated_result["quality_score"],
            integrated_result["metadata"],
            integrated_result["detailed_report"]
        )
    
    def _build_analysis_prompt(
        self,
        analysis_type: str,
        detail_level: str,
        output_language: str,
        include_suggestions: bool,
        custom_prompt: str,
        focus_areas: str,
        has_comparison: bool
    ) -> str:
        """构建分析提示词"""
        
        # 基础分析模板
        base_templates = {
            "comprehensive": self._get_comprehensive_template(),
            "scene_description": self._get_scene_template(),
            "object_detection": self._get_object_template(),
            "emotion_analysis": self._get_emotion_template(),
            "aesthetic_score": self._get_aesthetic_template(),
            "composition_analysis": self._get_composition_template(),
            "color_analysis": self._get_color_template(),
            "style_analysis": self._get_style_template(),
            "technical_analysis": self._get_technical_template(),
            "content_safety": self._get_safety_template()
        }
        
        # 选择对应模板
        template = base_templates.get(analysis_type, base_templates["comprehensive"])
        
        # 自定义提示词处理
        if custom_prompt.strip():
            template = custom_prompt
        
        # 构建完整提示词
        full_prompt = template.format(
            detail_level=detail_level,
            output_language=self._get_language_name(output_language),
            focus_areas=focus_areas,
            suggestions_note="请提供改进建议。" if include_suggestions else "",
            comparison_note="请比较两张图像的差异。" if has_comparison else ""
        )
        
        return full_prompt
    
    def _get_comprehensive_template(self) -> str:
        """获取综合分析模板"""
        return """
请对这张图像进行全面详细的分析，包括以下方面：

1. 场景描述：详细描述图像中的场景、主要对象和背景
2. 构图分析：分析构图方式、视觉平衡、焦点等
3. 色彩分析：分析色彩搭配、色调、饱和度等
4. 光影效果：分析光线来源、阴影、明暗对比
5. 风格特征：识别艺术风格、摄影风格或绘画技法
6. 情感氛围：分析图像传达的情感和氛围
7. 技术质量：评估清晰度、曝光、色彩平衡等技术指标
8. 美学价值：从美学角度评估图像的艺术价值

分析详细程度：{detail_level}
输出语言：{output_language}
{focus_areas}
{suggestions_note}
{comparison_note}

请提供结构化的分析结果。
"""
    
    def _get_scene_template(self) -> str:
        """获取场景描述模板"""
        return """
请详细描述这张图像中的场景内容：

1. 主要对象：识别并描述图像中的主要物体或人物
2. 背景环境：描述背景设置和环境特征
3. 空间关系：分析对象之间的位置关系和空间布局
4. 活动动作：如果有人物或动物，描述其动作或状态
5. 环境氛围：描述整体环境的特点和氛围

分析详细程度：{detail_level}
输出语言：{output_language}
{focus_areas}
{suggestions_note}

请用清晰准确的语言进行描述。
"""
    
    def _get_object_template(self) -> str:
        """获取物体识别模板"""
        return """
请识别并列出这张图像中的所有可见物体：

1. 主要对象：列出最显眼和重要的物体
2. 次要对象：识别背景中的其他物体
3. 对象属性：描述每个对象的颜色、大小、材质、状态等
4. 对象位置：描述对象在图像中的大致位置
5. 对象关系：分析对象之间的关联和交互

分析详细程度：{detail_level}
输出语言：{output_language}
{focus_areas}

请按重要性排序列出识别结果。
"""
    
    def _get_emotion_template(self) -> str:
        """获取情感分析模板"""
        return """
请分析这张图像传达的情感和心理感受：

1. 主要情感：识别图像传达的主要情感倾向
2. 情感强度：评估情感表达的强烈程度
3. 情感来源：分析产生这些情感的视觉元素
4. 心理感受：描述观看者可能产生的心理反应
5. 情感符号：识别具有情感象征意义的元素

分析详细程度：{detail_level}
输出语言：{output_language}
{focus_areas}
{suggestions_note}

请提供细致的情感分析。
"""
    
    def _get_aesthetic_template(self) -> str:
        """获取美学评分模板"""
        return """
请从美学角度评估这张图像：

1. 整体美感：对图像的整体美学价值打分（1-10分）
2. 构图美学：分析构图的美学优劣
3. 色彩美学：评估色彩搭配的美学效果
4. 光影美学：分析光影运用的美学价值
5. 创意独特性：评估创意和独特性
6. 技术完成度：评估技术执行的完美程度
7. 情感共鸣：评估情感表达的美学力量

分析详细程度：{detail_level}
输出语言：{output_language}
{suggestions_note}

请提供具体的评分和详细的美学分析。
"""
    
    def _get_composition_template(self) -> str:
        """获取构图分析模板"""
        return """
请详细分析这张图像的构图：

1. 构图法则：识别使用的构图法则（三分法、黄金比例等）
2. 视觉重心：分析视觉焦点和重心分布
3. 线条运用：分析导向线、轮廓线的运用
4. 空间布局：分析前景、中景、背景的空间关系
5. 平衡感：评估视觉平衡和稳定感
6. 节奏韵律：分析重复元素创造的视觉节奏

分析详细程度：{detail_level}
输出语言：{output_language}
{suggestions_note}

请提供专业的构图分析。
"""
    
    def _get_color_template(self) -> str:
        """获取色彩分析模板"""
        return """
请详细分析这张图像的色彩：

1. 主要色调：识别图像的主要颜色和色调
2. 色彩搭配：分析色彩之间的搭配关系
3. 冷暖色调：分析冷暖色调的使用和平衡
4. 饱和度：评估色彩的饱和度和纯度
5. 色彩层次：分析色彩的明度层次和对比
6. 色彩情感：分析色彩传达的情感信息
7. 色彩技法：识别特殊的色彩处理技法

分析详细程度：{detail_level}
输出语言：{output_language}
{suggestions_note}

请提供专业的色彩分析。
"""
    
    def _get_style_template(self) -> str:
        """获取风格分析模板"""
        return """
请分析这张图像的艺术风格和表现技法：

1. 艺术风格：识别具体的艺术风格或流派
2. 技法特征：分析使用的绘画或摄影技法
3. 历史背景：如果可识别，分析风格的历史背景
4. 风格元素：识别典型的风格化元素
5. 影响因素：分析可能的艺术影响和参考
6. 现代性：评估风格的时代特征

分析详细程度：{detail_level}
输出语言：{output_language}

请提供专业的风格分析。
"""
    
    def _get_technical_template(self) -> str:
        """获取技术分析模板"""
        return """
请从技术角度分析这张图像：

1. 图像质量：评估整体图像质量
2. 清晰度：分析图像的锐度和清晰程度
3. 曝光水平：评估曝光是否准确
4. 色彩准确性：分析色彩还原的准确性
5. 噪点控制：评估噪点水平
6. 动态范围：分析明暗层次的丰富程度
7. 技术缺陷：识别可能的技术问题

分析详细程度：{detail_level}
输出语言：{output_language}
{suggestions_note}

请提供客观的技术评估。
"""
    
    def _get_safety_template(self) -> str:
        """获取内容安全模板"""
        return """
请检查这张图像的内容安全性：

1. 内容适宜性：评估内容是否适合公开展示
2. 敏感内容：识别可能的敏感或不当内容
3. 年龄适宜性：评估适合的观看年龄群体
4. 文化敏感性：分析是否存在文化敏感问题
5. 安全等级：给出内容安全等级评估

输出语言：{output_language}

请提供客观的安全性评估。
"""
    
    def _get_language_name(self, lang_code: str) -> str:
        """获取语言名称"""
        language_names = {
            "zh": "中文",
            "en": "English", 
            "ja": "日本語",
            "ko": "한국어",
            "es": "Español",
            "fr": "Français",
            "de": "Deutsch"
        }
        return language_names.get(lang_code, "中文")
    
    def _integrate_analysis_results(
        self,
        gemini_result: Dict[str, Any],
        quality_metrics: Optional[Any],
        analysis_type: str,
        include_suggestions: bool,
        include_metadata: bool
    ) -> Dict[str, str]:
        """整合分析结果"""
        
        # 基础结果
        analysis_result = gemini_result.get("description", "分析完成")
        suggestions = ""
        quality_score = 0.8
        metadata = "{}"
        detailed_report = analysis_result
        
        # 整合质量控制结果
        if quality_metrics:
            quality_score = quality_metrics.overall_score
            
            if include_suggestions:
                suggestions = "; ".join(quality_metrics.recommendations)
            
            if include_metadata:
                metadata_dict = {
                    "overall_score": quality_metrics.overall_score,
                    "technical_score": quality_metrics.technical_score,
                    "aesthetic_score": quality_metrics.aesthetic_score,
                    "quality_level": quality_metrics.quality_level.value,
                    "sharpness": quality_metrics.sharpness,
                    "contrast": quality_metrics.contrast,
                    "brightness": quality_metrics.brightness
                }
                metadata = json.dumps(metadata_dict, ensure_ascii=False, indent=2)
        
        # 生成详细报告
        if quality_metrics:
            detailed_report = f"""
=== 图像分析报告 ===

== AI分析结果 ==
{analysis_result}

== 技术质量评估 ==
综合评分: {quality_metrics.overall_score:.3f}
技术评分: {quality_metrics.technical_score:.3f}
美学评分: {quality_metrics.aesthetic_score:.3f}
质量等级: {quality_metrics.quality_level.value}

清晰度: {quality_metrics.sharpness:.3f}
对比度: {quality_metrics.contrast:.3f}
亮度: {quality_metrics.brightness:.3f}
色彩平衡: {quality_metrics.color_balance:.3f}

== 改进建议 ==
{chr(10).join(f"• {rec}" for rec in quality_metrics.recommendations)}

== 分析完成 ==
分析类型: {analysis_type}
分析时间: {gemini_result.get('timestamp', 'Unknown')}
"""
        
        return {
            "analysis_result": analysis_result,
            "suggestions": suggestions,
            "quality_score": quality_score,
            "metadata": metadata,
            "detailed_report": detailed_report
        }