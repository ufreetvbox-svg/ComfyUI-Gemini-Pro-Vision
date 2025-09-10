"""
提示词增强模块 - GeminiPromptEnhancer  
使用LLM智能增强和优化提示词
"""

from typing import Dict, List, Tuple, Optional, Any
import asyncio
import re
from PIL import Image

from ..utils.gemini_client import GeminiBaseNode, GeminiModel


# 增强模式
ENHANCEMENT_MODES = [
    "expand",           # 扩展提示词
    "stylize",         # 风格化描述
    "optimize",        # 优化语义
    "translate",       # 多语言翻译
    "extract_keywords", # 提取关键词
    "generate_negative", # 生成负面提示词
    "improve_clarity",  # 提升清晰度
    "add_details"      # 增加细节
]

# 目标风格
TARGET_STYLES = [
    "none", "photorealistic", "artistic", "cinematic", "portrait",
    "landscape", "abstract", "minimalist", "vintage", "modern",
    "fantasy", "sci_fi", "anime", "cartoon", "oil_painting",
    "watercolor", "digital_art", "concept_art"
]

# 支持语言
SUPPORTED_LANGUAGES = ["en", "zh", "ja", "ko", "es", "fr", "de", "it", "pt", "ru"]

# 目标受众
TARGET_AUDIENCES = ["general", "artistic", "commercial", "technical", "creative"]


class GeminiPromptEnhancer(GeminiBaseNode):
    """Gemini提示词增强器"""
    
    @classmethod  
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_prompt": ("STRING", {
                    "multiline": True,
                    "default": "a beautiful landscape",
                    "placeholder": "请输入要增强的提示词..."
                }),
                "enhancement_mode": (ENHANCEMENT_MODES, {"default": "expand"}),
                "target_style": (TARGET_STYLES, {"default": "none"}),
                "output_language": (SUPPORTED_LANGUAGES, {"default": "zh"}),
                "creativity_level": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.1, 
                    "max": 1.0,
                    "step": 0.1
                }),
                "detail_level": (["basic", "detailed", "comprehensive"], {"default": "detailed"})
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "context_info": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "可选：提供上下文信息..."
                }),
                "target_audience": (TARGET_AUDIENCES, {"default": "general"}),
                "api_key": ("STRING", {"default": ""}),
                "model": (["gemini-2.0-flash-exp", "gemini-pro-vision", "gemini-1.5-pro"], {
                    "default": "gemini-2.0-flash-exp"
                })
            }
        }
    
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("enhanced_prompt", "negative_prompt", "keywords", "analysis_report")
    
    FUNCTION = "enhance_prompt"
    CATEGORY = "🌟 Gemini Nodes"
    
    def enhance_prompt(
        self,
        original_prompt: str,
        enhancement_mode: str = "expand",
        target_style: str = "none", 
        output_language: str = "zh",
        creativity_level: float = 0.7,
        detail_level: str = "detailed",
        reference_image: Optional[Image.Image] = None,
        context_info: str = "",
        target_audience: str = "general",
        api_key: str = "",
        model: str = "gemini-2.0-flash-exp"
    ):
        """
        执行提示词增强
        
        Returns:
            Tuple: (enhanced_prompt, negative_prompt, keywords, analysis_report)
        """
        try:
            # 验证输入
            if not original_prompt.strip():
                raise ValueError("原始提示词不能为空")
            
            # 运行异步增强
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            try:
                result = loop.run_until_complete(
                    self._async_enhance_prompt(
                        original_prompt=original_prompt,
                        enhancement_mode=enhancement_mode,
                        target_style=target_style,
                        output_language=output_language,
                        creativity_level=creativity_level,
                        detail_level=detail_level,
                        reference_image=reference_image,
                        context_info=context_info,
                        target_audience=target_audience,
                        api_key=api_key,
                        model=model
                    )
                )
            finally:
                loop.close()
            
            return result
            
        except Exception as e:
            self.logger.error(f"提示词增强失败: {str(e)}")
            
            return (
                original_prompt,  # 返回原始提示词
                "low quality, blurry, distorted",  # 默认负面提示词
                "",  # 空关键词
                f"增强失败: {str(e)}"  # 错误报告
            )
    
    async def _async_enhance_prompt(
        self,
        original_prompt: str,
        enhancement_mode: str,
        target_style: str,
        output_language: str,
        creativity_level: float,
        detail_level: str,
        reference_image: Optional[Image.Image],
        context_info: str,
        target_audience: str,
        api_key: str,
        model: str
    ):
        """异步提示词增强逻辑"""
        
        # 初始化客户端
        client = self.get_client(api_key if api_key else None)
        
        # 构建增强提示词
        enhancement_prompt = self._build_enhancement_prompt(
            original_prompt=original_prompt,
            enhancement_mode=enhancement_mode,
            target_style=target_style,
            output_language=output_language,
            creativity_level=creativity_level,
            detail_level=detail_level,
            context_info=context_info,
            target_audience=target_audience
        )
        
        # 执行增强
        self.logger.info(f"开始增强提示词，模式: {enhancement_mode}")
        
        # 准备输入内容
        content = [enhancement_prompt]
        if reference_image:
            content.append(reference_image)
        
        # 获取模型实例并生成
        model_instance = client.get_model(model)
        response = await asyncio.get_event_loop().run_in_executor(
            None, model_instance.generate_content, content
        )
        
        # 处理响应
        enhanced_result = self._process_enhancement_response(
            response, enhancement_mode, original_prompt
        )
        
        # 记录成本
        cost = client.cost_tracker.calculate_analysis_cost(
            model=model,
            analysis_type="prompt_enhancement",
            prompt_tokens=len(enhancement_prompt.split()) * 1.3,
            response_tokens=len(enhanced_result["enhanced_prompt"].split()) * 1.3
        )
        
        self.logger.info(f"提示词增强完成，成本: ${cost:.4f}")
        
        return (
            enhanced_result["enhanced_prompt"],
            enhanced_result["negative_prompt"], 
            enhanced_result["keywords"],
            enhanced_result["analysis_report"]
        )
    
    def _build_enhancement_prompt(
        self,
        original_prompt: str,
        enhancement_mode: str,
        target_style: str,
        output_language: str,
        creativity_level: float,
        detail_level: str,
        context_info: str,
        target_audience: str
    ) -> str:
        """构建增强提示词"""
        
        # 基础提示词模板
        base_templates = {
            "expand": self._get_expand_template(),
            "stylize": self._get_stylize_template(),
            "optimize": self._get_optimize_template(),
            "translate": self._get_translate_template(),
            "extract_keywords": self._get_keywords_template(),
            "generate_negative": self._get_negative_template(),
            "improve_clarity": self._get_clarity_template(),
            "add_details": self._get_details_template()
        }
        
        # 选择对应模板
        template = base_templates.get(enhancement_mode, base_templates["expand"])
        
        # 构建完整提示词
        full_prompt = template.format(
            original_prompt=original_prompt,
            target_style=target_style,
            output_language=self._get_language_name(output_language),
            creativity_level=creativity_level,
            detail_level=detail_level,
            context_info=context_info,
            target_audience=target_audience
        )
        
        return full_prompt
    
    def _get_expand_template(self) -> str:
        """获取扩展模板"""
        return """
作为专业的AI图像生成提示词专家，请帮我扩展和丰富以下提示词：

原始提示词: "{original_prompt}"

请按照以下要求进行扩展：
1. 目标风格: {target_style}
2. 输出语言: {output_language}
3. 创意水平: {creativity_level} (0-1，越高越有创意)
4. 详细程度: {detail_level}
5. 目标受众: {target_audience}

上下文信息: {context_info}

请提供：
1. 扩展后的详细提示词
2. 对应的负面提示词
3. 核心关键词列表
4. 增强分析报告

要求：
- 保持原始意图不变
- 添加视觉细节、光照、构图、材质等描述
- 确保提示词逻辑清晰、语言流畅
- 根据目标风格调整描述重点
"""
    
    def _get_stylize_template(self) -> str:
        """获取风格化模板"""
        return """
请将以下提示词转换为特定艺术风格的描述：

原始提示词: "{original_prompt}"
目标风格: {target_style}
输出语言: {output_language}

请提供：
1. 风格化后的提示词（突出{target_style}风格特征）
2. 风格相关的负面提示词
3. 风格关键词
4. 风格转换说明

要求：
- 深入理解{target_style}风格的视觉特征
- 调整用词以匹配该风格的表现方式
- 保持原始主题的核心要素
"""
    
    def _get_optimize_template(self) -> str:
        """获取优化模板"""
        return """
作为提示词优化专家，请优化以下提示词的语义表达：

原始提示词: "{original_prompt}"
输出语言: {output_language}
目标受众: {target_audience}

请提供：
1. 语义优化后的提示词
2. 优化相关的负面提示词  
3. 核心概念关键词
4. 优化说明

优化重点：
- 消除歧义表达
- 增强语义准确性
- 提升生成质量的可预测性
- 确保描述的专业性和准确性
"""
    
    def _get_translate_template(self) -> str:
        """获取翻译模板"""
        return """
请将以下提示词翻译并本地化为{output_language}：

原始提示词: "{original_prompt}"

请提供：
1. 专业翻译后的提示词
2. 本地化的负面提示词
3. 翻译关键词对照
4. 翻译说明

要求：
- 保持原意准确性
- 符合目标语言的表达习惯
- 考虑文化差异进行适当调整
- 确保术语翻译的专业性
"""
    
    def _get_keywords_template(self) -> str:
        """获取关键词提取模板"""
        return """
请从以下提示词中提取和分析关键信息：

原始提示词: "{original_prompt}"
分析语言: {output_language}

请提供：
1. 简化的核心提示词
2. 推荐的负面提示词
3. 详细的关键词列表（按重要性排序）
4. 关键词分析报告

关键词分类：
- 主体关键词
- 风格关键词  
- 技术关键词
- 情感关键词
"""
    
    def _get_negative_template(self) -> str:
        """获取负面提示词模板"""
        return """
基于以下提示词，生成专业的负面提示词：

原始提示词: "{original_prompt}"
目标风格: {target_style}
输出语言: {output_language}

请提供：
1. 保持原提示词不变
2. 详细的负面提示词列表
3. 核心避免关键词
4. 负面提示词说明

负面提示词应包含：
- 质量相关（模糊、低质量、扭曲等）
- 风格相关（避免不符合目标风格的元素）
- 技术相关（避免技术缺陷）
- 内容相关（避免不当内容）
"""
    
    def _get_clarity_template(self) -> str:
        """获取清晰度提升模板"""
        return """
请提升以下提示词的清晰度和精确度：

原始提示词: "{original_prompt}"
输出语言: {output_language}
详细程度: {detail_level}

请提供：
1. 清晰度提升后的提示词
2. 精确度相关的负面提示词
3. 清晰度关键词
4. 提升说明

提升重点：
- 消除模糊表达
- 增加具体细节
- 明确视觉要素
- 提高描述精度
"""
    
    def _get_details_template(self) -> str:
        """获取细节增加模板"""
        return """
请为以下提示词添加丰富的视觉细节：

原始提示词: "{original_prompt}"
目标风格: {target_style}
输出语言: {output_language}
创意水平: {creativity_level}

请提供：
1. 细节丰富的增强提示词
2. 细节相关的负面提示词
3. 细节关键词列表
4. 细节增强说明

细节类型：
- 视觉细节（颜色、光线、纹理）
- 构图细节（角度、景深、布局）
- 氛围细节（情绪、感觉、风格）
- 技术细节（相机设置、后期效果）
"""
    
    def _get_language_name(self, lang_code: str) -> str:
        """获取语言名称"""
        language_names = {
            "en": "English",
            "zh": "中文",  
            "ja": "日本語",
            "ko": "한국어",
            "es": "Español",
            "fr": "Français", 
            "de": "Deutsch",
            "it": "Italiano",
            "pt": "Português",
            "ru": "Русский"
        }
        return language_names.get(lang_code, "English")
    
    def _process_enhancement_response(
        self, 
        response, 
        enhancement_mode: str,
        original_prompt: str
    ) -> Dict[str, str]:
        """处理增强响应"""
        try:
            # 获取响应文本
            response_text = response.text if hasattr(response, 'text') else str(response)
            
            # 解析结构化响应
            parsed_result = self._parse_structured_response(response_text, enhancement_mode)
            
            # 如果解析失败，使用备用方法
            if not parsed_result["enhanced_prompt"]:
                parsed_result = self._fallback_parsing(response_text, original_prompt)
            
            return parsed_result
            
        except Exception as e:
            self.logger.error(f"处理增强响应失败: {str(e)}")
            return self._create_fallback_result(original_prompt)
    
    def _parse_structured_response(self, response_text: str, mode: str) -> Dict[str, str]:
        """解析结构化响应"""
        result = {
            "enhanced_prompt": "",
            "negative_prompt": "",
            "keywords": "", 
            "analysis_report": ""
        }
        
        # 尝试解析不同的结构化格式
        patterns = {
            "enhanced_prompt": [
                r"扩展后的.*?提示词[：:]\s*(.+?)(?=\n.*负面|$)",
                r"增强提示词[：:]\s*(.+?)(?=\n.*负面|$)",
                r"优化后.*?提示词[：:]\s*(.+?)(?=\n.*负面|$)",
                r"1\..*?提示词[：:]?\s*(.+?)(?=\n2\.|$)"
            ],
            "negative_prompt": [
                r"负面提示词[：:]\s*(.+?)(?=\n.*关键词|$)",
                r"负向提示[：:]\s*(.+?)(?=\n.*关键词|$)",
                r"2\..*?负面.*?[：:]?\s*(.+?)(?=\n3\.|$)"
            ],
            "keywords": [
                r"关键词[：:]\s*(.+?)(?=\n.*报告|$)",
                r"核心关键词[：:]\s*(.+?)(?=\n.*报告|$)",
                r"3\..*?关键词[：:]?\s*(.+?)(?=\n4\.|$)"
            ]
        }
        
        for key, pattern_list in patterns.items():
            for pattern in pattern_list:
                match = re.search(pattern, response_text, re.DOTALL | re.IGNORECASE)
                if match:
                    result[key] = match.group(1).strip()
                    break
        
        # 分析报告使用整个响应
        result["analysis_report"] = response_text[:500] + "..." if len(response_text) > 500 else response_text
        
        return result
    
    def _fallback_parsing(self, response_text: str, original_prompt: str) -> Dict[str, str]:
        """备用解析方法"""
        # 简单的文本分割
        lines = response_text.split('\n')
        
        enhanced_prompt = original_prompt
        negative_prompt = "low quality, blurry, distorted"
        keywords = ""
        
        # 寻找可能的增强提示词
        for line in lines:
            line = line.strip()
            if len(line) > len(original_prompt) and any(word in line.lower() for word in ['detailed', 'beautiful', 'stunning', 'masterpiece']):
                enhanced_prompt = line
                break
        
        # 寻找可能的负面提示词
        for line in lines:
            line = line.strip()
            if any(word in line.lower() for word in ['blur', 'low quality', 'bad', 'worst', 'ugly']):
                negative_prompt = line
                break
        
        return {
            "enhanced_prompt": enhanced_prompt,
            "negative_prompt": negative_prompt,
            "keywords": keywords,
            "analysis_report": f"使用备用解析处理响应。原始长度: {len(response_text)}"
        }
    
    def _create_fallback_result(self, original_prompt: str) -> Dict[str, str]:
        """创建备用结果"""
        return {
            "enhanced_prompt": original_prompt,
            "negative_prompt": "low quality, blurry, distorted, ugly, bad anatomy",
            "keywords": "",
            "analysis_report": "处理失败，返回原始提示词"
        }