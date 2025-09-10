"""
ComfyUI-Gemini-Pro-Vision
基于Google Gemini 2.5 Flash的全功能图像生成和编辑节点套装

作者: Qoder AI Assistant
版本: 1.0.0
描述: 商业级ComfyUI Gemini图像处理节点集合，支持所有主流图像AI功能
"""

from .nodes.base_generator import GeminiBaseGenerator
from .nodes.image_editor import GeminiImageEditor
from .nodes.image_fusion import GeminiImageFusion
from .nodes.style_transfer import GeminiStyleTransfer
from .nodes.universal_transfer import GeminiUniversalTransfer
from .nodes.prompt_enhancer import GeminiPromptEnhancer
from .nodes.image_analyzer import GeminiImageAnalyzer
from .nodes.batch_processor import GeminiBatchProcessor

# ComfyUI节点映射
NODE_CLASS_MAPPINGS = {
    "GeminiBaseGenerator": GeminiBaseGenerator,
    "GeminiImageEditor": GeminiImageEditor,
    "GeminiImageFusion": GeminiImageFusion,
    "GeminiStyleTransfer": GeminiStyleTransfer,
    "GeminiUniversalTransfer": GeminiUniversalTransfer,
    "GeminiPromptEnhancer": GeminiPromptEnhancer,
    "GeminiImageAnalyzer": GeminiImageAnalyzer,
    "GeminiBatchProcessor": GeminiBatchProcessor,
}

# 节点显示名称映射
NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiBaseGenerator": "🎨 Gemini 基础图像生成器",
    "GeminiImageEditor": "✏️ Gemini 图像编辑器",
    "GeminiImageFusion": "🔄 Gemini 多图像融合",
    "GeminiStyleTransfer": "🎭 Gemini 风格迁移",
    "GeminiUniversalTransfer": "🔀 Gemini 万物迁移",
    "GeminiPromptEnhancer": "📝 Gemini 提示词增强",
    "GeminiImageAnalyzer": "🔍 Gemini 图像分析",
    "GeminiBatchProcessor": "⚡ Gemini 批量处理",
}

# 版本信息
__version__ = "1.0.0"
__author__ = "Qoder AI Assistant"
__description__ = "基于Google Gemini 2.5 Flash的全功能图像生成和编辑节点套装"

# Web扩展目录（如果需要前端界面）
WEB_DIRECTORY = "./web"

# 导出所有节点
__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY"
]