# ComfyUI-Gemini-Pro-Vision

**基于Google Gemini 2.5 Flash的全功能图像生成和编辑节点套装**

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://python.org)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Compatible-green.svg)](https://github.com/comfyanonymous/ComfyUI)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.0.0-orange.svg)](https://github.com/your-repo/releases)

## 🌟 特色功能

### 🎨 完整的图像AI工作流
- **基础图像生成** - 高质量文本到图像生成
- **智能图像编辑** - 区域编辑、背景替换、物体移除
- **多图像融合** - 图像合成、人脸替换、场景融合
- **风格迁移** - 艺术风格、摄影风格、文化风格转换
- **万物迁移** - 人脸、发型、服装、姿态等特征迁移
- **LLM提示词增强** - 智能提示词优化和扩展
- **图像分析** - 场景理解、物体识别、美学评分
- **批量处理** - 大规模自动化处理

### 💼 商业级特性
- **成本控制** - 实时成本监控和预算管理
- **质量保证** - 自动质量评估和优化
- **智能缓存** - 高效结果缓存和复用
- **错误恢复** - 自动重试和错误处理
- **进度监控** - 实时处理进度和状态追踪

## 📦 快速安装

### 方法一：自动安装脚本（推荐）

**Windows:**
```batch
install.bat
```

**macOS/Linux:**
```bash
chmod +x install.sh
./install.sh
```

**Python脚本:**
```bash
python install.py
```

### 方法二：手动安装

1. **克隆项目**
```bash
git clone https://github.com/your-repo/ComfyUI-Gemini-Pro-Vision.git
cd ComfyUI-Gemini-Pro-Vision
```

2. **安装依赖**
```bash
pip install -r requirements.txt
```

3. **配置API密钥**
```bash
# 创建.env文件
echo "GEMINI_API_KEY=your_api_key_here" > .env
```

4. **复制到ComfyUI**
```bash
# 将项目文件夹复制到ComfyUI的custom_nodes目录
cp -r . /path/to/ComfyUI/custom_nodes/gemini-nano
```

## 🔑 获取API密钥

1. 访问 [Google AI Studio](https://makersuite.google.com/app/apikey)
2. 创建新的API密钥
3. 将密钥添加到`.env`文件中：
```
GEMINI_API_KEY=your_actual_api_key_here
```

## 🎯 快速开始

### 基础图像生成
1. 在ComfyUI中添加 "🎨 Gemini 基础图像生成器" 节点
2. 输入描述性提示词
3. 选择图像尺寸和质量等级
4. 连接输出到保存节点

### 图像编辑
1. 添加 "✏️ Gemini 图像编辑器" 节点
2. 输入原始图像
3. 描述要进行的编辑操作
4. 选择编辑强度和模式

### 风格迁移
1. 添加 "🎭 Gemini 风格迁移" 节点
2. 输入源图像
3. 选择预设风格或上传参考图像
4. 调整迁移强度

## 📋 节点详细说明

### 🎨 Gemini 基础图像生成器
- **功能**: 文本到图像生成
- **支持**: 多种尺寸比例、质量等级、风格预设
- **输出**: 高质量图像、生成信息、成本估算

### ✏️ Gemini 图像编辑器
- **功能**: 智能图像修复、区域编辑、背景替换
- **支持**: 遮罩编辑、精确控制、保持原图特征
- **输出**: 编辑后图像、编辑遮罩、操作描述

### 🔄 Gemini 多图像融合
- **功能**: 多图像合成、图像融合、人脸替换
- **支持**: 最多5张图像同时处理、多种融合算法
- **输出**: 融合图像、融合遮罩、处理报告

### 🎭 Gemini 风格迁移
- **功能**: 艺术风格迁移、摄影风格转换
- **支持**: 50+预设风格、自定义风格、多风格融合
- **输出**: 风格化图像、风格分析、处理信息

### 🔀 Gemini 万物迁移
- **功能**: 人脸、发型、服装、姿态等特征迁移
- **支持**: 15种迁移类型、精确控制、身份保持
- **输出**: 迁移图像、迁移遮罩、分析报告

### 📝 Gemini 提示词增强
- **功能**: LLM提示词优化和扩展
- **支持**: 多语言、多种增强模式、关键词提取
- **输出**: 优化提示词、负面提示词、关键词列表

### 🔍 Gemini 图像分析
- **功能**: 场景理解、物体识别、美学评分
- **支持**: 多种分析类型、详细程度控制
- **输出**: 分析结果、改进建议、质量评分

### ⚡ Gemini 批量处理
- **功能**: 大规模自动化处理
- **支持**: 多种并发模式、进度监控、错误处理
- **输出**: 批量结果、处理报告、成本统计

## ⚙️ 配置选项

### 基本配置 (.env)
```env
# Gemini API配置
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.0-flash-exp
GEMINI_TIMEOUT=60

# 缓存配置
ENABLE_CACHE=true
CACHE_DIR=./cache
CACHE_TTL=3600

# 成本控制
DAILY_BUDGET=50.0
COST_WARNING_THRESHOLD=0.8

# 日志配置
LOG_LEVEL=INFO
LOG_FILE=./logs/gemini_nodes.log
```

### 高级配置 (config.yaml)
详细配置选项请参考 `configs/config.yaml` 文件。

## 💰 成本估算

| 操作类型 | 预估成本 (USD) | 说明 |
|---------|---------------|------|
| 图像生成 | $0.039/张 | 标准质量1024x1024 |
| 图像编辑 | $0.025/张 | 基础编辑操作 |
| 图像分析 | $0.015/张 | 基础分析 |
| 风格迁移 | $0.032/张 | 风格转换 |
| 批量处理 | 按单价计算 | 享受批量优惠 |

*价格仅供参考，实际费用以Google官方为准*

## 🔧 故障排除

### 常见问题

**Q: 安装后节点没有出现在ComfyUI中**
A: 
1. 确认文件已正确复制到 `ComfyUI/custom_nodes/` 目录
2. 重启ComfyUI
3. 检查控制台是否有错误信息

**Q: API调用失败**
A:
1. 检查API密钥是否正确设置
2. 确认网络连接正常
3. 检查API配额是否充足

**Q: 图像生成质量不佳**
A:
1. 尝试使用更详细的提示词
2. 提高质量等级设置
3. 使用提示词增强节点优化输入

**Q: 处理速度慢**
A:
1. 启用缓存功能
2. 降低图像分辨率
3. 使用批量处理提高效率

### 日志检查
查看 `logs/gemini_nodes.log` 文件获取详细的错误信息。

## 📚 更多资源

### 文档
- [完整API文档](docs/api.md)
- [节点使用指南](docs/nodes.md)
- [工作流示例](docs/workflows.md)
- [最佳实践](docs/best-practices.md)

### 社区
- [GitHub Issues](https://github.com/your-repo/issues) - 问题反馈
- [Discussions](https://github.com/your-repo/discussions) - 使用交流
- [Discord社区](https://discord.gg/your-invite) - 实时讨论

### 示例项目
- [肖像画风格转换](examples/portrait-style-transfer.md)
- [产品图片批量处理](examples/product-batch-processing.md)
- [创意图像合成](examples/creative-composition.md)

## 🤝 贡献指南

我们欢迎社区贡献！请查看 [CONTRIBUTING.md](CONTRIBUTING.md) 了解如何参与项目开发。

### 开发环境设置
```bash
# 克隆项目
git clone https://github.com/your-repo/ComfyUI-Gemini-Pro-Vision.git
cd ComfyUI-Gemini-Pro-Vision

# 安装开发依赖
pip install -r requirements-dev.txt

# 运行测试
python -m pytest tests/

# 代码格式化
black . && flake8 .
```

## 📄 许可证

本项目采用 MIT 许可证。详情请查看 [LICENSE](LICENSE) 文件。

## 🙏 致谢

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) - 优秀的图像生成界面
- [Google Gemini](https://ai.google.dev/) - 强大的多模态AI模型
- 所有贡献者和用户的支持

## 📞 支持

如果您遇到问题或需要帮助：

1. 查看 [FAQ文档](docs/faq.md)
2. 搜索 [GitHub Issues](https://github.com/your-repo/issues)
3. 创建新的Issue描述问题
4. 联系开发团队：support@your-domain.com

---

**让AI创作更简单，让创意无限可能！** 🚀