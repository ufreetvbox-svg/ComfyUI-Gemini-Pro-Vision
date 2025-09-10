# GitHub上传指南

## 🚀 快速上传方式

### 方法一：使用自动化脚本（推荐）

1. **双击运行** `upload-to-github.bat` 脚本
2. **按照提示操作** 完成自动上传

### 方法二：手动上传

#### 第一步：在GitHub创建新仓库

1. 访问 [GitHub新建仓库页面](https://github.com/new)
2. 填写仓库信息：
   - **仓库名称**: `ComfyUI-Gemini-Pro-Vision`
   - **描述**: `基于Google Gemini 2.5 Flash的全功能图像生成和编辑节点套装`
   - **可见性**: Public（公开）
   - **不要勾选** "Add a README file"（我们已经有了）
3. 点击 **"Create repository"**

#### 第二步：本地Git操作

在项目根目录（gemini-nano文件夹）中执行以下命令：

```bash
# 初始化Git仓库
git init

# 配置用户信息（如果没有配置过）
git config --global user.name "您的用户名"
git config --global user.email "您的邮箱@example.com"

# 添加所有文件
git add .

# 提交更改
git commit -m "🎉 Initial commit: ComfyUI-Gemini-Pro-Vision"

# 添加远程仓库（替换为您的实际URL）
git remote add origin https://github.com/您的用户名/ComfyUI-Gemini-Pro-Vision.git

# 设置主分支
git branch -M main

# 推送到GitHub
git push -u origin main
```

## 📋 推荐的仓库设置

### 1. 添加主题标签

在GitHub仓库页面右上角的设置齿轮中添加以下标签：

```
comfyui, ai, image-generation, gemini, google-ai, machine-learning, 
computer-vision, image-processing, python, custom-nodes
```

### 2. 创建Release版本

1. 在GitHub仓库页面点击 **"Releases"**
2. 点击 **"Create a new release"**
3. 标签版本: `v1.0.0`
4. 发布标题: `ComfyUI-Gemini-Pro-Vision v1.0.0 - 首个稳定版本`
5. 发布描述：

```markdown
## 🎉 ComfyUI-Gemini-Pro-Vision v1.0.0

### ✨ 主要特性
- 🎨 8个专业AI图像处理节点
- 💼 商业级成本控制和质量保证  
- ⚡ 智能缓存和批量处理
- 📚 完整的中文文档
- 🛠️ 多平台自动安装脚本

### 🔧 安装方式
```bash
# Windows
install.bat

# macOS/Linux  
chmod +x install.sh && ./install.sh

# Python脚本
python install.py
```

### 📦 包含节点
- 🎨 Gemini 基础图像生成器
- ✏️ Gemini 图像编辑器
- 🔄 Gemini 多图像融合
- 🎭 Gemini 风格迁移
- 🔀 Gemini 万物迁移
- 📝 Gemini 提示词增强
- 🔍 Gemini 图像分析
- ⚡ Gemini 批量处理

### 💡 系统要求
- Python 3.8+
- ComfyUI (最新版本)
- 有效的Gemini API密钥

### 🆕 新功能
- 完整的8个节点实现
- 智能API密钥管理
- 商业级成本控制
- 多语言用户界面
- 自动质量评估

### 🐛 修复
- 首个稳定版本，无已知问题

---
更多详细信息请查看 [完整文档](docs/使用说明.md)
```

### 3. 设置仓库描述

在仓库主页面，点击右上角的设置齿轮，添加：

**描述**: `🎨 基于Google Gemini 2.5 Flash的全功能ComfyUI图像生成和编辑节点套装 | 支持8种AI图像处理功能，商业级质量控制，完整中文文档`

**网站**: `https://your-username.github.io/ComfyUI-Gemini-Pro-Vision`（如果有）

### 4. 创建Issues模板

在仓库设置中创建Issue模板：

#### Bug报告模板
```markdown
---
name: Bug报告
about: 报告一个问题帮助我们改进
title: '[BUG] '
labels: bug
assignees: ''
---

## 🐛 问题描述
简明扼要地描述这个bug。

## 🔄 重现步骤
重现此行为的步骤：
1. 打开节点 '...'
2. 设置参数 '....'
3. 执行工作流
4. 看到错误

## 💻 环境信息
- 操作系统: [如 Windows 11]
- Python版本: [如 3.9]
- ComfyUI版本: [如 最新版]
- 项目版本: [如 v1.0.0]

## 📸 截图
如果适用，添加截图来帮助解释您的问题。

## 📄 日志
```
粘贴相关的错误日志
```

## 🎯 期望行为
简明扼要地描述您期望发生的情况。
```

#### 功能请求模板
```markdown
---
name: 功能请求
about: 为这个项目建议一个想法
title: '[FEATURE] '
labels: enhancement
assignees: ''
---

## 🚀 功能描述
简明扼要地描述您希望添加的功能。

## 💡 动机
为什么需要这个功能？它解决了什么问题？

## 📋 详细描述
详细描述这个功能应该如何工作。

## 🎨 替代方案
描述您考虑过的任何替代解决方案或功能。

## 📎 附加信息
在此处添加有关功能请求的任何其他上下文或截图。
```

## 🔧 后续维护

### 更新代码
```bash
# 拉取最新更改
git pull origin main

# 添加新更改
git add .
git commit -m "描述您的更改"

# 推送更改
git push origin main
```

### 创建分支
```bash
# 创建新功能分支
git checkout -b feature/new-feature

# 开发完成后合并
git checkout main
git merge feature/new-feature
```

## 📚 相关资源

- [Git基础教程](https://git-scm.com/book/zh/v2)
- [GitHub帮助文档](https://docs.github.com/cn)
- [Markdown语法指南](https://guides.github.com/features/mastering-markdown/)
- [开源项目最佳实践](https://opensource.guide/zh-hans/)

## 🆘 常见问题

**Q: 推送时出现权限错误？**
A: 检查您的GitHub用户名和密码，或设置SSH密钥。

**Q: 文件太大无法上传？**
A: 使用Git LFS处理大文件，或检查.gitignore排除不必要的文件。

**Q: 如何撤销最后一次提交？**
A: `git reset --soft HEAD~1` 撤销提交但保留更改。

---

**祝您的项目在GitHub上获得成功！** 🎉