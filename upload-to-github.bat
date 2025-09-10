@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion

echo 🚀 ComfyUI-Gemini-Pro-Vision GitHub上传工具
echo ================================================

:: 设置颜色
set "GREEN=[32m"
set "BLUE=[34m"
set "YELLOW=[33m"
set "RED=[31m"
set "NC=[0m"

echo %BLUE%正在准备上传到GitHub...%NC%

:: 检查是否在正确的目录
if not exist "requirements.txt" (
    echo %RED%错误: 请在gemini-nano项目根目录下运行此脚本%NC%
    pause
    exit /b 1
)

:: 检查Git是否安装
git --version >nul 2>&1
if %errorlevel% neq 0 (
    echo %RED%错误: 未找到Git安装%NC%
    echo 请先安装Git: https://git-scm.com/download/win
    pause
    exit /b 1
)

echo %GREEN%Git检查通过%NC%

:: 初始化Git仓库（如果需要）
if not exist ".git" (
    echo %BLUE%初始化Git仓库...%NC%
    git init
)

:: 检查Git用户配置
for /f "tokens=*" %%i in ('git config --global user.name 2^>nul') do set "git_name=%%i"
for /f "tokens=*" %%i in ('git config --global user.email 2^>nul') do set "git_email=%%i"

if "%git_name%"=="" (
    echo %YELLOW%请设置Git用户名:%NC%
    set /p "username=输入您的GitHub用户名: "
    git config --global user.name "!username!"
)

if "%git_email%"=="" (
    echo %YELLOW%请设置Git邮箱:%NC%
    set /p "email=输入您的GitHub邮箱: "
    git config --global user.email "!email!"
)

:: 添加所有文件
echo %BLUE%添加项目文件...%NC%
git add .

:: 检查是否有文件要提交
git diff --cached --quiet
if %errorlevel% equ 0 (
    echo %YELLOW%没有新的更改需要提交%NC%
) else (
    echo %BLUE%提交更改...%NC%
    git commit -m "🎉 Initial commit: ComfyUI-Gemini-Pro-Vision - Complete AI image processing node suite"
)

:: 显示GitHub创建说明
echo.
echo %GREEN%📋 下一步 - 在GitHub上创建仓库:%NC%
echo.
echo 1. 访问 https://github.com/new
echo 2. 仓库名称输入: ComfyUI-Gemini-Pro-Vision
echo 3. 描述输入: "基于Google Gemini 2.5 Flash的全功能图像生成和编辑节点套装"
echo 4. 选择 Public（公开）
echo 5. 不要勾选 "Add a README file"（我们已经有了）
echo 6. 点击 "Create repository"
echo.

:: 等待用户确认
set /p "repo_url=请输入创建好的GitHub仓库URL (如: https://github.com/username/ComfyUI-Gemini-Pro-Vision.git): "

if "%repo_url%"=="" (
    echo %RED%错误: 请提供仓库URL%NC%
    pause
    exit /b 1
)

:: 添加远程仓库
echo %BLUE%添加远程仓库...%NC%
git remote add origin "%repo_url%"

:: 创建并切换到main分支
echo %BLUE%设置主分支...%NC%
git branch -M main

:: 推送到GitHub
echo %BLUE%推送到GitHub...%NC%
git push -u origin main

if %errorlevel% equ 0 (
    echo.
    echo %GREEN%🎉 成功上传到GitHub！%NC%
    echo.
    echo %GREEN%项目链接: %repo_url:~0,-4%%NC%
    echo.
    echo %GREEN%✨ 项目特色:%NC%
    echo • 🎨 8个专业AI图像处理节点
    echo • 💼 商业级成本控制和质量保证
    echo • ⚡ 智能缓存和批量处理
    echo • 📚 完整的中文文档
    echo • 🛠️ 多平台自动安装脚本
    echo.
    echo %BLUE%推荐后续操作:%NC%
    echo 1. 在GitHub上添加项目描述和标签
    echo 2. 创建Release版本
    echo 3. 添加Issues模板
    echo 4. 设置GitHub Pages（如果需要）
    echo.
) else (
    echo %RED%❌ 推送失败%NC%
    echo 请检查：
    echo 1. 网络连接是否正常
    echo 2. GitHub仓库URL是否正确
    echo 3. 是否有推送权限
    echo.
    echo %YELLOW%手动推送命令:%NC%
    echo git remote add origin %repo_url%
    echo git branch -M main
    echo git push -u origin main
)

echo.
pause