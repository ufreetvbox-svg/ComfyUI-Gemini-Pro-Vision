@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion

:: ComfyUI-Gemini-Pro-Vision Windows 自动安装脚本

echo 🌟 ComfyUI-Gemini-Pro-Vision 自动安装程序
echo ==================================================

:: 颜色定义 (Windows 10/11)
set "GREEN=[32m"
set "RED=[31m"
set "YELLOW=[33m"
set "BLUE=[34m"
set "NC=[0m"

:: 检查Python安装
:check_python
echo %BLUE%检查Python环境...%NC%

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo %RED%错误: 未找到Python安装%NC%
    echo 请先安装Python 3.8或更高版本
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

:: 获取Python版本
for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo %GREEN%Python版本: %PYTHON_VERSION%%NC%

:: 检查Python版本是否满足要求
python -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>&1
if %errorlevel% neq 0 (
    echo %RED%错误: Python版本过低%NC%
    echo 需要Python 3.8或更高版本，当前版本: %PYTHON_VERSION%
    pause
    exit /b 1
)

echo %GREEN%Python版本检查通过%NC%

:: 检查pip
:check_pip
echo %BLUE%检查pip...%NC%

pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo %RED%错误: 未找到pip%NC%
    echo 请确保pip已正确安装
    pause
    exit /b 1
)

echo %GREEN%pip检查通过%NC%

:: 检查ComfyUI安装
:check_comfyui
echo %BLUE%检查ComfyUI安装...%NC%

set "COMFYUI_FOUND=0"
set "COMFYUI_PATHS=ComfyUI ..\ComfyUI ..\..\ComfyUI %USERPROFILE%\ComfyUI"

for %%p in (%COMFYUI_PATHS%) do (
    if exist "%%p\main.py" (
        echo %GREEN%找到ComfyUI: %%p%NC%
        set "COMFYUI_FOUND=1"
        goto :comfyui_found
    )
)

:comfyui_found
if !COMFYUI_FOUND! equ 0 (
    echo %YELLOW%警告: 未找到ComfyUI安装%NC%
    echo 请确保ComfyUI已正确安装
    echo 下载地址: https://github.com/comfyanonymous/ComfyUI
    echo.
    set /p "continue=是否继续安装？(y/N): "
    if /i not "!continue!"=="y" (
        exit /b 1
    )
)

:: 创建目录结构
:create_directories
echo %BLUE%创建目录结构...%NC%

set "DIRECTORIES=data cache logs temp output results"

for %%d in (%DIRECTORIES%) do (
    if not exist "%%d" (
        mkdir "%%d" 2>nul
        echo   创建目录: %%d
    )
)

echo %GREEN%目录结构创建完成%NC%

:: 安装Python依赖
:install_dependencies
echo %BLUE%安装Python依赖包...%NC%

echo   正在安装核心依赖...
pip install -r requirements.txt

if %errorlevel% neq 0 (
    echo %RED%依赖包安装失败%NC%
    echo 请检查网络连接和requirements.txt文件
    pause
    exit /b 1
)

echo %GREEN%依赖包安装成功%NC%

:: 配置环境变量
:setup_environment
echo %BLUE%配置环境变量...%NC%

:: 创建 .env 文件
if not exist ".env" (
    echo # ComfyUI-Gemini-Pro-Vision 环境变量配置 > .env
    echo # 请填写您的Gemini API密钥 >> .env
    echo GEMINI_API_KEY=your_api_key_here >> .env
    echo   创建了 .env 文件
)

:: 复制配置文件
if not exist "config.yaml" (
    if exist "configs\config.yaml" (
        copy "configs\config.yaml" "config.yaml" >nul
        echo   复制了配置文件
    )
)

echo %GREEN%环境配置完成%NC%

:: 运行测试
:run_tests
echo %BLUE%运行安装测试...%NC%

python -c "
import sys
import importlib.util

def test_import(module_name):
    try:
        spec = importlib.util.find_spec(module_name)
        if spec is not None:
            print(f'✓ {module_name} 导入成功')
            return True
        else:
            print(f'✗ {module_name} 导入失败')
            return False
    except Exception as e:
        print(f'✗ {module_name} 导入出错: {e}')
        return False

modules = [
    'torch',
    'PIL',
    'numpy', 
    'cv2',
    'google.generativeai',
    'aiohttp',
    'requests'
]

success_count = sum(test_import(module) for module in modules)
print(f'\\n测试结果: {success_count}/{len(modules)} 个模块导入成功')

if success_count == len(modules):
    print('🎉 所有依赖包测试通过！')
    sys.exit(0)
else:
    print('⚠️ 部分依赖包测试失败，但可能不影响基本功能')
    sys.exit(1)
"

set "TEST_RESULT=%errorlevel%"

:: 显示安装后说明
:show_post_install_info
echo.
echo 🎉 ComfyUI-Gemini-Pro-Vision 安装完成！
echo ==================================================
echo.
echo %GREEN%下一步操作:%NC%
echo 1. 编辑 .env 文件，填写您的Gemini API密钥:
echo    GEMINI_API_KEY=your_actual_api_key
echo.
echo 2. 可选：修改 config.yaml 配置文件以适应您的需求
echo.
echo 3. 重启ComfyUI以加载新的节点
echo.
echo %GREEN%节点说明:%NC%
echo • 🎨 Gemini 基础图像生成器 - 文本生成图像
echo • ✏️ Gemini 图像编辑器 - 智能图像编辑
echo • 🔄 Gemini 多图像融合 - 图像合成融合
echo • 🎭 Gemini 风格迁移 - 艺术风格转换
echo • 🔀 Gemini 万物迁移 - 特征迁移转换
echo • 📝 Gemini 提示词增强 - LLM提示词优化
echo • 🔍 Gemini 图像分析 - 全面图像分析
echo • ⚡ Gemini 批量处理 - 大规模批量操作
echo.
echo %GREEN%文档和支持:%NC%
echo • 查看 README.md 获取详细使用说明
echo • 查看 docs\ 目录获取完整文档
echo • 遇到问题请查看 logs\ 目录中的日志文件
echo.
echo %BLUE%获取Gemini API密钥:%NC%
echo 访问: https://makersuite.google.com/app/apikey
echo.

if !TEST_RESULT! neq 0 (
    echo %YELLOW%注意: 测试发现一些问题，请检查上述信息%NC%
    echo.
)

echo 安装完成！按任意键退出...
pause >nul
exit /b 0