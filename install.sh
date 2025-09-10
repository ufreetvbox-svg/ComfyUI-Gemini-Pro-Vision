#!/bin/bash

# ComfyUI-Gemini-Pro-Vision 自动安装脚本
# 支持 Windows (Git Bash), macOS, Linux

echo "🌟 ComfyUI-Gemini-Pro-Vision 自动安装程序"
echo "=================================================="

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 检测操作系统
detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        OS="linux"
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        OS="macos"
    elif [[ "$OSTYPE" == "cygwin" ]] || [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "win32" ]]; then
        OS="windows"
    else
        OS="unknown"
    fi
    echo -e "${BLUE}检测到操作系统: $OS${NC}"
}

# 检查Python版本
check_python() {
    echo -e "${BLUE}检查Python环境...${NC}"
    
    if command -v python3 &> /dev/null; then
        PYTHON_CMD="python3"
    elif command -v python &> /dev/null; then
        PYTHON_CMD="python"
    else
        echo -e "${RED}错误: 未找到Python安装${NC}"
        echo "请先安装Python 3.8或更高版本"
        exit 1
    fi
    
    # 检查Python版本
    PYTHON_VERSION=$($PYTHON_CMD -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    REQUIRED_VERSION="3.8"
    
    if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" = "$REQUIRED_VERSION" ]; then
        echo -e "${GREEN}Python版本检查通过: $PYTHON_VERSION${NC}"
    else
        echo -e "${RED}错误: Python版本过低 ($PYTHON_VERSION)${NC}"
        echo "需要Python 3.8或更高版本"
        exit 1
    fi
}

# 检查pip
check_pip() {
    echo -e "${BLUE}检查pip...${NC}"
    
    if command -v pip3 &> /dev/null; then
        PIP_CMD="pip3"
    elif command -v pip &> /dev/null; then
        PIP_CMD="pip"
    else
        echo -e "${RED}错误: 未找到pip${NC}"
        echo "请先安装pip"
        exit 1
    fi
    
    echo -e "${GREEN}pip检查通过${NC}"
}

# 检查ComfyUI安装
check_comfyui() {
    echo -e "${BLUE}检查ComfyUI安装...${NC}"
    
    # 检查常见的ComfyUI安装路径
    COMFYUI_PATHS=(
        "./ComfyUI"
        "../ComfyUI"
        "../../ComfyUI"
        "$HOME/ComfyUI"
        "/opt/ComfyUI"
    )
    
    COMFYUI_PATH=""
    for path in "${COMFYUI_PATHS[@]}"; do
        if [ -d "$path" ] && [ -f "$path/main.py" ]; then
            COMFYUI_PATH="$path"
            break
        fi
    done
    
    if [ -z "$COMFYUI_PATH" ]; then
        echo -e "${YELLOW}警告: 未找到ComfyUI安装${NC}"
        echo "请确保ComfyUI已正确安装"
        echo "您可以从这里下载: https://github.com/comfyanonymous/ComfyUI"
        
        read -p "是否继续安装？(y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    else
        echo -e "${GREEN}ComfyUI路径: $COMFYUI_PATH${NC}"
    fi
}

# 创建目录结构
create_directories() {
    echo -e "${BLUE}创建目录结构...${NC}"
    
    directories=(
        "data"
        "cache"
        "logs"
        "temp"
        "output"
        "results"
    )
    
    for dir in "${directories[@]}"; do
        if [ ! -d "$dir" ]; then
            mkdir -p "$dir"
            echo "  创建目录: $dir"
        fi
    done
    
    echo -e "${GREEN}目录结构创建完成${NC}"
}

# 安装Python依赖
install_dependencies() {
    echo -e "${BLUE}安装Python依赖包...${NC}"
    
    echo "  正在安装核心依赖..."
    $PIP_CMD install -r requirements.txt
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}依赖包安装成功${NC}"
    else
        echo -e "${RED}依赖包安装失败${NC}"
        exit 1
    fi
}

# 配置环境变量
setup_environment() {
    echo -e "${BLUE}配置环境变量...${NC}"
    
    # 创建 .env 文件
    if [ ! -f ".env" ]; then
        echo "# ComfyUI-Gemini-Pro-Vision 环境变量配置" > .env
        echo "# 请填写您的Gemini API密钥" >> .env
        echo "GEMINI_API_KEY=your_api_key_here" >> .env
        echo "  创建了 .env 文件"
    fi
    
    # 复制配置文件
    if [ ! -f "config.yaml" ] && [ -f "configs/config.yaml" ]; then
        cp configs/config.yaml config.yaml
        echo "  复制了配置文件"
    fi
    
    echo -e "${GREEN}环境配置完成${NC}"
}

# 运行测试
run_tests() {
    echo -e "${BLUE}运行安装测试...${NC}"
    
    # 测试导入
    $PYTHON_CMD -c "
import sys
import importlib.util

def test_import(module_name, package_name=None):
    try:
        if package_name:
            spec = importlib.util.find_spec(package_name)
        else:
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

# 测试核心依赖
modules = [
    'torch',
    'PIL',
    'numpy',
    'cv2',
    'google.generativeai',
    'aiohttp',
    'requests'
]

success_count = 0
for module in modules:
    if test_import(module):
        success_count += 1

print(f'\\n测试结果: {success_count}/{len(modules)} 个模块导入成功')

if success_count == len(modules):
    print('🎉 所有依赖包测试通过！')
    sys.exit(0)
else:
    print('⚠️ 部分依赖包测试失败，但可能不影响基本功能')
    sys.exit(1)
"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}测试完成${NC}"
        return 0
    else
        echo -e "${YELLOW}测试发现问题，但安装可能仍然成功${NC}"
        return 1
    fi
}

# 显示安装后说明
show_post_install_info() {
    echo
    echo "🎉 ComfyUI-Gemini-Pro-Vision 安装完成！"
    echo "=================================================="
    echo
    echo -e "${GREEN}下一步操作:${NC}"
    echo "1. 编辑 .env 文件，填写您的Gemini API密钥:"
    echo "   GEMINI_API_KEY=your_actual_api_key"
    echo
    echo "2. 可选：修改 config.yaml 配置文件以适应您的需求"
    echo
    echo "3. 重启ComfyUI以加载新的节点"
    echo
    echo -e "${GREEN}节点说明:${NC}"
    echo "• 🎨 Gemini 基础图像生成器 - 文本生成图像"
    echo "• ✏️ Gemini 图像编辑器 - 智能图像编辑"
    echo "• 🔄 Gemini 多图像融合 - 图像合成融合"
    echo "• 🎭 Gemini 风格迁移 - 艺术风格转换"
    echo "• 🔀 Gemini 万物迁移 - 特征迁移转换"
    echo "• 📝 Gemini 提示词增强 - LLM提示词优化"
    echo "• 🔍 Gemini 图像分析 - 全面图像分析"
    echo "• ⚡ Gemini 批量处理 - 大规模批量操作"
    echo
    echo -e "${GREEN}文档和支持:${NC}"
    echo "• 查看 README.md 获取详细使用说明"
    echo "• 查看 docs/ 目录获取完整文档"
    echo "• 遇到问题请查看 logs/ 目录中的日志文件"
    echo
    echo -e "${BLUE}获取Gemini API密钥:${NC}"
    echo "访问: https://makersuite.google.com/app/apikey"
    echo
}

# 主安装流程
main() {
    echo "开始安装..."
    
    detect_os
    check_python
    check_pip
    check_comfyui
    create_directories
    install_dependencies
    setup_environment
    
    echo
    echo -e "${BLUE}运行安装验证...${NC}"
    if run_tests; then
        show_post_install_info
    else
        echo
        echo -e "${YELLOW}安装完成，但测试发现一些问题${NC}"
        echo "请检查上述错误信息，并确保您的环境配置正确"
        show_post_install_info
    fi
}

# 错误处理
set -e
trap 'echo -e "${RED}安装过程中发生错误，请检查错误信息${NC}"; exit 1' ERR

# 运行主程序
main "$@"