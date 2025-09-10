#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ComfyUI-Gemini-Pro-Vision Python 安装脚本
支持跨平台自动安装和配置
"""

import os
import sys
import subprocess
import json
import shutil
import platform
from pathlib import Path
from typing import List, Dict, Optional

class GeminiInstaller:
    """ComfyUI-Gemini-Pro-Vision 安装器"""
    
    def __init__(self):
        self.system = platform.system().lower()
        self.python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
        self.install_path = Path.cwd()
        self.required_python_version = (3, 8)
        
        # 安装状态
        self.status = {
            "python_check": False,
            "dependencies": False,
            "directories": False,
            "configuration": False,
            "tests": False
        }
        
        print("🌟 ComfyUI-Gemini-Pro-Vision 安装程序")
        print("=" * 50)
        print(f"系统: {platform.system()} {platform.release()}")
        print(f"Python: {sys.version}")
        print(f"安装路径: {self.install_path}")
        print()

    def check_python_version(self) -> bool:
        """检查Python版本"""
        print("🔍 检查Python版本...")
        
        if sys.version_info >= self.required_python_version:
            print(f"✅ Python版本检查通过: {self.python_version}")
            self.status["python_check"] = True
            return True
        else:
            print(f"❌ Python版本过低: {self.python_version}")
            print(f"需要Python {self.required_python_version[0]}.{self.required_python_version[1]}或更高版本")
            return False

    def check_comfyui_installation(self) -> bool:
        """检查ComfyUI安装"""
        print("🔍 检查ComfyUI安装...")
        
        # 常见的ComfyUI路径
        comfyui_paths = [
            Path("./ComfyUI"),
            Path("../ComfyUI"),
            Path("../../ComfyUI"),
            Path.home() / "ComfyUI",
        ]
        
        for path in comfyui_paths:
            if path.exists() and (path / "main.py").exists():
                print(f"✅ 找到ComfyUI: {path}")
                return True
        
        print("⚠️ 未找到ComfyUI安装")
        print("请确保ComfyUI已正确安装")
        print("下载地址: https://github.com/comfyanonymous/ComfyUI")
        
        response = input("是否继续安装？(y/N): ")
        return response.lower() == 'y'

    def create_directories(self) -> bool:
        """创建必要的目录结构"""
        print("📁 创建目录结构...")
        
        directories = [
            "data",
            "cache", 
            "logs",
            "temp",
            "output",
            "results"
        ]
        
        try:
            for dir_name in directories:
                dir_path = self.install_path / dir_name
                dir_path.mkdir(exist_ok=True)
                print(f"  📂 {dir_name}")
            
            print("✅ 目录结构创建完成")
            self.status["directories"] = True
            return True
        except Exception as e:
            print(f"❌ 目录创建失败: {e}")
            return False

    def install_dependencies(self) -> bool:
        """安装Python依赖"""
        print("📦 安装Python依赖包...")
        
        requirements_file = self.install_path / "requirements.txt"
        if not requirements_file.exists():
            print(f"❌ 未找到requirements.txt文件")
            return False
        
        try:
            # 升级pip
            print("  📦 升级pip...")
            subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], 
                         check=True, capture_output=True)
            
            # 安装依赖
            print("  📦 安装依赖包...")
            result = subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(requirements_file)],
                                  check=True, capture_output=True, text=True)
            
            print("✅ 依赖包安装成功")
            self.status["dependencies"] = True
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ 依赖安装失败: {e}")
            if e.stdout:
                print(f"输出: {e.stdout}")
            if e.stderr:
                print(f"错误: {e.stderr}")
            return False

    def setup_configuration(self) -> bool:
        """设置配置文件"""
        print("⚙️ 配置环境...")
        
        try:
            # 创建.env文件
            env_file = self.install_path / ".env"
            if not env_file.exists():
                env_content = """# ComfyUI-Gemini-Pro-Vision 环境变量配置
# 请填写您的Gemini API密钥
GEMINI_API_KEY=your_api_key_here

# 可选配置
GEMINI_MODEL=gemini-2.0-flash-exp
GEMINI_TIMEOUT=60
ENABLE_CACHE=true
CACHE_DIR=./cache
LOG_LEVEL=INFO
"""
                env_file.write_text(env_content, encoding='utf-8')
                print("  📝 创建.env文件")
            
            # 复制配置文件
            config_source = self.install_path / "configs" / "config.yaml"
            config_target = self.install_path / "config.yaml"
            
            if config_source.exists() and not config_target.exists():
                shutil.copy2(config_source, config_target)
                print("  📝 复制配置文件")
            
            print("✅ 环境配置完成")
            self.status["configuration"] = True
            return True
            
        except Exception as e:
            print(f"❌ 配置失败: {e}")
            return False

    def run_tests(self) -> bool:
        """运行安装测试"""
        print("🧪 运行安装测试...")
        
        test_modules = [
            "torch",
            "PIL", 
            "numpy",
            "cv2",
            "google.generativeai",
            "aiohttp",
            "requests",
            "yaml",
            "asyncio"
        ]
        
        success_count = 0
        
        for module in test_modules:
            try:
                __import__(module)
                print(f"  ✅ {module}")
                success_count += 1
            except ImportError:
                print(f"  ❌ {module}")
        
        success_rate = success_count / len(test_modules)
        print(f"\n测试结果: {success_count}/{len(test_modules)} ({success_rate:.1%})")
        
        if success_rate >= 0.8:
            print("✅ 测试通过")
            self.status["tests"] = True
            return True
        else:
            print("⚠️ 测试发现问题，但可能不影响基本功能")
            return False

    def show_post_install_info(self):
        """显示安装后信息"""
        print("\n" + "=" * 50)
        print("🎉 ComfyUI-Gemini-Pro-Vision 安装完成！")
        print("=" * 50)
        
        print("\n📋 下一步操作:")
        print("1. 编辑 .env 文件，填写您的Gemini API密钥:")
        print("   GEMINI_API_KEY=your_actual_api_key")
        print("\n2. 可选：修改 config.yaml 配置文件")
        print("\n3. 重启ComfyUI以加载新的节点")
        
        print("\n🎨 可用节点:")
        nodes = [
            "🎨 Gemini 基础图像生成器 - 文本生成图像",
            "✏️ Gemini 图像编辑器 - 智能图像编辑", 
            "🔄 Gemini 多图像融合 - 图像合成融合",
            "🎭 Gemini 风格迁移 - 艺术风格转换",
            "🔀 Gemini 万物迁移 - 特征迁移转换",
            "📝 Gemini 提示词增强 - LLM提示词优化",
            "🔍 Gemini 图像分析 - 全面图像分析",
            "⚡ Gemini 批量处理 - 大规模批量操作"
        ]
        
        for node in nodes:
            print(f"  • {node}")
        
        print("\n📚 文档和支持:")
        print("  • README.md - 详细使用说明")
        print("  • docs/ - 完整文档")
        print("  • logs/ - 日志文件")
        
        print("\n🔑 获取API密钥:")
        print("  访问: https://makersuite.google.com/app/apikey")
        
        print("\n📊 安装状态:")
        for step, status in self.status.items():
            status_icon = "✅" if status else "❌"
            print(f"  {status_icon} {step}")

    def install(self) -> bool:
        """执行完整安装流程"""
        print("🚀 开始安装流程...\n")
        
        # 检查Python版本
        if not self.check_python_version():
            return False
        
        # 检查ComfyUI
        if not self.check_comfyui_installation():
            return False
        
        # 创建目录
        if not self.create_directories():
            return False
        
        # 安装依赖
        if not self.install_dependencies():
            return False
        
        # 配置环境
        if not self.setup_configuration():
            return False
        
        # 运行测试
        self.run_tests()  # 测试失败不阻止安装完成
        
        # 显示完成信息
        self.show_post_install_info()
        
        return True

def main():
    """主函数"""
    try:
        installer = GeminiInstaller()
        
        # 检查是否在正确的目录
        if not (Path.cwd() / "requirements.txt").exists():
            print("❌ 错误: 请在ComfyUI-Gemini-Pro-Vision项目根目录运行此脚本")
            return 1
        
        success = installer.install()
        
        if success:
            print("\n🎉 安装成功完成！")
            return 0
        else:
            print("\n❌ 安装过程中发生错误")
            return 1
            
    except KeyboardInterrupt:
        print("\n\n⚠️ 安装被用户中断")
        return 1
    except Exception as e:
        print(f"\n❌ 安装失败: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())