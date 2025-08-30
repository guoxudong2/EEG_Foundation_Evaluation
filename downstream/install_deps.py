#!/usr/bin/env python3
"""
安装必要依赖的脚本
"""

import subprocess
import sys
import os

def run_command(command):
    """运行命令并返回结果"""
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        return result.returncode == 0, result.stdout, result.stderr
    except Exception as e:
        return False, "", str(e)

def check_package(package_name):
    """检查包是否已安装"""
    try:
        __import__(package_name)
        return True
    except ImportError:
        return False

def install_package(package_name, pip_name=None):
    """安装单个包"""
    if pip_name is None:
        pip_name = package_name
    
    print(f"安装 {package_name}...")
    success, stdout, stderr = run_command(f"pip3 install {pip_name}")
    
    if success:
        print(f"✅ {package_name} 安装成功")
        return True
    else:
        print(f"❌ {package_name} 安装失败: {stderr}")
        return False

def main():
    """主安装流程"""
    print("🚀 开始安装训练脚本所需依赖")
    print("=" * 50)
    
    # 必要的包列表
    packages = [
        ('numpy', 'numpy'),
        ('torch', 'torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu'),
        ('sklearn', 'scikit-learn'),
        ('pytorch_lightning', 'pytorch-lightning'),
        ('pandas', 'pandas'),
        ('yaml', 'pyyaml')
    ]
    
    installed_count = 0
    failed_packages = []
    
    for package_name, pip_name in packages:
        print(f"\\n检查 {package_name}...")
        
        if check_package(package_name):
            print(f"✅ {package_name} 已安装")
            installed_count += 1
        else:
            print(f"⚠️ {package_name} 未安装")
            if install_package(package_name, pip_name):
                installed_count += 1
            else:
                failed_packages.append(package_name)
    
    print("\\n" + "=" * 50)
    print("📊 安装结果:")
    print(f"成功: {installed_count}/{len(packages)}")
    
    if failed_packages:
        print(f"失败: {failed_packages}")
        print("\\n🔧 手动安装命令:")
        for package_name, pip_name in packages:
            if package_name in failed_packages:
                print(f"pip3 install {pip_name}")
    else:
        print("🎉 所有依赖安装完成!")
        print("\\n▶️ 现在可以运行:")
        print("python3 train_with_existing_data.py")
    
    # 验证关键包
    print("\\n🧪 验证安装:")
    key_packages = ['numpy', 'torch']
    for pkg in key_packages:
        try:
            __import__(pkg)
            print(f"✅ {pkg} 可正常导入")
        except ImportError:
            print(f"❌ {pkg} 导入失败")

if __name__ == "__main__":
    main()