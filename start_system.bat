@echo off
echo ========================================
echo 新能源汽车故障诊断系统启动脚本
echo ========================================
echo.

echo 检查Python环境...
python --version
if %errorlevel% neq 0 (
    echo 错误: 未找到Python环境，请先安装Python 3.8+
    pause
    exit /b 1
)

echo.
echo 检查依赖包...
python -c "import streamlit, torch, transformers" 2>nul
if %errorlevel% neq 0 (
    echo 警告: 部分依赖包可能未安装，正在安装...
    pip install -r requirements.txt
)

echo.
echo 启动系统...
echo 系统将在浏览器中自动打开: http://localhost:8501
echo 按 Ctrl+C 停止系统
echo.

python -m streamlit run complete_ev_diagnosis_system.py --server.port 8501 --server.headless true

pause

