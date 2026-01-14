#!/bin/bash
# 编译LaTeX项目报告

echo "======================================================"
echo "📝 编译LaTeX项目报告"
echo "======================================================"

cd /home/honglianglu/hdd/AI3601RL/Proj

# 检查pdflatex是否安装
if ! command -v pdflatex &> /dev/null; then
    echo "❌ 错误: pdflatex未安装"
    echo "请安装: sudo apt-get install texlive-full"
    exit 1
fi

echo "编译 project_report.tex..."
echo ""

# 第一次编译
pdflatex -interaction=nonstopmode project_report.tex

# 第二次编译（处理引用）
pdflatex -interaction=nonstopmode project_report.tex

# 清理辅助文件
rm -f project_report.aux project_report.log project_report.out

echo ""
echo "======================================================"
echo "✅ 编译完成！"
echo "======================================================"
echo "生成的PDF: project_report.pdf"
echo ""
echo "打开PDF:"
echo "  xdg-open project_report.pdf"
echo "或"
echo "  evince project_report.pdf"
echo "======================================================"
