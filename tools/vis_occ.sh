#!/bin/bash
# 无头服务器可视化脚本
# 用法: ./run_vis_occ_headless.sh <预测结果路径> <数据集根路径> <保存路径>

# 检查参数
# if [ "$#" -lt 3 ]; then
#     echo "用法: $0 <预测结果路径> <数据集根路径> <保存路径> [其他参数]"
#     echo "示例: $0 ./results ./data/nuscenes ./vis --vis-frames 100"
#     exit 1
# fi

RESULTS_PATH="work_dirs/flashocc-r50/result"
ROOT_PATH="./data/nuscenes"
SAVE_PATH="work_dirs/flashocc-r50/vis"
shift 3
EXTRA_ARGS="--draw-gt"

# 检查是否安装了 xvfb-run
if ! command -v xvfb-run &> /dev/null; then
    echo "错误: xvfb-run 未安装"
    echo "请先安装 xvfb:"
    echo "  Ubuntu/Debian: sudo apt-get install xvfb"
    echo "  CentOS/RHEL: sudo yum install xorg-x11-server-Xvfb"
    exit 1
fi

# 使用 xvfb-run 运行可视化脚本
echo "开始运行可视化（无头模式）..."
echo "结果路径: $RESULTS_PATH"
echo "数据集路径: $ROOT_PATH"
echo "保存路径: $SAVE_PATH"
echo ""

xvfb-run -a -s "-screen 0 1920x1080x24" \
    python tools/analysis_tools/vis_occ.py \
    "$RESULTS_PATH" \
    --root_path "$ROOT_PATH" \
    --save_path "$SAVE_PATH" \
    --format image \
    $EXTRA_ARGS

echo ""
echo "可视化完成！结果已保存到: $SAVE_PATH"

