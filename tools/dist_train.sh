#!/usr/bin/env bash

CONFIG=$1
GPUS=$2
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${PORT:-29500}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

# 优化NCCL配置 - 最大化性能
export NCCL_SOCKET_IFNAME=^docker0,lo

# 启用P2P通信（GPU直连）
export NCCL_P2P_DISABLE=0

# 使用共享内存加速
export NCCL_SHM_DISABLE=0

# 启用跨NIC通信
export NCCL_CROSS_NIC=1

# 使用NVLink
export NCCL_NVLS_ENABLE=1

# 基本超时设置
export NCCL_TIMEOUT=600
export NCCL_BLOCKING_WAIT=0
export NCCL_ASYNC_ERROR_HANDLING=1

# 最小化调试输出
export NCCL_DEBUG=WARN

# 使用高性能的allreduce算法
export NCCL_ALGO=Ring,Pipe

# 使用单GPU训练，避免分布式问题
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5

# export TORCH_DISTRIBUTED_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --nproc_per_node=$GPUS \
    --master_port=$PORT \
    $(dirname "$0")/train.py \
    $CONFIG \
    --seed 0 \
    --launcher pytorch ${@:3}
