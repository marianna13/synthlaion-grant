#!/bin/bash
#SBATCH --job-name=vllm_bench
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --partition=dc-gpu-devel
#SBATCH --account=synthlaion
#SBATCH --time=01:00:00
#SBATCH --output=/p/project1/laionize/marianna/dc_agent/synthlaion-grant/logs/vllm_bench_%j.out

# Usage (submitted by run_scaling_test.sh, or manually):
#   sbatch --nodes=1 run_vllm_benchmark.sh
#   sbatch --nodes=2 run_vllm_benchmark.sh
#   sbatch --nodes=4 run_vllm_benchmark.sh

set -e

# ============================================================================
# Configuration (override via environment)
# ============================================================================
: "${MODEL:=/p/data1/mmlaion/shared/models/Qwen/Qwen3-32B}"
: "${TENSOR_PARALLEL_SIZE:=2}"
: "${MAX_GENERATE_LENGTH:=32000}"
: "${PROMPT_LENGTH:=long}"
: "${GPU_MEMORY_UTILIZATION:=0.94}"
: "${BATCH_SIZES:=512}"
: "${DTYPE:=auto}"

NUM_NODES=$SLURM_JOB_NUM_NODES
NUM_GPUS_PER_NODE=4
TOTAL_GPUS=$((NUM_NODES * NUM_GPUS_PER_NODE))

# Data parallel = number of nodes (TP=4 within each node, DP across nodes)
DATA_PARALLEL_SIZE=2

SCRIPT_DIR="/p/project1/laionize/marianna/dc_agent/synthlaion-grant"
BENCHMARK_SCRIPT="${SCRIPT_DIR}/vllm_benchmark.py"

PIPELINE_PARALLEL_SIZE=1 # No pipeline parallelism for this benchmark

echo "=============================================="
echo "vLLM Throughput Benchmark"
echo "=============================================="
echo "Nodes: $NUM_NODES"
echo "GPUs/node: $NUM_GPUS_PER_NODE"
echo "Total GPUs: $TOTAL_GPUS"
echo "Model: $MODEL"
echo "TP: $TENSOR_PARALLEL_SIZE, PP: $PIPELINE_PARALLEL_SIZE, DP: $DATA_PARALLEL_SIZE"
echo "Batch sizes: $BATCH_SIZES"
echo "Max generate length: $MAX_GENERATE_LENGTH"
echo "Job ID: $SLURM_JOB_ID"
echo "=============================================="

# ============================================================================
# Environment setup (mirrors run_rl_gsm8k.sh)
# ============================================================================
export DCFT_SCRATCH=/p/scratch/synthlaion/dc-agent-shared

export HF_HUB_CACHE=${DCFT_SCRATCH}/hf_hub
export HF_HOME=${DCFT_SCRATCH}/hf_hub
export HF_DATASETS_CACHE=${DCFT_SCRATCH}/hf_hub

export VLLM_CACHE_ROOT=${DCFT_SCRATCH}/vllm
export VLLM_CONFIG_ROOT=${DCFT_SCRATCH}/vllm_config
export TRITON_DUMP_DIR=${DCFT_SCRATCH}/triton_dump_dir
export TRITON_OVERRIDE_DIR=${DCFT_SCRATCH}/triton_override_dir
export TRITON_CACHE_DIR=/tmp/triton_cache_dir
export FLASHINFER_WORKSPACE_BASE=${DCFT_SCRATCH}/flashinfer_cache

UV_CACHE_DIR=${DCFT_SCRATCH}/uv_cache
UV_TOOL_DIR=${DCFT_SCRATCH}/uv_tool
mkdir -p "$UV_CACHE_DIR" "$UV_TOOL_DIR"
export UV_CACHE_DIR UV_TOOL_DIR

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Conda
export MINICONDA_PATH="/p/project1/ccstdl/nezhurina1/miniconda/miniconda"
export CONDA_ENV="/p/project1/ccstdl/envs/marianna/py3.12"
source ${MINICONDA_PATH}/bin/activate ${CONDA_ENV}

export PATH=$PATH:~/.local/bin
ulimit -c 0

# ============================================================================
# Output directory
# ============================================================================
RESULTS_DIR="${SCRIPT_DIR}/benchmark_results"
mkdir -p "$RESULTS_DIR"
mkdir -p "${SCRIPT_DIR}/logs"


echo ""
echo "Starting Ray cluster across $NUM_NODES nodes..."

nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)
head_node=${nodes_array[0]}
head_node_i="${head_node}i"
head_node_ip=$(nslookup "$head_node_i" | grep 'Address' | tail -n1 | awk '{print $2}')

port=6379
ip_head="${head_node_ip}:${port}"
export ip_head

echo "Head node: $head_node ($head_node_ip)"

# Start head
srun --nodes=1 --ntasks=1 --gres=gpu:4 --overlap -w "$head_node" \
    ray start --head --node-ip-address="$head_node_ip" --port=$port \
    --num-cpus 48 --num-gpus 4 --block &
sleep 10

# Start workers
worker_num=$((NUM_NODES - 1))
for ((i = 1; i <= worker_num; i++)); do
    node_i=${nodes_array[$i]}
    node_i_ip="${node_i}i"
    node_i_ip_addr=$(nslookup "$node_i_ip" | grep 'Address' | tail -n1 | awk '{print $2}')
    echo "Starting worker $i at $node_i ($node_i_ip_addr)"
    srun --nodes=1 --ntasks=1 --gres=gpu:4 --overlap -w "$node_i" \
        ray start --address "$ip_head" --node-ip-address="$node_i_ip_addr" \
        --num-cpus 48 --num-gpus 4 --block &
    sleep 5
done

export RAY_ADDRESS=$ip_head
echo "Ray cluster ready at $RAY_ADDRESS"
sleep 10

# ============================================================================
# Run benchmark
# ============================================================================
RUN_LABEL="${NUM_NODES}nodes_tp${TENSOR_PARALLEL_SIZE}_pp${PIPELINE_PARALLEL_SIZE}"

python "$BENCHMARK_SCRIPT" \
    --model "$MODEL" \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
    --pipeline-parallel-size "$PIPELINE_PARALLEL_SIZE" \
    --data-parallel-size "$DATA_PARALLEL_SIZE" \
    --batch-sizes $BATCH_SIZES \
    --max-generate-length "$MAX_GENERATE_LENGTH" \
    --prompt-length "$PROMPT_LENGTH" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --output-dir "$RESULTS_DIR" \
    --run-label "$RUN_LABEL" \
    --dtype "$DTYPE" \
    --trust-remote-code

echo ""
echo "Benchmark complete. Results in $RESULTS_DIR"
