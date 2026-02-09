#!/bin/bash
#SBATCH --job-name=gsm8k_rl_qwen3_1.7b
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --partition=dc-gpu
#SBATCH --account=synthlaion
#SBATCH --time=00:10:00
#SBATCH --output=/p/project1/laionize/marianna/dc_agent/synthlaion-grant/logs/gsm8k_rl_qwen3_1.7b_%j.out

set -e


NUM_NODES=$SLURM_JOB_NUM_NODES
NUM_GPUS_PER_NODE=4


# POLICY_NUM_NODES=$(( NUM_NODES / 4 ))  # 25% of nodes for policy
POLICY_NUM_NODES=1
REF_NUM_NODES=$POLICY_NUM_NODES

echo "Total nodes: $NUM_NODES"
echo "GPUs per node: $NUM_GPUS_PER_NODE"
echo "Policy nodes: $POLICY_NUM_NODES"
echo "Ref nodes: $REF_NUM_NODES"


TENSOR_PARALLEL_SIZE=1
# NUM_INFERENCE_ENGINES=4
NUM_INFERENCE_ENGINES=$(( (NUM_NODES - POLICY_NUM_NODES) * NUM_GPUS_PER_NODE ))   # Use all GPUs for inference engines
# NUM_INFERENCE_ENGINES=$(( NUM_NODES * NUM_GPUS_PER_NODE / TENSOR_PARALLEL_SIZE  * / 2 ))  # Use 75% of total GPUs for inference engines
echo "Tensor parallel size: $TENSOR_PARALLEL_SIZE"
echo "Total inference engines: $NUM_INFERENCE_ENGINES"
TRAIN_BATCH_SIZE=384
EVAL_BATCH_SIZE=1024
EPOCHS=1
MAX_EPISODES=32
EVAL_INTERVAL=20
N_CONCURRENT_TRIALS=512
NUM_PARALLEL_WORKERS=768
TIMEOUT_SEC=600

export DC_AGENT=/p/project1/laionize/marianna/dc_agent
export DC_AGENT_TRAIN=$DC_AGENT/dc-agent/train
export SKYRL_HOME=/p/project1/laionize/marianna/dc_agent/SkyRL
export DCFT_SCRATCH=/p/scratch/synthlaion/dc-agent-shared

# ============================================================================
# HuggingFace cache - CRITICAL: Models must be pre-cached here
# ============================================================================
export HF_HUB_CACHE=${DCFT_SCRATCH}/hf_hub
export HF_HOME=${DCFT_SCRATCH}/hf_hub
export HF_DATASETS_CACHE=${DCFT_SCRATCH}/hf_hub
export MODELS_DIR=$HF_HUB_CACHE
export DATASETS_DIR=$HF_HUB_CACHE

# ============================================================================
# VLLM and Triton caches
# ============================================================================
export VLLM_CACHE_ROOT=${DCFT_SCRATCH}/vllm
export VLLM_CONFIG_ROOT=${DCFT_SCRATCH}/vllm_config
export TRITON_DUMP_DIR=${DCFT_SCRATCH}/triton_dump_dir
export TRITON_OVERRIDE_DIR=${DCFT_SCRATCH}/triton_override_dir
export TRITON_CACHE_DIR=/tmp/triton_cache_dir
export FLASHINFER_WORKSPACE_BASE=${DCFT_SCRATCH}/flashinfer_cache

# UV/Python caches
UV_CACHE_DIR=${DCFT_SCRATCH}/uv_cache
UV_TOOL_DIR=${DCFT_SCRATCH}/uv_tool
mkdir -p "$UV_CACHE_DIR" "$UV_TOOL_DIR"
export UV_CACHE_DIR UV_TOOL_DIR

# ============================================================================
# PROXY SETUP
# ============================================================================
PROXY_HOST="10.14.0.53"
PROXY_PORT="1080"

if nc -z $PROXY_HOST $PROXY_PORT 2>/dev/null; then
    echo "Proxy reachable at $PROXY_HOST:$PROXY_PORT"
else
    echo "WARNING: Proxy not reachable at $PROXY_HOST:$PROXY_PORT"
fi

export PROXYCHAINS_SOCKS5_HOST=$PROXY_HOST
export PROXYCHAINS_SOCKS5_PORT=$PROXY_PORT
export PROXYCHAINS_PRELOAD="/p/scratch/laionize/raj3/proxychains-ng/libproxychains4.so"

# ============================================================================
# OFFLINE MODE
# ============================================================================
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ============================================================================
# RUN NAME AND OUTPUT DIRECTORIES
# ============================================================================
MODEL_STRIPPED=$(echo ${MODEL} | tr '/' '_')
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_NAME="gsm8k_qwen3_8_1.7b_${MODEL_STRIPPED}_${NUM_NODES}nodes_${TIMESTAMP}"

USER_SCRATCH="${DCFT_SCRATCH}/users/${USER}"
mkdir -p "$USER_SCRATCH"

TRIALS_DIR="${USER_SCRATCH}/runs"
TRIAL_RUNS_DIR="${TRIALS_DIR}/trial_runs_${TIMESTAMP}"
mkdir -p "$TRIAL_RUNS_DIR"

export SKYRL_EXPORT_PATH="${USER_SCRATCH}/exports/$RUN_NAME"
mkdir -p "$SKYRL_EXPORT_PATH"

export EXPERIMENTS_DIR="${USER_SCRATCH}/experiments"
export WANDB_DIR="$EXPERIMENTS_DIR/wandb"
export WANDB_MODE=offline
mkdir -p "$WANDB_DIR"

# ============================================================================
# CONDA/ENVIRONMENT SETUP
# ============================================================================
export MINICONDA_PATH="/p/project1/ccstdl/nezhurina1/miniconda/miniconda"
export CONDA_ENV="/p/project1/ccstdl/envs/marianna/py3.12"
source ${MINICONDA_PATH}/bin/activate ${CONDA_ENV}

export DC_AGENT_ACTIVATE_ENV="source ${MINICONDA_PATH}/bin/activate ${CONDA_ENV}"

# Use patched harbor
export HARBOR_PATCHED=/p/project1/laionize/eguha/OpenThoughts-Agent/harbor_patched/src
export PYTHONPATH=${HARBOR_PATCHED}:$PYTHONPATH:${SKYRL_HOME}/skyrl-gym:${SKYRL_HOME}/skyrl-train:${SKYRL_HOME}/skyrl-train/examples
export PATH=$PATH:~/.local/bin

# ============================================================================
# API KEYS AND SECRETS
# ============================================================================
export WANDB_INIT_TIMEOUT=120
export WANDB_PROJECT=dc-agent
export WANDB_API_KEY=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

# Source secrets then override with new Daytona key
SECRET_ENV_PATH="${DC_AGENT_TRAIN}/hpc/dotenv/secret.env"
if [ -f "$SECRET_ENV_PATH" ]; then
    source "$SECRET_ENV_PATH"
    echo "Loaded secrets from $SECRET_ENV_PATH"
fi

# Use new Daytona API key
export DAYTONA_API_KEY=dtn_7ff746b032c547e741f0ef153ba7947b7d312c25711d4181423fcfe91cebb894
echo "Using new Daytona API key"


cd $DC_AGENT_TRAIN

echo "=============================================="
echo "Starting RL Training - Code Contests (BenSkyRL)"
echo "=============================================="
echo "Model: $MODEL"
echo "Dataset: $DATASET"
echo "Nodes: $NUM_NODES"
echo "SKYRL_HOME: $SKYRL_HOME"
echo "Run name: $RUN_NAME"
echo "Concurrent trials: $N_CONCURRENT_TRIALS"
echo "=============================================="

ulimit -c 0

SBATCH_DIR="${EXPERIMENTS_DIR}/sbatch_scripts"

cd $SKYRL_HOME

DATA_DIR=${DATASETS_DIR}/gsm8k
MODEL_PATH="/p/scratch/synthlaion/dc-agent-shared/hf_hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/"



bash /p/project1/laionize/marianna/dc_agent/dc-agent/eval/JSC/start_ray_server.sh


: "${MAX_STALENESS_STEPS:=4}"
: "${NUM_PARALLEL_GENERATION_WORKERS:=$(( TRAIN_BATCH_SIZE * (MAX_STALENESS_STEPS + 1) ))}"

USE_TIS=true
TIS_IMP_RATIO_CAP=2.0

CHAT_TEMPLATE_PATH=${SKYRL_HOME}/skyrl-train/examples/terminal_bench/qwen3_thinking_acc.jinja2


cd $SKYRL_HOME/skyrl-train
# Launch with all settings via CLI (YAML config not supported by this hpc.launch version)
python  -m examples.fully_async.main_async \
    data.train_data="['$DATA_DIR/train.parquet']" \
    data.val_data="['$DATA_DIR/validation.parquet']" \
    trainer.fully_async.max_staleness_steps=${MAX_STALENESS_STEPS} \
    trainer.fully_async.num_parallel_generation_workers=${NUM_PARALLEL_GENERATION_WORKERS} \
    trainer.algorithm.advantage_estimator="grpo" \
    trainer.algorithm.use_tis=$USE_TIS \
    trainer.algorithm.tis_imp_ratio_cap=$TIS_IMP_RATIO_CAP \
    trainer.algorithm.use_kl_loss=true \
    trainer.placement.colocate_all=false \
    trainer.strategy=fsdp2 \
    trainer.policy.model.path=${MODEL_PATH} \
    trainer.placement.policy_num_nodes=$POLICY_NUM_NODES \
    trainer.placement.ref_num_nodes=$REF_NUM_NODES \
    trainer.placement.policy_num_gpus_per_node=4 \
    trainer.placement.ref_num_gpus_per_node=4 \
    generator.num_inference_engines=$NUM_INFERENCE_ENGINES \
    generator.inference_engine_tensor_parallel_size=$TENSOR_PARALLEL_SIZE \
    +generator.engine_init_kwargs.custom_chat_template_chat_completion_path=$CHAT_TEMPLATE_PATH \
    trainer.epochs=$EPOCHS \
    trainer.eval_batch_size=$EVAL_BATCH_SIZE \
    trainer.eval_before_train=false \
    trainer.eval_interval=$EVAL_INTERVAL \
    trainer.update_epochs_per_batch=1 \
    trainer.train_batch_size=$TRAIN_BATCH_SIZE \
    trainer.policy_mini_batch_size=$TRAIN_BATCH_SIZE \
    trainer.micro_forward_batch_size_per_gpu=4 \
    trainer.micro_train_batch_size_per_gpu=4 \
    trainer.ckpt_interval=5 \
    trainer.max_prompt_length=2048 \
    generator.sampling_params.max_generate_length=1024 \
    trainer.policy.optimizer_config.lr=1.0e-6 \
    trainer.policy.optimizer_config.weight_decay=0.01 \
    generator.n_samples_per_prompt=8 \
    generator.gpu_memory_utilization=0.8 \
    generator.eval_n_samples_per_prompt=1 \
    trainer.logger=wandb \
    trainer.run_name="$RUN_NAME" \
    trainer.resume_mode=latest \
    generator.backend=vllm \
    generator.run_engines_locally=true \
    generator.weight_sync_backend=nccl \
    generator.async_engine=true \
    generator.batched=false \
    generator.enable_http_endpoint=true \
    hydra.run.dir="${EXPERIMENTS_DIR}/hydra/${RUN_NAME}"