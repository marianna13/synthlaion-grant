#!/bin/bash
# RL Training Script for JSC (JURECA) - Code Contests with DCAgent sandboxes
# Using BenSkyRL (more advanced HarborConfigBuilder) with YAML config
# Dataset: DCAgent/code-contests-sandboxes-with-tests
# Model: laion/nl2bash-bugsseq_Qwen3-8B
set -e

export DC_AGENT=/p/project1/laionize/marianna/dc_agent
export DC_AGENT_TRAIN=$DC_AGENT/dc-agent/train
export SKYRL_HOME=/p/project1/laionize/eguha/OpenThoughts-Agent/BenSkyRL
export DCFT_SCRATCH=/p/scratch/synthlaion/dc-agent-shared


export MINICONDA_PATH="/p/project1/ccstdl/nezhurina1/miniconda/miniconda"
export CONDA_ENV="/p/project1/ccstdl/envs/marianna/py3.12"
source ${MINICONDA_PATH}/bin/activate ${CONDA_ENV}

export HF_HUB_CACHE=${DCFT_SCRATCH}/hf_hub
export HF_HOME=${DCFT_SCRATCH}/hf_hub
export HF_DATASETS_CACHE=${DCFT_SCRATCH}/hf_hub
export MODELS_DIR=$HF_HUB_CACHE
export DATASETS_DIR=$HF_HUB_CACHE


SCRIPT="/p/project1/laionize/marianna/dc_agent/SkyRL/skyrl-train/examples/gsm8k/gsm8k_dataset.py"
OUTPUT_DIR=${DATASETS_DIR}/gsm8k

python $SCRIPT --output_dir $OUTPUT_DIR
