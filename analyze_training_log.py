#!/usr/bin/env python3
"""Analyze SkyRL training log files and report throughput metrics, timings, and issues.

Usage:
    python analyze_training_log.py <log_file> [--json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

# Strip ANSI escape codes
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\[(?:\d+;)*\d*m")

# Timestamp patterns
TS_PATTERNS = [
    # 2026-02-05 20:08:44.180
    re.compile(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)"),
    # 2026-02-05 20:08:44,180
    re.compile(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2},\d+)"),
    # 02-05 20:08:44
    re.compile(r"(\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})"),
]

# Phase timing: Finished: 'PHASE_NAME', time cost: XXXs
PHASE_RE = re.compile(r"Finished:\s+'([^']+)',\s+time cost:\s+([\d.]+)s")

# Step completion with total time
STEP_FINISHED_RE = re.compile(r"Finished:\s+'step',\s+time cost:\s+([\d.]+)s")

# Global step
GLOBAL_STEP_RE = re.compile(r"global_step\s*(?:now\s*)?=\s*(\d+)")

# vLLM throughput
VLLM_RE = re.compile(
    r"Avg prompt throughput:\s+([\d.]+)\s+tokens/s,\s+"
    r"Avg generation throughput:\s+([\d.]+)\s+tokens/s,\s+"
    r"Running:\s+(\d+)\s+reqs?,\s+"
    r"Waiting:\s+(\d+)\s+reqs?,\s+"
    r"GPU KV cache usage:\s+([\d.]+)%,\s+"
    r"Prefix cache hit rate:\s+([\d.]+)%"
)

# Rewards
REWARD_RE = re.compile(
    r"reward/avg_pass_at_\d+:\s+([\d.]+),\s+reward/avg_raw_reward:\s+([\d.]+)"
)
FINAL_REWARD_RE = re.compile(
    r"avg_final_rewards:\s+([\d.]+),\s+avg_response_length:\s+([\d.]+)"
)

# Loss dict
LOSS_RE = re.compile(r"\{['\"]final_loss['\"]:\s*(-?[\d.eE+-]+)")
POLICY_LOSS_RE = re.compile(r"['\"]policy_loss['\"]:\s*(-?[\d.eE+-]+)")
POLICY_KL_RE = re.compile(r"['\"]policy_kl['\"]:\s*(-?[\d.eE+-]+)")
ENTROPY_RE = re.compile(r"['\"]policy_entropy['\"]:\s*(-?[\d.eE+-]+)")
GRAD_NORM_RE = re.compile(r"['\"]raw_grad_norm['\"]:\s*(-?[\d.eE+-]+)")

# Training progress bars
TRAIN_PROGRESS_RE = re.compile(
    r"Training (?:Batches Processed|Step Progress):\s+(\d+)%\|.*?\|\s+(\d+)/(\d+)"
)

# Generation timing (GSM8K style)
GEN_FINISHED_RE = re.compile(r"Finished:\s+'generate',\s+time cost:\s+([\d.]+)s")

# Generation buffer (terminal bench style)
GEN_BUFFER_RE = re.compile(
    r"Finished:\s+'wait_for_generation_buffer',\s+time cost:\s+([\d.]+)s"
)

# Batch generation complete
BATCH_GEN_RE = re.compile(
    r"Batch generation complete:\s+(\d+)/(\d+)\s+successful,\s+(\d+)\s+failed"
)

# Errors
OOM_RE = re.compile(r"OutOfMemoryError|CUDA out of memory", re.IGNORECASE)
CANCEL_RE = re.compile(r"CANCELLED DUE TO TIME LIMIT")
ERROR_RE = re.compile(r"(?:^|[\s|])(?:ERROR|error:|Error\b)", re.IGNORECASE)

# Config patterns
TOTAL_STEPS_RE = re.compile(r"Total (?:training )?steps:\s+(\d+)")
NUM_STEPS_RE = re.compile(r"Number of steps per epoch:\s+(\d+)")
RUN_NAME_RE = re.compile(r"(?:run_name|Run name)[=:]\s*(\S+)")
TRAIN_BATCH_RE = re.compile(r"train_batch_size:\s+(\d+)")
MODEL_PATH_RE = re.compile(r"path:\s+.*/models--([^/]+)/")
NUM_NODES_RE = re.compile(r"policy_num_nodes:\s+(\d+)")
GPUS_PER_NODE_RE = re.compile(r"policy_num_gpus_per_node:\s+(\d+)")
NUM_ENGINES_RE = re.compile(r"num_inference_engines[=:]\s*(\d+)")
CHECKPOINT_RE = re.compile(r"Saving model to\s+(\S+)")
N_SAMPLES_RE = re.compile(r"n_samples_per_prompt[=:]\s*(\d+)")
MAX_GEN_LEN_RE = re.compile(r"max_generate_length[=:]\s*(\d+)")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def parse_timestamp(line: str) -> datetime | None:
    for pat in TS_PATTERNS:
        m = pat.search(line)
        if m:
            ts_str = m.group(1).replace(",", ".")
            try:
                return datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f")
            except ValueError:
                pass
            try:
                return datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                pass
            try:
                # Short format (no year) - assume current year context
                dt = datetime.strptime(ts_str, "%m-%d %H:%M:%S")
                return dt.replace(year=2026)
            except ValueError:
                pass
    return None


@dataclass
class StepMetrics:
    step: int = 0
    total_time: float = 0.0
    generation_time: float = 0.0
    fwd_logprobs_time: float = 0.0
    compute_advantages_time: float = 0.0
    policy_train_time: float = 0.0
    sync_weights_time: float = 0.0
    convert_input_time: float = 0.0
    other_phases: dict = field(default_factory=dict)
    reward_pass_at_k: float | None = None
    reward_raw: float | None = None
    final_reward: float | None = None
    response_length: float | None = None
    final_loss: float | None = None
    policy_loss: float | None = None
    policy_kl: float | None = None
    entropy: float | None = None
    grad_norm: float | None = None


@dataclass
class VLLMSample:
    timestamp: datetime | None
    prompt_throughput: float
    gen_throughput: float
    running_reqs: int
    waiting_reqs: int
    kv_cache_pct: float
    prefix_cache_pct: float


@dataclass
class LogAnalysis:
    # Metadata
    log_file: str = ""
    run_name: str = ""
    model_name: str = ""
    total_steps: int = 0
    completed_steps: int = 0
    train_batch_size: int = 0
    num_nodes: int = 0
    gpus_per_node: int = 0
    num_engines: int = 0
    n_samples_per_prompt: int = 0
    max_generate_length: int = 0

    # Timing
    first_timestamp: datetime | None = None
    last_timestamp: datetime | None = None
    init_weight_sync_time: float = 0.0

    # Steps
    steps: list = field(default_factory=list)

    # vLLM throughput samples
    vllm_samples: list = field(default_factory=list)

    # Errors
    oom_errors: list = field(default_factory=list)
    cancelled: bool = False
    error_lines: list = field(default_factory=list)

    # Checkpoints
    checkpoints: list = field(default_factory=list)


def _is_real_error(line: str) -> bool:
    """Filter out false-positive error lines from model-generated text or benign warnings."""
    lower = line.lower()
    # Model-generated text often contains "error" in natural language
    if "i can't see any error" in lower or "i don't see any error" in lower:
        return False
    if "seems correct" in lower and "error" in lower:
        return False
    # Only match lines that look like actual system/framework errors
    # Must have ERROR log level, or srun/ray error markers
    if re.search(r"\bERROR\s+\d{2}-\d{2}\s", line):
        return True  # vLLM/framework ERROR log
    if re.search(r"\|\s*ERROR\s+\|", line):
        return True  # SkyRL loguru ERROR
    if "srun: error:" in lower:
        return True
    if "Fatal Python error" in line:
        return True
    if "FutureWarning" in line:
        return True
    if re.search(r"\[E\d+\s", line):  # PyTorch error format [E205 ...]
        return True
    if "raylet" in lower and ("error" in lower or "died" in lower):
        return True
    # Skip everything else (model output, benign text)
    return False


def analyze_log(filepath: str) -> LogAnalysis:
    result = LogAnalysis(log_file=filepath)
    lines = Path(filepath).read_text(errors="replace").splitlines()

    current_step = StepMetrics()
    step_counter = 0
    phase_accumulator: dict[str, float] = {}
    last_reward_pass = None
    last_reward_raw = None
    last_final_reward = None
    last_response_length = None
    last_loss_metrics: dict = {}

    for i, raw_line in enumerate(lines, 1):
        line = strip_ansi(raw_line)

        # Track first/last timestamp
        ts = parse_timestamp(line)
        if ts:
            if result.first_timestamp is None:
                result.first_timestamp = ts
            result.last_timestamp = ts

        # Config extraction
        m = RUN_NAME_RE.search(line)
        if m and not result.run_name:
            result.run_name = m.group(1)

        m = MODEL_PATH_RE.search(line)
        if m and not result.model_name:
            result.model_name = m.group(1).replace("--", "/")

        m = TOTAL_STEPS_RE.search(line)
        if m:
            result.total_steps = int(m.group(1))

        m = NUM_STEPS_RE.search(line)
        if m and not result.total_steps:
            result.total_steps = int(m.group(1))

        m = TRAIN_BATCH_RE.search(line)
        if m and not result.train_batch_size:
            result.train_batch_size = int(m.group(1))

        m = NUM_NODES_RE.search(line)
        if m and not result.num_nodes:
            result.num_nodes = int(m.group(1))

        m = GPUS_PER_NODE_RE.search(line)
        if m and not result.gpus_per_node:
            result.gpus_per_node = int(m.group(1))

        m = NUM_ENGINES_RE.search(line)
        if m and not result.num_engines:
            result.num_engines = int(m.group(1))

        m = N_SAMPLES_RE.search(line)
        if m and not result.n_samples_per_prompt:
            result.n_samples_per_prompt = int(m.group(1))

        m = MAX_GEN_LEN_RE.search(line)
        if m and not result.max_generate_length:
            result.max_generate_length = int(m.group(1))

        # Phase timings
        m = PHASE_RE.search(line)
        if m:
            phase_name = m.group(1)
            phase_time = float(m.group(2))

            if phase_name == "step":
                step_counter += 1
                current_step.step = step_counter
                current_step.total_time = phase_time
                # Assign accumulated rewards/loss
                if last_reward_pass is not None:
                    current_step.reward_pass_at_k = last_reward_pass
                if last_reward_raw is not None:
                    current_step.reward_raw = last_reward_raw
                if last_final_reward is not None:
                    current_step.final_reward = last_final_reward
                if last_response_length is not None:
                    current_step.response_length = last_response_length
                current_step.final_loss = last_loss_metrics.get("final_loss")
                current_step.policy_loss = last_loss_metrics.get("policy_loss")
                current_step.policy_kl = last_loss_metrics.get("policy_kl")
                current_step.entropy = last_loss_metrics.get("entropy")
                current_step.grad_norm = last_loss_metrics.get("grad_norm")
                # Store accumulated phases
                for pn, pt in phase_accumulator.items():
                    if pn == "generate" or pn == "wait_for_generation_buffer":
                        current_step.generation_time += pt
                    elif pn == "fwd_logprobs_values_reward":
                        current_step.fwd_logprobs_time = pt
                    elif pn == "compute_advantages_and_returns":
                        current_step.compute_advantages_time = pt
                    elif pn == "policy_train":
                        current_step.policy_train_time = pt
                    elif pn == "sync_weights":
                        current_step.sync_weights_time = pt
                    elif pn == "convert_to_training_input":
                        current_step.convert_input_time = pt
                    else:
                        current_step.other_phases[pn] = pt
                result.steps.append(current_step)
                current_step = StepMetrics()
                phase_accumulator = {}
                last_reward_pass = None
                last_reward_raw = None
                last_final_reward = None
                last_response_length = None
                last_loss_metrics = {}
            elif phase_name == "init_weight_sync_state":
                result.init_weight_sync_time = phase_time
            else:
                # Accumulate for current step
                phase_accumulator[phase_name] = (
                    phase_accumulator.get(phase_name, 0) + phase_time
                )

        # vLLM throughput
        m = VLLM_RE.search(line)
        if m:
            result.vllm_samples.append(
                VLLMSample(
                    timestamp=ts,
                    prompt_throughput=float(m.group(1)),
                    gen_throughput=float(m.group(2)),
                    running_reqs=int(m.group(3)),
                    waiting_reqs=int(m.group(4)),
                    kv_cache_pct=float(m.group(5)),
                    prefix_cache_pct=float(m.group(6)),
                )
            )

        # Rewards
        m = REWARD_RE.search(line)
        if m:
            last_reward_pass = float(m.group(1))
            last_reward_raw = float(m.group(2))

        m = FINAL_REWARD_RE.search(line)
        if m:
            last_final_reward = float(m.group(1))
            last_response_length = float(m.group(2))

        # Loss metrics
        m = LOSS_RE.search(line)
        if m:
            last_loss_metrics["final_loss"] = float(m.group(1))
        m = POLICY_LOSS_RE.search(line)
        if m:
            last_loss_metrics["policy_loss"] = float(m.group(1))
        m = POLICY_KL_RE.search(line)
        if m:
            last_loss_metrics["policy_kl"] = float(m.group(1))
        m = ENTROPY_RE.search(line)
        if m:
            last_loss_metrics["entropy"] = float(m.group(1))
        m = GRAD_NORM_RE.search(line)
        if m:
            last_loss_metrics["grad_norm"] = float(m.group(1))

        # Training progress (fallback for step count)
        m = TRAIN_PROGRESS_RE.search(line)
        if m:
            completed = int(m.group(2))
            total = int(m.group(3))
            if total > 0 and not result.total_steps:
                result.total_steps = total

        # Errors
        if OOM_RE.search(line):
            result.oom_errors.append((i, line.strip()[:200]))

        if CANCEL_RE.search(line):
            result.cancelled = True

        if ERROR_RE.search(line) and not CANCEL_RE.search(line):
            # Avoid duplicating OOM lines and model-generated text
            if not OOM_RE.search(line) and _is_real_error(line):
                result.error_lines.append((i, line.strip()[:200]))

        # Checkpoints
        m = CHECKPOINT_RE.search(line)
        if m:
            result.checkpoints.append(m.group(1))

    result.completed_steps = len(result.steps)

    # If no step finished but we have progress bar info, use it
    if not result.completed_steps and step_counter == 0:
        # Try to get from last progress bar match
        for raw_line in reversed(lines):
            line = strip_ansi(raw_line)
            m = TRAIN_PROGRESS_RE.search(line)
            if m:
                result.completed_steps = int(m.group(2))
                break

    return result


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m {s:.0f}s"
    else:
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{int(h)}h {int(m)}m {s:.0f}s"


def fmt_float(val: float | None, decimals: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}"


def pct_of(part: float, whole: float) -> str:
    if whole <= 0:
        return ""
    return f"({part / whole * 100:.0f}%)"


def generate_report(result: LogAnalysis) -> str:
    lines = []

    def ln(s=""):
        lines.append(s)

    # Header
    ln(f"# Training Throughput Report")
    ln()
    ln(f"**Log file**: `{Path(result.log_file).name}`")
    if result.run_name:
        ln(f"**Run name**: `{result.run_name}`")
    if result.model_name:
        ln(f"**Model**: `{result.model_name}`")

    # Duration
    if result.first_timestamp and result.last_timestamp:
        wall = (result.last_timestamp - result.first_timestamp).total_seconds()
        ln(
            f"**Wall time**: {result.first_timestamp.strftime('%Y-%m-%d %H:%M:%S')} - "
            f"{result.last_timestamp.strftime('%H:%M:%S')} ({fmt_duration(wall)})"
        )

    # Infra
    world_size = (result.num_nodes * result.gpus_per_node) if result.num_nodes and result.gpus_per_node else 0
    infra_parts = []
    if result.num_nodes:
        infra_parts.append(f"{result.num_nodes} nodes")
    if world_size:
        infra_parts.append(f"{world_size} GPUs ({result.gpus_per_node}/node)")
    if result.num_engines:
        infra_parts.append(f"{result.num_engines} vLLM engines")
    if infra_parts:
        ln(f"**Infrastructure**: {', '.join(infra_parts)}")
    if world_size:
        ln(f"**World size**: {world_size}")

    # Status
    ln()
    status_icon = "COMPLETED" if not result.cancelled and not result.oom_errors else "FAILED"
    if result.cancelled:
        status_icon += " (CANCELLED - TIME LIMIT)"
    if result.oom_errors:
        status_icon += " (OOM)"
    ln(f"**Status**: {status_icon}")

    total_steps = result.total_steps or "?"
    ln(f"**Training progress**: {result.completed_steps}/{total_steps} steps completed")

    if result.checkpoints:
        ln(f"**Checkpoints saved**: {len(set(result.checkpoints))}")

    # ─────────────────────────────────────────────
    # Step Timings
    # ─────────────────────────────────────────────
    if result.steps:
        ln()
        ln("## Step Timings")
        ln()

        # Summary stats
        step_times = [s.total_time for s in result.steps]
        gen_times = [s.generation_time for s in result.steps if s.generation_time > 0]
        train_times = [s.policy_train_time for s in result.steps if s.policy_train_time > 0]
        sync_times = [s.sync_weights_time for s in result.steps if s.sync_weights_time > 0]

        ln("### Summary")
        ln()
        ln(f"| Metric | Min | Mean | Max | Total |")
        ln(f"|---|---|---|---|---|")
        if step_times:
            ln(
                f"| Step time | {fmt_duration(min(step_times))} | "
                f"{fmt_duration(sum(step_times) / len(step_times))} | "
                f"{fmt_duration(max(step_times))} | "
                f"{fmt_duration(sum(step_times))} |"
            )
        if gen_times:
            ln(
                f"| Generation | {fmt_duration(min(gen_times))} | "
                f"{fmt_duration(sum(gen_times) / len(gen_times))} | "
                f"{fmt_duration(max(gen_times))} | "
                f"{fmt_duration(sum(gen_times))} |"
            )
        if train_times:
            ln(
                f"| Policy train | {fmt_duration(min(train_times))} | "
                f"{fmt_duration(sum(train_times) / len(train_times))} | "
                f"{fmt_duration(max(train_times))} | "
                f"{fmt_duration(sum(train_times))} |"
            )
        if sync_times:
            ln(
                f"| Weight sync | {fmt_duration(min(sync_times))} | "
                f"{fmt_duration(sum(sync_times) / len(sync_times))} | "
                f"{fmt_duration(max(sync_times))} | "
                f"{fmt_duration(sum(sync_times))} |"
            )

        # Effective throughput
        if step_times:
            ln()
            ln("### Effective Throughput")
            ln()

            avg_step = sum(step_times) / len(step_times)
            total_time = sum(step_times)
            n_steps = len(step_times)
            batch_size = result.train_batch_size or 0
            n_samples = result.n_samples_per_prompt or 1
            samples_per_step = batch_size * n_samples if batch_size else 0

            # Collect per-step response lengths for token throughput
            resp_lengths = [
                s.response_length for s in result.steps if s.response_length is not None
            ]
            avg_resp_len = sum(resp_lengths) / len(resp_lengths) if resp_lengths else 0

            ln(f"| Metric | Value |")
            ln(f"|---|---|")
            ln(f"| Avg step time | {fmt_duration(avg_step)} |")

            if batch_size:
                ln(f"| Batch size | {batch_size} prompts |")
            if n_samples > 1:
                ln(f"| Samples per prompt | {n_samples} |")
            samples_per_sec = 0.0
            tokens_per_sec = 0.0
            train_tok_s = 0.0

            if samples_per_step:
                ln(f"| Samples per step | {samples_per_step} |")
                samples_per_sec = samples_per_step / avg_step
                ln(f"| **Samples/s** | **{samples_per_sec:.2f}** |")

            if samples_per_step and avg_resp_len:
                tokens_per_step = samples_per_step * avg_resp_len
                tokens_per_sec = tokens_per_step / avg_step
                ln(f"| Avg response length | {avg_resp_len:.0f} tokens |")
                ln(f"| Tokens generated per step | {tokens_per_step:,.0f} |")
                ln(f"| **Generation tokens/s** | **{tokens_per_sec:,.0f}** |")

            # Training tokens/s: tokens that flow through the policy training forward+backward
            if train_times and avg_resp_len:
                avg_train = sum(train_times) / len(train_times)
                if avg_train > 0:
                    train_tokens_per_step = samples_per_step * avg_resp_len if samples_per_step else 0
                    if train_tokens_per_step:
                        train_tok_s = train_tokens_per_step / avg_train
                        ln(f"| **Training tokens/s** (policy only) | **{train_tok_s:,.0f}** |")

            # Per-GPU throughput (for scaling estimates)
            if world_size and (samples_per_sec or tokens_per_sec):
                ln()
                ln("### Per-GPU Throughput (for scaling estimates)")
                ln()
                ln(f"| Metric | Total | Per GPU ({world_size} GPUs) |")
                ln(f"|---|---|---|")
                if samples_per_sec:
                    ln(f"| Samples/s | {samples_per_sec:.2f} | {samples_per_sec / world_size:.3f} |")
                if tokens_per_sec:
                    ln(f"| Generation tokens/s | {tokens_per_sec:,.0f} | {tokens_per_sec / world_size:,.0f} |")
                if train_tok_s:
                    ln(f"| Training tokens/s | {train_tok_s:,.0f} | {train_tok_s / world_size:,.0f} |")

        # Per-step detail table
        ln()
        ln("### Per-Step Detail")
        ln()

        has_generation = any(s.generation_time > 0 for s in result.steps)
        has_fwd = any(s.fwd_logprobs_time > 0 for s in result.steps)
        has_sync = any(s.sync_weights_time > 0 for s in result.steps)

        header = "| Step | Total |"
        separator = "|---|---|"
        if has_generation:
            header += " Generation |"
            separator += "---|"
        if has_fwd:
            header += " Fwd LogProbs |"
            separator += "---|"
        header += " Policy Train |"
        separator += "---|"
        if has_sync:
            header += " Sync Weights |"
            separator += "---|"

        ln(header)
        ln(separator)

        for s in result.steps:
            row = f"| {s.step} | {fmt_duration(s.total_time)} |"
            if has_generation:
                gt = fmt_duration(s.generation_time) if s.generation_time > 0 else "-"
                row += f" {gt} {pct_of(s.generation_time, s.total_time)} |"
            if has_fwd:
                ft = (
                    fmt_duration(s.fwd_logprobs_time)
                    if s.fwd_logprobs_time > 0
                    else "-"
                )
                row += f" {ft} |"
            pt = (
                fmt_duration(s.policy_train_time)
                if s.policy_train_time > 0
                else "-"
            )
            row += f" {pt} |"
            if has_sync:
                st = (
                    fmt_duration(s.sync_weights_time)
                    if s.sync_weights_time > 0
                    else "-"
                )
                row += f" {st} |"
            ln(row)

    # ─────────────────────────────────────────────
    # Reward & Loss Metrics
    # ─────────────────────────────────────────────
    steps_with_rewards = [s for s in result.steps if s.final_reward is not None or s.reward_raw is not None]
    if steps_with_rewards:
        ln()
        ln("## Reward & Loss Metrics")
        ln()

        has_pass = any(s.reward_pass_at_k is not None for s in steps_with_rewards)
        has_raw = any(s.reward_raw is not None for s in steps_with_rewards)
        has_final = any(s.final_reward is not None for s in steps_with_rewards)
        has_resp = any(s.response_length is not None for s in steps_with_rewards)
        has_loss = any(s.final_loss is not None for s in steps_with_rewards)
        has_kl = any(s.policy_kl is not None for s in steps_with_rewards)

        header = "| Step |"
        sep = "|---|"
        if has_pass:
            header += " pass@k |"
            sep += "---|"
        if has_raw:
            header += " avg_raw_reward |"
            sep += "---|"
        if has_final:
            header += " avg_final_reward |"
            sep += "---|"
        if has_resp:
            header += " avg_resp_len |"
            sep += "---|"
        if has_loss:
            header += " final_loss |"
            sep += "---|"
        if has_kl:
            header += " policy_kl |"
            sep += "---|"

        ln(header)
        ln(sep)

        for s in steps_with_rewards:
            row = f"| {s.step} |"
            if has_pass:
                row += f" {fmt_float(s.reward_pass_at_k)} |"
            if has_raw:
                row += f" {fmt_float(s.reward_raw)} |"
            if has_final:
                row += f" {fmt_float(s.final_reward)} |"
            if has_resp:
                row += f" {fmt_float(s.response_length, 1)} |"
            if has_loss:
                row += f" {fmt_float(s.final_loss, 6)} |"
            if has_kl:
                row += f" {fmt_float(s.policy_kl, 6)} |"
            ln(row)

    # ─────────────────────────────────────────────
    # vLLM Inference Throughput
    # ─────────────────────────────────────────────
    if result.vllm_samples:
        ln()
        ln("## vLLM Inference Throughput")
        ln()

        prompt_tputs = [s.prompt_throughput for s in result.vllm_samples]
        gen_tputs = [s.gen_throughput for s in result.vllm_samples]
        kv_usages = [s.kv_cache_pct for s in result.vllm_samples]
        prefix_rates = [s.prefix_cache_pct for s in result.vllm_samples]

        # Filter out zero-throughput idle samples for meaningful stats
        active_prompt = [t for t in prompt_tputs if t > 0]
        active_gen = [t for t in gen_tputs if t > 0]

        ln(f"Total samples: {len(result.vllm_samples)}")
        ln()
        ln(f"| Metric | Min | Mean | Median | Max |")
        ln(f"|---|---|---|---|---|")

        if active_prompt:
            sorted_p = sorted(active_prompt)
            median_p = sorted_p[len(sorted_p) // 2]
            ln(
                f"| Prompt throughput (tok/s) | {min(active_prompt):.1f} | "
                f"{sum(active_prompt) / len(active_prompt):.1f} | "
                f"{median_p:.1f} | {max(active_prompt):.1f} |"
            )

        if active_gen:
            sorted_g = sorted(active_gen)
            median_g = sorted_g[len(sorted_g) // 2]
            ln(
                f"| Generation throughput (tok/s) | {min(active_gen):.1f} | "
                f"{sum(active_gen) / len(active_gen):.1f} | "
                f"{median_g:.1f} | {max(active_gen):.1f} |"
            )

        if kv_usages:
            ln(
                f"| GPU KV cache usage (%) | {min(kv_usages):.1f} | "
                f"{sum(kv_usages) / len(kv_usages):.1f} | "
                f"{sorted(kv_usages)[len(kv_usages) // 2]:.1f} | {max(kv_usages):.1f} |"
            )

        if prefix_rates:
            ln(
                f"| Prefix cache hit rate (%) | {min(prefix_rates):.1f} | "
                f"{sum(prefix_rates) / len(prefix_rates):.1f} | "
                f"{sorted(prefix_rates)[len(prefix_rates) // 2]:.1f} | {max(prefix_rates):.1f} |"
            )

    # ─────────────────────────────────────────────
    # Bottleneck Analysis
    # ─────────────────────────────────────────────
    if result.steps:
        ln()
        ln("## Bottleneck Analysis")
        ln()

        total_step_time = sum(s.total_time for s in result.steps)
        total_gen = sum(s.generation_time for s in result.steps)
        total_train = sum(s.policy_train_time for s in result.steps)
        total_fwd = sum(s.fwd_logprobs_time for s in result.steps)
        total_sync = sum(s.sync_weights_time for s in result.steps)
        total_convert = sum(s.convert_input_time for s in result.steps)
        total_adv = sum(s.compute_advantages_time for s in result.steps)
        total_other = total_step_time - total_gen - total_train - total_fwd - total_sync - total_convert - total_adv

        categories = [
            ("Generation / rollout", total_gen),
            ("Policy training", total_train),
            ("Fwd logprobs / values", total_fwd),
            ("Weight sync", total_sync),
            ("Convert input", total_convert),
            ("Compute advantages", total_adv),
            ("Other / overhead", total_other),
        ]
        # Sort by time descending
        categories.sort(key=lambda x: x[1], reverse=True)

        ln(f"Time distribution across {result.completed_steps} steps ({fmt_duration(total_step_time)} total):")
        ln()
        ln(f"| Phase | Time | % of Total |")
        ln(f"|---|---|---|")
        for name, t in categories:
            if t > 0:
                pct = t / total_step_time * 100 if total_step_time > 0 else 0
                bar = "#" * int(pct / 2)
                ln(f"| {name} | {fmt_duration(t)} | {pct:.1f}% {bar} |")

        # Init overhead
        if result.init_weight_sync_time:
            ln()
            ln(f"**One-time init overhead**: `init_weight_sync_state` = {fmt_duration(result.init_weight_sync_time)}")

    # ─────────────────────────────────────────────
    # Issues
    # ─────────────────────────────────────────────
    has_issues = result.oom_errors or result.cancelled or result.error_lines
    if has_issues:
        ln()
        ln("## Issues Detected")
        ln()

        if result.oom_errors:
            ln(f"### CUDA OOM Errors ({len(result.oom_errors)})")
            ln()
            for lineno, text in result.oom_errors[:5]:
                ln(f"- Line {lineno}: `{text[:150]}`")
            ln()

        if result.cancelled:
            ln("### Job Cancelled")
            ln()
            ln("Job was **CANCELLED DUE TO TIME LIMIT** by SLURM.")
            ln()

        if result.error_lines:
            # Deduplicate similar errors
            seen = set()
            unique_errors = []
            for lineno, text in result.error_lines:
                # Normalize for dedup
                key = re.sub(r"\d+", "N", text)[:80]
                if key not in seen:
                    seen.add(key)
                    unique_errors.append((lineno, text))

            if unique_errors:
                ln(f"### Other Errors ({len(unique_errors)} unique)")
                ln()
                for lineno, text in unique_errors[:10]:
                    ln(f"- Line {lineno}: `{text[:150]}`")
                if len(unique_errors) > 10:
                    ln(f"- ... and {len(unique_errors) - 10} more")
                ln()

    return "\n".join(lines)


def generate_json(result: LogAnalysis) -> dict:
    wall_time = None
    if result.first_timestamp and result.last_timestamp:
        wall_time = (result.last_timestamp - result.first_timestamp).total_seconds()

    step_data = []
    for s in result.steps:
        step_data.append({
            "step": s.step,
            "total_time_s": s.total_time,
            "generation_time_s": s.generation_time,
            "policy_train_time_s": s.policy_train_time,
            "fwd_logprobs_time_s": s.fwd_logprobs_time,
            "sync_weights_time_s": s.sync_weights_time,
            "reward_pass_at_k": s.reward_pass_at_k,
            "reward_raw": s.reward_raw,
            "final_reward": s.final_reward,
            "response_length": s.response_length,
            "final_loss": s.final_loss,
            "policy_loss": s.policy_loss,
            "policy_kl": s.policy_kl,
        })

    vllm_data = {}
    if result.vllm_samples:
        active_prompt = [s.prompt_throughput for s in result.vllm_samples if s.prompt_throughput > 0]
        active_gen = [s.gen_throughput for s in result.vllm_samples if s.gen_throughput > 0]
        vllm_data = {
            "num_samples": len(result.vllm_samples),
            "prompt_throughput_mean": sum(active_prompt) / len(active_prompt) if active_prompt else 0,
            "prompt_throughput_max": max(active_prompt) if active_prompt else 0,
            "gen_throughput_mean": sum(active_gen) / len(active_gen) if active_gen else 0,
            "gen_throughput_max": max(active_gen) if active_gen else 0,
        }

    # Compute effective throughput metrics
    world_size = (result.num_nodes * result.gpus_per_node) if result.num_nodes and result.gpus_per_node else 0
    throughput_data = {}
    if result.steps:
        step_times = [s.total_time for s in result.steps]
        avg_step = sum(step_times) / len(step_times)
        batch_size = result.train_batch_size or 0
        n_samples = result.n_samples_per_prompt or 1
        samples_per_step = batch_size * n_samples if batch_size else 0
        resp_lengths = [s.response_length for s in result.steps if s.response_length is not None]
        avg_resp_len = sum(resp_lengths) / len(resp_lengths) if resp_lengths else 0
        train_times = [s.policy_train_time for s in result.steps if s.policy_train_time > 0]
        avg_train = sum(train_times) / len(train_times) if train_times else 0

        throughput_data["avg_step_time_s"] = avg_step
        throughput_data["batch_size"] = batch_size
        throughput_data["n_samples_per_prompt"] = n_samples
        throughput_data["samples_per_step"] = samples_per_step

        if samples_per_step and avg_step > 0:
            throughput_data["samples_per_s"] = samples_per_step / avg_step
        if samples_per_step and avg_resp_len and avg_step > 0:
            throughput_data["avg_response_length"] = avg_resp_len
            throughput_data["generation_tokens_per_s"] = (samples_per_step * avg_resp_len) / avg_step
        if samples_per_step and avg_resp_len and avg_train > 0:
            throughput_data["training_tokens_per_s"] = (samples_per_step * avg_resp_len) / avg_train

        if world_size:
            per_gpu = {}
            if "samples_per_s" in throughput_data:
                per_gpu["samples_per_s"] = throughput_data["samples_per_s"] / world_size
            if "generation_tokens_per_s" in throughput_data:
                per_gpu["generation_tokens_per_s"] = throughput_data["generation_tokens_per_s"] / world_size
            if "training_tokens_per_s" in throughput_data:
                per_gpu["training_tokens_per_s"] = throughput_data["training_tokens_per_s"] / world_size
            throughput_data["per_gpu"] = per_gpu

    num_nodes =result.num_nodes + result.num_engines // result.gpus_per_node if result.num_nodes and result.gpus_per_node and result.num_engines else result.num_nodes

    return {
        "log_file": result.log_file,
        "run_name": result.run_name,
        "model_name": result.model_name,
        "wall_time_s": wall_time,
        "num_nodes": num_nodes,
        "gpus_per_node": result.gpus_per_node,
        "world_size": world_size,
        "num_engines": result.num_engines,
        "total_steps": result.total_steps,
        "completed_steps": result.completed_steps,
        "cancelled": result.cancelled,
        "oom_errors": len(result.oom_errors),
        "init_weight_sync_time_s": result.init_weight_sync_time,
        "throughput": throughput_data,
        "steps": step_data,
        "vllm_throughput": vllm_data,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze SkyRL training logs and report throughput metrics."
    )
    parser.add_argument("log_file", help="Path to the training log file")
    parser.add_argument(
        "--json", action="store_true", help="Output as JSON instead of markdown"
    )
    args = parser.parse_args()

    if not Path(args.log_file).exists():
        print(f"Error: File not found: {args.log_file}", file=sys.stderr)
        sys.exit(1)

    result = analyze_log(args.log_file)

    if args.json:
        print(json.dumps(generate_json(result), indent=2, default=str))
    else:
        print(generate_report(result))


if __name__ == "__main__":
    main()
