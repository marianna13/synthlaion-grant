"""vLLM throughput benchmark for multi-node scaling analysis.

Measures tokens/sec, requests/sec, and latency across configurable
batch sizes and generation lengths. Saves structured results to JSON.
"""

import argparse
import json
import time
import os
import statistics
from pathlib import Path
import ray

from vllm import LLM, SamplingParams


@ray.remote(num_gpus=1)
class InferenceActor:
    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int,
        pipeline_parallel_size: int,
        gpu_memory_utilization: float,
        dtype: str,
        trust_remote_code: bool,
        max_generate_length: int,
    ):

        buffer = 4096  # Buffer for prompt tokens to avoid truncation
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            enforce_eager=False,
            max_model_len= max_generate_length + buffer,  # Add buffer for prompt tokens
        )

    def generate(self, prompts: list[str], sampling_params: SamplingParams):
        return self.llm.generate(prompts, sampling_params)  


def generate_prompts(num_prompts: int, prompt_length: str) -> list[str]:
    """Generate synthetic prompts of varying complexity."""
    short_prompts = [
        "Explain the theory of relativity in simple terms.",
        "Write a Python function to compute the Fibonacci sequence.",
        "What are the main causes of climate change?",
        "Describe the process of photosynthesis step by step.",
        "Explain how a neural network learns from data.",
        "What is the difference between TCP and UDP?",
        "Summarize the plot of Romeo and Juliet.",
        "How does a compiler translate source code to machine code?",
    ]
    medium_prompts = [
        (
            "You are a math tutor. Solve the following problem step by step, "
            "showing all your work:\n\nA train leaves station A at 9:00 AM traveling "
            "at 60 mph. Another train leaves station B at 10:00 AM traveling at 80 mph "
            "toward station A. If the stations are 280 miles apart, at what time do "
            "the trains meet? What is the distance from station A?"
        ),
        (
            "Write a detailed technical explanation of how distributed computing "
            "frameworks like Ray handle task scheduling, fault tolerance, and resource "
            "management across a cluster of machines. Include examples of common "
            "patterns and best practices."
        ),
        (
            "Explain the transformer architecture used in large language models. "
            "Cover the attention mechanism, positional encoding, layer normalization, "
            "feed-forward networks, and how these components work together. Discuss "
            "the differences between encoder-only, decoder-only, and encoder-decoder "
            "architectures."
        ),
        (
            "Design a RESTful API for a task management system. Include endpoints "
            "for creating, reading, updating, and deleting tasks. Describe the data "
            "model, authentication strategy, error handling, pagination, and rate "
            "limiting. Provide example request and response payloads."
        ),
    ]
    long_prompts = [
            "You are an AI assistant tasked with solving command-line tasks in a Linux environment. You will be given a task description and the output from previously executed commands. Your goal is to solve the task by providing batches of shell commands.\n\nFormat your response as JSON with the following structure:\n\n{\n \"analysis\": \"Analyze the current state based on the terminal output provided. What do you see? What has been accomplished? What still needs to be done?\",\n \"plan\": \"Describe your plan for the next steps. What commands will you run and why? Be specific about what you expect each command to accomplish.\",\n \"commands\": [\n {\n \"keystrokes\": \"ls -la\\n\",\n \"duration\": 0.1\n },\n {\n \"keystrokes\": \"cd project\\n\",\n \"duration\": 0.1\n }\n ],\n \"task_complete\": true\n}\n\nRequired fields:\n- \"analysis\": Your analysis of the current situation\n- \"plan\": Your plan for the next steps\n- \"commands\": Array of command objects to execute\n\nOptional fields:\n- \"task_complete\": Boolean indicating if the task is complete (defaults to false if not present)\n\nCommand object structure:\n- \"keystrokes\": String containing the exact keystrokes to send to the terminal (required)\n- \"duration\": Number of seconds to wait for the command to complete before the next command will be executed (defaults to 1.0 if not present)\n\nIMPORTANT: The text inside \"keystrokes\" will be used completely verbatim as keystrokes. Write commands exactly as you want them sent to the terminal:\n- Most bash commands should end with a newline (\\n) to cause them to execute\n- For special key sequences, use tmux-style escape sequences:\n - C-c for Ctrl+C\n - C-d for Ctrl+D\n\nThe \"duration\" attribute specifies the number of seconds to wait for the command to complete (default: 1.0) before the next command will be executed. On immediate tasks (e.g., cd, ls, echo, cat) set a duration of 0.1 seconds. On commands (e.g., gcc, find, rustc) set a duration of 1.0 seconds. On slow commands (e.g., make, python3 [long running script], wget [file]) set an appropriate duration as you determine necessary.\n\nIt is better to set a smaller duration than a longer duration. It is always possible to wait again if the prior output has not finished, by running {\"keystrokes\": \"\", \"duration\": 10.0} on subsequent requests to wait longer. Never wait longer than 60 seconds; prefer to poll to see intermediate result status.\n\nImportant notes:\n- Each command's keystrokes are sent exactly as written to the terminal\n- Do not include extra whitespace before or after the keystrokes unless it's part of the intended command\n- Extra text before or after the JSON will generate warnings but be tolerated\n- The JSON must be valid - use proper escaping for quotes and special characters within strings\n- Commands array can be empty if you want to wait without taking action\n\nTask Description:\n# Terminal Automation Request\n\n**TERMINAL ENVIRONMENT**: Ubuntu 24.04 with bash, git, curl, wget, Python 3.10, pip, coreutils, and build-essential.\n\n## Goal\nSearch for regular files (case-insensitive) with names matching 'fileName*.txt' under the current directory tree, excluding traversal into './ignored_directory', and capture both stdout and stderr into command_capture.txt\n\n## Requirements\n- Run the command block you create in a single shell session so that stdout and stderr are both captured.\n- The combined output must be written to `/output/command_capture.txt`.\n- Do not delete any helper files generated during execution; the verifier inspects them.\n- The workspace already contains pre-seeded fixtures copied to `/workspace`; run the command from that directory.\n\n\nAfter executing the command, confirm that `/output/command_capture.txt` exists and contains the captured output. Return a short confirmation summarising the exit status and file size.\n\n## Available Tools\n- bash / sh / coreutils\n- git, curl, wget\n- python3.10 and pip\n- build-essential (gcc, make)\n\n\nCurrent terminal state:\nCurrent Terminal Screen:\nroot@e7aef04b-ef99-461c-ab0d-b550f870c4f5:/workspace#\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
           "You are an AI assistant tasked with solving command-line tasks in a Linux environment. You will be given a task description and the output from previously executed commands. Your goal is to solve the task by providing batches of shell commands.\n\nFormat your response as JSON with the following structure:\n\n{\n \"analysis\": \"Analyze the current state based on the terminal output provided. What do you see? What has been accomplished? What still needs to be done?\",\n \"plan\": \"Describe your plan for the next steps. What commands will you run and why? Be specific about what you expect each command to accomplish.\",\n \"commands\": [\n {\n \"keystrokes\": \"ls -la\\n\",\n \"duration\": 0.1\n },\n {\n \"keystrokes\": \"cd project\\n\",\n \"duration\": 0.1\n }\n ],\n \"task_complete\": true\n}\n\nRequired fields:\n- \"analysis\": Your analysis of the current situation\n- \"plan\": Your plan for the next steps\n- \"commands\": Array of command objects to execute\n\nOptional fields:\n- \"task_complete\": Boolean indicating if the task is complete (defaults to false if not present)\n\nCommand object structure:\n- \"keystrokes\": String containing the exact keystrokes to send to the terminal (required)\n- \"duration\": Number of seconds to wait for the command to complete before the next command will be executed (defaults to 1.0 if not present)\n\nIMPORTANT: The text inside \"keystrokes\" will be used completely verbatim as keystrokes. Write commands exactly as you want them sent to the terminal:\n- Most bash commands should end with a newline (\\n) to cause them to execute\n- For special key sequences, use tmux-style escape sequences:\n - C-c for Ctrl+C\n - C-d for Ctrl+D\n\nThe \"duration\" attribute specifies the number of seconds to wait for the command to complete (default: 1.0) before the next command will be executed. On immediate tasks (e.g., cd, ls, echo, cat) set a duration of 0.1 seconds. On commands (e.g., gcc, find, rustc) set a duration of 1.0 seconds. On slow commands (e.g., make, python3 [long running script], wget [file]) set an appropriate duration as you determine necessary.\n\nIt is better to set a smaller duration than a longer duration. It is always possible to wait again if the prior output has not finished, by running {\"keystrokes\": \"\", \"duration\": 10.0} on subsequent requests to wait longer. Never wait longer than 60 seconds; prefer to poll to see intermediate result status.\n\nImportant notes:\n- Each command's keystrokes are sent exactly as written to the terminal\n- Do not include extra whitespace before or after the keystrokes unless it's part of the intended command\n- Extra text before or after the JSON will generate warnings but be tolerated\n- The JSON must be valid - use proper escaping for quotes and special characters within strings\n- Commands array can be empty if you want to wait without taking action\n\nTask Description:\n# Terminal Automation Request\n\n**TERMINAL ENVIRONMENT**: Ubuntu 24.04 with bash, git, curl, wget, Python 3.10, pip, coreutils, and build-essential.\n\n## Goal\nRecursively remove every file or directory named test (case-insensitive) within up to 3 levels under the current directory and capture the command output (stdout and stderr) into command_capture.txt.\n\n## Requirements\n- From `/workspace`, assemble any missing fixtures using standard shell utilities before running your command.\n- Execute the command(s) necessary to satisfy the goal in a single shell session so that both stdout and stderr are captured.\n- The combined output must be written to `/output/command_capture.txt`.\n- Do not delete any helper files generated during execution; the verifier inspects them.\n\nAfter completing the workflow, confirm that `/output/command_capture.txt` exists and contains the captured output. Return a short confirmation summarising the exit status and file size.\n\n## Available Tools\n- bash / sh / coreutils\n- git, curl, wget\n- python3.10 and pip\n- build-essential (gcc, make)\n\n\nCurrent terminal state:\nCurrent Terminal Screen:\nroot@75092bf9-d93e-4d52-92a7-dcf71ac2c9e4:/workspace#\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
    ]

    pool = {"short": short_prompts, "medium": medium_prompts, "long": long_prompts}
    selected = pool[prompt_length]
    prompts = []
    for i in range(num_prompts):
        prompts.append(selected[i % len(selected)])
    return prompts


def run_benchmark(
    llm: LLM,
    prompts: list[str],
    sampling_params: SamplingParams,
    num_warmup: int = 2,
) -> dict:
    """Run benchmark and return timing/throughput metrics."""
    # Warmup
    warmup_prompts = prompts[:min(num_warmup, len(prompts))]
    if warmup_prompts:
        print(f"  Warming up with {len(warmup_prompts)} requests...")
        llm.generate(warmup_prompts, sampling_params)

    # Timed run
    print(f"  Running benchmark with {len(prompts)} requests...")
    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    elapsed = time.perf_counter() - start

    # Collect per-request metrics
    total_prompt_tokens = 0
    total_generated_tokens = 0
    per_request_gen_tokens = []

    for output in outputs:
        prompt_tokens = len(output.prompt_token_ids)
        for completion in output.outputs:
            gen_tokens = len(completion.token_ids)
            total_prompt_tokens += prompt_tokens
            total_generated_tokens += gen_tokens
            per_request_gen_tokens.append(gen_tokens)

    total_tokens = total_prompt_tokens + total_generated_tokens

    metrics = {
        "num_requests": len(prompts),
        "total_time_sec": round(elapsed, 3),
        "total_prompt_tokens": total_prompt_tokens,
        "total_generated_tokens": total_generated_tokens,
        "total_tokens": total_tokens,
        "requests_per_sec": round(len(prompts) / elapsed, 2),
        "generated_tokens_per_sec": round(total_generated_tokens / elapsed, 2),
        "total_tokens_per_sec": round(total_tokens / elapsed, 2),
        "avg_generated_tokens_per_request": round(
            statistics.mean(per_request_gen_tokens), 1
        ),
        "median_generated_tokens_per_request": round(
            statistics.median(per_request_gen_tokens), 1
        ),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="vLLM throughput benchmark")
    parser.add_argument(
        "--model",
        type=str,
        default="/p/data1/mmlaion/shared/models/Qwen/Qwen3-32B",
        help="Path to model",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=4,
        help="Tensor parallel size (GPUs per model shard, typically GPUs per node)",
    )
    parser.add_argument(
        "--pipeline-parallel-size",
        type=int,
        default=1,
        help="Pipeline parallel size (number of nodes for one model instance)",
    )
    parser.add_argument(
        "--data-parallel-size",
        type=int,
        default=1,
        help="Data parallel size (number of nodes for one model instance)",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 4, 16, 64, 128],
        help="Batch sizes to benchmark",
    )
    parser.add_argument(
        "--max-generate-length",
        type=int,
        default=512,
        help="Max tokens to generate per request",
    )
    parser.add_argument(
        "--prompt-length",
        type=str,
        choices=["short", "medium", "long"],
        default="medium",
        help="Prompt length category",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="GPU memory utilization for vLLM",
    )
    parser.add_argument(
        "--num-warmup",
        type=int,
        default=2,
        help="Number of warmup requests",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmark_results",
        help="Directory to save results",
    )
    parser.add_argument(
        "--run-label",
        type=str,
        default="",
        help="Optional label for this run",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Data type (auto, float16, bfloat16)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code for model loading",
    )
    args = parser.parse_args()

    num_nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", 1))
    num_gpus_per_node = int(os.environ.get("SLURM_GPUS_ON_NODE", 4))
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    total_gpus = num_nodes * num_gpus_per_node

    print("=" * 60)
    print("vLLM Throughput Benchmark")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Nodes: {num_nodes}, GPUs/node: {num_gpus_per_node}, Total GPUs: {total_gpus}")
    print(f"TP: {args.tensor_parallel_size}, PP: {args.pipeline_parallel_size}, DP: {args.data_parallel_size}")
    print(f"Batch sizes: {args.batch_sizes}")
    print(f"Max generate length: {args.max_generate_length}")
    print(f"Prompt length: {args.prompt_length}")
    print(f"Job ID: {job_id}")
    print("=" * 60)

    # Initialize vLLM
    print("\nInitializing vLLM engine...")
    init_start = time.perf_counter()

    if args.data_parallel_size > 1:
        ray.init(address="auto")

        inference_actors = []
        for _ in range(args.data_parallel_size):
            actor = InferenceActor.options(
                num_gpus=args.tensor_parallel_size * args.pipeline_parallel_size
            ).remote(
                model_path=args.model,
                tensor_parallel_size=args.tensor_parallel_size,
                pipeline_parallel_size=args.pipeline_parallel_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                dtype=args.dtype,
                trust_remote_code=args.trust_remote_code,
                max_generate_length=args.max_generate_length,
            )
            inference_actors.append(actor)
        
        results = ray.get([actor.generate.remote(
            generate_prompts(args.batch_sizes[-1], args.prompt_length),
            SamplingParams(
                temperature=0.0,
                max_tokens=args.max_generate_length,
            )
        ) for actor in inference_actors])
        
        all_results = []
        for i, metrics in enumerate(results):
            result = {
                "batch_size": args.batch_sizes[-1],
                **metrics,
            }
            all_results.append(result)
            print(f"\nActor {i}:")
            print(f"  Time: {metrics['total_time_sec']}s")
            print(f"  Generated tokens/sec: {metrics['generated_tokens_per_sec']}")
            print(f"  Requests/sec: {metrics['requests_per_sec']}")

    else:

        prompt_buffer = 2048  # Buffer for prompt tokens to avoid truncation

        print(f"max model length (prompt + generation) set to {args.max_generate_length + prompt_buffer} tokens to accommodate long prompts")

        llm = LLM(
            model=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            pipeline_parallel_size=args.pipeline_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            enforce_eager=False,
            max_model_len=args.max_generate_length + prompt_buffer,  # Add buffer for prompt tokens
        )
        init_time = time.perf_counter() - init_start
        print(f"Engine initialized in {init_time:.1f}s")

        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=args.max_generate_length,
        )

        # Run benchmarks for each batch size
        all_results = []
        for batch_size in args.batch_sizes:
            print(f"\n--- Batch size: {batch_size} ---")
            prompts = generate_prompts(batch_size, args.prompt_length)
            metrics = run_benchmark(llm, prompts, sampling_params, args.num_warmup)

            result = {
                "batch_size": batch_size,
                **metrics,
            }
            all_results.append(result)

            print(f"  Time: {metrics['total_time_sec']}s")
            print(f"  Generated tokens/sec: {metrics['generated_tokens_per_sec']}")
            print(f"  Requests/sec: {metrics['requests_per_sec']}")

    # Build output
    output = {
        "config": {
            "model": args.model,
            "tensor_parallel_size": args.tensor_parallel_size,
            "pipeline_parallel_size": args.pipeline_parallel_size,
            "max_generate_length": args.max_generate_length,
            "prompt_length": args.prompt_length,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "dtype": args.dtype,
        },
        "environment": {
            "num_nodes": num_nodes,
            "num_gpus_per_node": num_gpus_per_node,
            "total_gpus": total_gpus,
            "slurm_job_id": job_id,
            "run_label": args.run_label,
        },
        "init_time_sec": round(init_time, 2),
        "results": all_results,
    }

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    label = args.run_label or f"{num_nodes}nodes"
    filename = f"benchmark_{label}_{job_id}.json"
    output_path = output_dir / filename
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Print summary table
    print("\n" + "=" * 80)
    print(f"{'Batch':>6} {'Time(s)':>8} {'GenTok/s':>10} {'TotTok/s':>10} {'Req/s':>8} {'AvgGen':>8}")
    print("-" * 80)
    for r in all_results:
        print(
            f"{r['batch_size']:>6} "
            f"{r['total_time_sec']:>8} "
            f"{r['generated_tokens_per_sec']:>10} "
            f"{r['total_tokens_per_sec']:>10} "
            f"{r['requests_per_sec']:>8} "
            f"{r['avg_generated_tokens_per_request']:>8}"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
