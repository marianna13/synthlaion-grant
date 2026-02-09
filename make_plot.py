import json
import pandas as pd
import matplotlib.pyplot as plt
import glob

def load_results(log_dir):
    log_files = glob.glob(f"{log_dir}/*.json")
    results = []
    for log_file in log_files:
        print(f"Processing log file: {log_file}")
        with open(log_file, 'r') as f:
            result = json.load(f)
            if "per_gpu" not in result.get("throughput", {}):
                print(f"Warning: 'per_gpu' key not found in throughput for {log_file}. Skipping.")
                continue
            throughput = result["throughput"]["per_gpu"]["samples_per_s"]
            num_nodes = result["num_nodes"]
            results.append({
                "log_file": log_file,
                "throughput": throughput,
                "num_nodes": num_nodes,
                "samples_per_s": result["throughput"]["samples_per_s"]
            })
    return pd.DataFrame(results)

def plot_throughput(df):
    plt.figure(figsize=(10, 6))
    plt.plot(df["num_nodes"], df["efficiency"], marker='o')
    plt.title("Throughput vs Number of Nodes")
    plt.xlabel("Number of Nodes")
    plt.ylabel("Throughput (samples/s per GPU)")
    plt.grid()
    print("Saving plot to throughput_plot.pdf")
    plt.savefig("throughput_plot.pdf", bbox_inches='tight')

def plot_efficiency(df):
    plt.figure(figsize=(10, 6))
    plt.plot(df["num_nodes"], df["efficiency"], marker='o')
    plt.title("Efficiency vs Number of Nodes")
    plt.xlabel("Number of Nodes")
    plt.ylabel("Efficiency")
    plt.grid()
    print("Saving plot to efficiency_plot.pdf")
    plt.savefig("efficiency_plot.pdf", bbox_inches='tight')

def plot_speedup(df):
    plt.figure(figsize=(10, 6))
    plt.plot(df["num_nodes"], df["speedup"], marker='o')
    plt.plot(df["num_nodes"], df["ideal_speedup"], marker='o', linestyle='--', label='Ideal Speedup')
    plt.title("Speedup vs Number of Nodes (Qwen3-8b Async RL)")
    plt.xlabel("Number of Nodes")
    plt.ylabel("Speedup")
    plt.grid()
    plt.legend()
    print("Saving plot to speedup_plot.pdf")
    plt.savefig("speedup_plot.pdf", bbox_inches='tight')

def make_latex_table(df):
    table = df[["num_nodes", "throughput", "samples_per_s", "efficiency", "speedup"]]
    table.columns = ["Number of Nodes", "Throughput (samples/s/node)", "Throughput (samples/s)", "Efficiency", "Speedup"]
    table_path = "rl_table.tex"
    print(f"Saving LaTeX table to {table_path}")
    table.to_latex(table_path, index=False, float_format="%.2f")


def compute_requirements_for_run(num_samples, num_nodes, df):
    row = df[df["num_nodes"] == num_nodes]
    if row.empty:
        print(f"No data for {num_nodes} nodes.")
        return None
    samples_per_s = row["samples_per_s"].iloc[0] / num_nodes /4  # Get per-gpu throughput
    time_seconds = num_samples / samples_per_s
    gpu_hours = (time_seconds / 3600) * num_nodes * 4  # Assuming 4 GPUs per node
    print(f"Estimated time for {num_samples} samples on {num_nodes} nodes: {time_seconds:.2f} seconds ({gpu_hours:.2f} GPU hours)")
    return time_seconds, gpu_hours

if __name__ == "__main__":
    log_dir = "/p/project1/laionize/marianna/dc_agent/synthlaion-grant/data"
    df = load_results(log_dir)
    df = df.groupby("num_nodes")[["throughput", "samples_per_s"]].max().reset_index()  # Average throughput for each number of nodes
    print(df)

    min_nodes = 4
    # efficiency = throughput relative to single-node performance
    df["efficiency"] = df["throughput"] / df["throughput"][df["num_nodes"] == min_nodes].iloc[0]
    df["speedup"] = df["samples_per_s"] / df["samples_per_s"][df["num_nodes"] == min_nodes].iloc[0]
    print(df["speedup"])
    df["ideal_speedup"] = df["num_nodes"] / min_nodes
    df = df[df["num_nodes"] >= min_nodes]  # Filter to max 24 nodes
    plot_throughput(df)
    plot_efficiency(df)
    plot_speedup(df)
    make_latex_table(df)

    # Example usage of compute_requirements_for_run
    num_samples = 1000000  # Example number of samples
    num_nodes = 4  # Example number of nodes
    compute_requirements_for_run(num_samples, num_nodes, df)