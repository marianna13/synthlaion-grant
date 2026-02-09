from vllm import LLM
import argparse
import pandas as pd
from datasets import load_dataset

def main():


    data_file = "/p/scratch/synthlaion/dc-agent-shared/hf_hub/datasets/laion___openthoughts-4-code-qwen3-32b-7k-annotated-sharegpt/default/0.0.0/f353c17af6491d24e6a80b43651da142b98d538e"
    dataset = load_dataset(data_file, split="train")

    model = "/p/data1/mmlaion/shared/models/Qwen/Qwen3-32B"
    instruction_key = "instruction_seed"
    print(dataset[0].keys())
    # model_name = "Qwen/Qwen2-7B-Instruct"
    # llm = LLM(model=model_name, tensor_parallel_size=1)
    
    # prompt = "What is the capital of France?"
    # response = llm.generate(prompt, max_new_tokens=50)
    # print(response)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run vLLM inference")
    args = parser.parse_args()
    main()