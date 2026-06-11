import argparse
import csv
import json
import re
from pathlib import Path

import torch
from modelscope import snapshot_download
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


SOLUTION2_INSTRUCTION = (
    "\u8fd9\u662f\u5c0f\u5b66\u6570\u5b661-6\u5e74\u7ea7\u7684\u6821\u5185\u9898\u76ee\u3002"
    "\u8bf7\u7ed9\u51fa\u4e00\u53e5\u7b80\u8981\u89e3\u9898\u6b65\u9aa4\uff0c"
    "\u5e76\u4e25\u683c\u5305\u542b"
    "\u201c\u6700\u7ec8\u7b54\u6848\uff1a<\u6570\u5b57>\u201d\uff0c"
    "\u4e0d\u8981\u5e26\u5355\u4f4d\u3002"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", default="test.json")
    parser.add_argument("--output-file", default="submit.csv")
    parser.add_argument("--checkpoint-dir", default="./output/Qwen")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def find_latest_checkpoint(output_dir):
    checkpoints = []
    for path in Path(output_dir).glob("checkpoint-*"):
        if path.is_dir():
            try:
                step = int(path.name.rsplit("-", 1)[1])
            except ValueError:
                continue
            checkpoints.append((step, path))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint-* directory found in {output_dir}")
    return str(max(checkpoints)[1])


def extract_final_answer(response):
    final_patterns = [
        r"\u6700\u7ec8\u7b54\u6848\s*[:\uff1a]\s*(-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)",
        r"\u7b54\u6848\s*[:\uff1a\u662f\u4e3a]?\s*(-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)",
        r"final answer\s*[:\uff1a]\s*(-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)",
    ]
    for pattern in final_patterns:
        match = re.search(pattern, response, flags=re.IGNORECASE)
        if match:
            return match.group(1)

    numbers = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?", response)
    return numbers[-1] if numbers else response.strip()


def build_prompt(row, tokenizer):
    messages = [
        {"role": "system", "content": SOLUTION2_INSTRUCTION},
        {"role": "user", "content": str(row["question"])},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def batched(items, batch_size):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def completed_prefix_length(output_file):
    path = Path(output_file)
    if not path.exists():
        return 0

    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))

    ids = []
    for index, row in enumerate(rows):
        if len(row) != 2:
            raise ValueError(f"Bad CSV row at line {index + 1}: {row}")
        ids.append(int(row[0]))

    expected = list(range(len(ids)))
    if ids != expected:
        raise ValueError(
            f"Cannot resume {output_file}: ids are not a contiguous prefix."
        )
    return len(ids)


def predict_batch(rows, model, tokenizer, max_new_tokens):
    prompts = [build_prompt(row, tokenizer) for row in rows]
    model_inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=768,
    ).to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    prompt_length = model_inputs["input_ids"].shape[1]
    response_ids = [
        output_ids[prompt_length:]
        for output_ids in generated_ids
    ]
    responses = tokenizer.batch_decode(response_ids, skip_special_tokens=True)
    return [extract_final_answer(response).replace("\n", " ") for response in responses]


def main():
    args = parse_args()

    with Path(args.test_file).open("r", encoding="utf-8") as file:
        test_data = json.load(file)
    start_index = completed_prefix_length(args.output_file) if args.resume else 0
    if start_index > len(test_data):
        raise ValueError(
            f"{args.output_file} has {start_index} rows, but {args.test_file} has {len(test_data)} examples."
        )
    test_data = test_data[start_index:]

    model_dir = snapshot_download(
        "Qwen/Qwen2.5-0.5B-Instruct",
        cache_dir="./",
        revision="master",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        use_fast=False,
        trust_remote_code=True,
        padding_side="left",
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(
        model,
        model_id=find_latest_checkpoint(args.checkpoint_dir),
    )
    model.eval()

    mode = "a" if args.resume and start_index else "w"
    with Path(args.output_file).open(mode, encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        progress = tqdm(total=len(test_data), initial=0)
        for rows in batched(test_data, args.batch_size):
            answers = predict_batch(
                rows,
                model,
                tokenizer,
                args.max_new_tokens,
            )
            for row, answer in zip(rows, answers):
                writer.writerow([row["id"], answer])
            file.flush()
            progress.update(len(rows))
        progress.close()


if __name__ == "__main__":
    main()
