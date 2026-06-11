import argparse
import json
import torch
from modelscope import snapshot_download
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForSeq2Seq


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="train_solution2.json")
    parser.add_argument("--output-dir", default="./output/Qwen")
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--disable-swanlab", action="store_true")
    return parser.parse_args()

            
def process_func(example):
    """
    将数据集进行预处理
    """
    MAX_LENGTH = args_cli.max_length
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer(
        f"<|im_start|>system\n{example['instruction']}<|im_end|>\n<|im_start|>user\n{example['question']}<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False,
    )
    response = tokenizer(f"{example['answer']}", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = (
        instruction["attention_mask"] + response["attention_mask"] + [1]
    )
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}   

args_cli = parse_args()

model_dir = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", cache_dir="./", revision="master")

# Transformers加载模型权重
tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", torch_dtype=torch.bfloat16)
model.enable_input_require_grads()  # 开启梯度检查点时，要执行该方法

train_json_new_path = args_cli.train_file

with open(train_json_new_path, 'r', encoding='utf-8') as file:
    train_data = json.load(file)
train_dataset = []
for d in train_data:
    train_dataset.append(process_func(d))

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False,  # 训练模式
    r=args_cli.lora_r,  # Lora 秩
    lora_alpha=args_cli.lora_alpha,  # Lora alaph，具体作用参见 Lora 原理
    lora_dropout=0.1,  # Dropout 比例
)

if args_cli.init_adapter:
    model = PeftModel.from_pretrained(model, args_cli.init_adapter, is_trainable=True)
else:
    model = get_peft_model(model, config)

args = TrainingArguments(
    output_dir=args_cli.output_dir,
    per_device_train_batch_size=args_cli.batch_size,
    gradient_accumulation_steps=args_cli.gradient_accumulation_steps,
    logging_steps=10,
    num_train_epochs=args_cli.epochs,
    save_steps=args_cli.save_steps,
    learning_rate=args_cli.learning_rate,
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="none",
)

callbacks = []
if not args_cli.disable_swanlab:
    import swanlab
    from swanlab.integration.huggingface import SwanLabCallback

    swanlab_callback = SwanLabCallback(
        project="Qwen2.5-0.5B-fintune",
        experiment_name="Qwen/Qwen2.5-0.5B-Instruct",
        config={
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "dataset": train_json_new_path,
        }
    )
    callbacks.append(swanlab_callback)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    callbacks=callbacks,
)

trainer.train(resume_from_checkpoint=args_cli.resume_from_checkpoint)

if not args_cli.disable_swanlab:
    import swanlab

    swanlab.finish()
