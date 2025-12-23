from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# 1. Configuration
model_name = "unsloth/llama-3-8b-bnb-4bit" # Use Llama 3 for best results
max_seq_length = 2048

# 2. Load Model and Tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    load_in_4bit = True,
)

# 3. Add LoRA Adapters (This is the "Style" layer)
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, 
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
)

# 4. Format the Dataset
prompt_style = """Below is an instruction that describes a task. Write a response that appropriately completes the request in the user's personal voice.

### Instruction:
{}

### Response:
{}"""

def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    outputs      = examples["response"]
    texts = []
    for instruction, output in zip(instructions, outputs):
        text = prompt_style.format(instruction, output)
        texts.append(text)
    return { "text" : texts, }

dataset = load_dataset("json", data_files="data/processed/my_writing.jsonl", split="train")
dataset = dataset.map(formatting_prompts_func, batched = True)

# 5. Training Setup
trainer = SFTTrainer(
    model = model,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 60, # Adjust based on dataset size
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_is_bf16_supported(),
        bf16 = torch.cuda.is_is_bf16_supported(),
        logging_steps = 1,
        output_dir = "models/personal-style-outputs",
    ),
)

# 6. Train!
trainer.train()

# 7. Save the Adapter
model.save_pretrained("models/my_style_adapter")
tokenizer.save_pretrained("models/my_style_adapter")