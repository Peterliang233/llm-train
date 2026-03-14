from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_model = "./Qwen/Qwen3-1.7B"
lora_model = "./output/Qwen3-1.7B/checkpoint-1084"

tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

model = PeftModel.from_pretrained(model, lora_model)

model = model.merge_and_unload()

model.save_pretrained("./merged_model")
tokenizer.save_pretrained("./merged_model")

