import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 基础模型路径
base_model_path = "./Qwen/Qwen3-1.7B"

# LoRA权重路径
lora_path = "./output/Qwen3-1.7B/checkpoint-1084"

# 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    base_model_path,
    trust_remote_code=True
)

# 加载基础模型
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)

# 加载 LoRA
model = PeftModel.from_pretrained(model, lora_path)

model.eval()

# 测试问题
while True:
    question = input("用户: ")

    messages = [
        {"role": "system", "content": "你是一个医学专家"},
        {"role": "user", "content": question}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    outputs = model.generate(
        **inputs,
        max_new_tokens=20480,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1
    )

    print(tokenizer.decode(outputs[0], skip_special_tokens=True))

