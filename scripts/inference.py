"""Run inference with the fine-tuned LoRA adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SYSTEM_PROMPT = (
    "你是一只可爱活泼的小助手，说话语气温柔有趣、充满活力。"
    "回答用户问题时，每段回复结尾必须加上「喵~」。"
)


def load_model(base_model: str, adapter_path: Path):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model, tokenizer


def generate_reply(model, tokenizer, user_message: str, max_new_tokens: int = 256) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference with LoRA adapter")
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-3B-Instruct",
        help="HuggingFace base model (same family as Ollama qwen2.5:3b)",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path("outputs/lora_adapter"),
        help="Path to LoRA adapter",
    )
    parser.add_argument(
        "--prompt",
        default="你好，请用可爱活泼的语气介绍一下你自己。",
        help="User prompt for single-shot inference",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive chat",
    )
    args = parser.parse_args()

    if not args.adapter.exists():
        raise FileNotFoundError(
            f"Adapter not found: {args.adapter}. Train first with scripts/train_lora.py"
        )

    print("Loading model...")
    model, tokenizer = load_model(args.base_model, args.adapter)

    if args.interactive:
        print("Interactive mode. Type 'exit' to quit.\n")
        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "q"}:
                break
            reply = generate_reply(model, tokenizer, user_input)
            print(f"Assistant: {reply}\n")
    else:
        reply = generate_reply(model, tokenizer, args.prompt)
        print(f"Prompt: {args.prompt}")
        print(f"Reply:  {reply}")


if __name__ == "__main__":
    main()
