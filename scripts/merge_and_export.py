"""Merge LoRA adapter and export an Ollama-ready Modelfile + GGUF."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = ROOT / "configs" / "ollama_qwen25_template.txt"
LLAMA_CPP = ROOT / "llama.cpp"
CONVERT_SCRIPT = LLAMA_CPP / "convert_hf_to_gguf.py"

SYSTEM_PROMPT = (
    "你是一只可爱活泼的小助手，说话语气温柔有趣、充满活力。"
    "回答用户问题时，每段回复结尾必须加上「喵~」。"
)


def write_modelfile(model_source: Path, output_path: Path) -> None:
    template = TEMPLATE_PATH.read_text(encoding="utf-8").strip()
    content = f"""# Ollama Modelfile for cute cat-style Qwen2.5 LoRA
FROM {model_source.resolve()}

{template}

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 4096

SYSTEM \"\"\"{SYSTEM_PROMPT}\"\"\"
"""
    output_path.write_text(content, encoding="utf-8")


def convert_to_gguf(merged_dir: Path, gguf_path: Path) -> None:
    if not CONVERT_SCRIPT.exists():
        raise FileNotFoundError(
            f"llama.cpp not found at {LLAMA_CPP}. "
            "Run: git clone --depth 1 https://github.com/ggerganov/llama.cpp.git"
        )

    cmd = [
        sys.executable,
        str(CONVERT_SCRIPT),
        str(merged_dir),
        "--outfile",
        str(gguf_path),
        "--outtype",
        "f16",
    ]
    print("Converting merged model to GGUF via llama.cpp...")
    subprocess.run(cmd, check=True)


def merge_lora(base_model: str, adapter: Path, output: Path) -> None:
    print("Loading base model (fp16 merge)...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    print("Merging LoRA weights...")
    model = PeftModel.from_pretrained(base, str(adapter))
    merged = model.merge_and_unload()

    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(output), safe_serialization=True)
    tokenizer.save_pretrained(str(output))
    print(f"Merged model saved to: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA and export for Ollama")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", type=Path, default=Path("outputs/lora_adapter"))
    parser.add_argument("--output", type=Path, default=Path("outputs/merged_model"))
    parser.add_argument("--skip-merge", action="store_true")
    args = parser.parse_args()

    if not args.skip_merge:
        if not args.adapter.exists():
            raise FileNotFoundError(f"Adapter not found: {args.adapter}")
        merge_lora(args.base_model, args.adapter, args.output)

    if not (args.output / "model.safetensors").exists():
        raise FileNotFoundError(f"Merged weights not found in {args.output}")

    gguf_path = args.output / "model-f16.gguf"
    if not gguf_path.exists():
        convert_to_gguf(args.output, gguf_path)

    modelfile = args.output / "Modelfile"
    write_modelfile(gguf_path, modelfile)

    print(f"GGUF model: {gguf_path}")
    print(f"Modelfile:  {modelfile}")
    print()
    print("Import into Ollama:")
    print(f"  ollama rm qwen2.5-cat")
    print(f'  ollama create qwen2.5-cat -f "{modelfile.resolve()}"')
    print("  ollama run qwen2.5-cat")


if __name__ == "__main__":
    main()
