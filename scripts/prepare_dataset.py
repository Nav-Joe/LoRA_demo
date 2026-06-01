"""Prepare chat-format dataset for Qwen2.5 LoRA fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SYSTEM_PROMPT = (
    "你是一只可爱活泼的小助手，说话语气温柔有趣、充满活力。"
    "回答用户问题时，每段回复结尾必须加上「喵~」。"
)


def build_user_content(instruction: str, user_input: str) -> str:
    instruction = instruction.strip()
    user_input = user_input.strip()
    if user_input:
        return f"{instruction}\n\n{user_input}"
    return instruction


def to_chat_example(record: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_user_content(
                    record.get("instruction", ""),
                    record.get("input", ""),
                ),
            },
            {"role": "assistant", "content": record["output"].strip()},
        ]
    }


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LoRA training dataset")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/train.jsonl"),
        help="Raw instruction dataset (jsonl)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/train_chat.jsonl"),
        help="Chat-format output path",
    )
    args = parser.parse_args()

    records = load_jsonl(args.input)
    chat_records = [to_chat_example(r) for r in records]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for item in chat_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Prepared {len(chat_records)} samples -> {args.output}")


if __name__ == "__main__":
    main()
