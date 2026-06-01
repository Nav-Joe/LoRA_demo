"""Extract Ollama TEMPLATE block from official qwen2.5:3b modelfile export."""

from __future__ import annotations

from pathlib import Path

REFERENCE = Path(__file__).resolve().parent.parent / "configs" / "qwen25_3b_modelfile.txt"
OUTPUT = Path(__file__).resolve().parent.parent / "configs" / "ollama_qwen25_template.txt"


def extract_template(text: str) -> str:
    marker = 'TEMPLATE """'
    start = text.index(marker) + len(marker)
    end = text.index('"""', start)
    return 'TEMPLATE """' + text[start:end] + '"""'


def main() -> None:
    content = REFERENCE.read_text(encoding="utf-8")
    template_block = extract_template(content)
    OUTPUT.write_text(template_block + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
