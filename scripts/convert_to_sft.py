import json
from pathlib import Path


INPUT_FILE = Path("train_data/corrections.jsonl")
OUTPUT_FILE = Path("train_data/sft_data.jsonl")
SYSTEM_PROMPT = (
    "你是我的专属软件工程项目助手。请用清晰的中文回答，"
    "分步骤解释，语言要简单，适合初学者理解。"
)


def build_sft_record(user_message: str, corrected_reply: str) -> dict:
    # Create one chat-style supervised fine-tuning record.
    return {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_message,
            },
            {
                "role": "assistant",
                "content": corrected_reply,
            },
        ]
    }


def main() -> None:
    total_count = 0
    converted_count = 0
    skipped_count = 0

    if not INPUT_FILE.exists():
        print(f"Input file not found: {INPUT_FILE}")
        print("Total read: 0")
        print("Converted: 0")
        print("Skipped: 0")
        return

    OUTPUT_FILE.parent.mkdir(exist_ok=True)

    with INPUT_FILE.open("r", encoding="utf-8") as input_file, OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as output_file:
        for line in input_file:
            line = line.strip()
            if not line:
                continue

            total_count += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped_count += 1
                continue

            user_message = record.get("user_message")
            corrected_reply = record.get("corrected_reply")

            if not user_message or not corrected_reply or not corrected_reply.strip():
                skipped_count += 1
                continue

            sft_record = build_sft_record(user_message, corrected_reply)
            output_file.write(json.dumps(sft_record, ensure_ascii=False) + "\n")
            converted_count += 1

    print(f"Total read: {total_count}")
    print(f"Converted: {converted_count}")
    print(f"Skipped: {skipped_count}")


if __name__ == "__main__":
    main()
