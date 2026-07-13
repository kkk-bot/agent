import json
from pathlib import Path


DOCS_DIR = Path("docs")
INDEX_DIR = Path("indexes")
INDEX_FILE = INDEX_DIR / "doc_chunks.json"
MIN_CHUNK_SIZE = 300
MAX_CHUNK_SIZE = 800


def split_text_into_chunks(text: str) -> list[str]:
    # Split text into chunks using paragraphs first, then keep chunks under a simple size limit.
    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        if not current_chunk:
            current_chunk = paragraph
            continue

        next_chunk = current_chunk + "\n\n" + paragraph
        if len(next_chunk) <= MAX_CHUNK_SIZE:
            current_chunk = next_chunk
        else:
            chunks.append(current_chunk)
            current_chunk = paragraph

    if current_chunk:
        chunks.append(current_chunk)

    final_chunks = []
    for chunk in chunks:
        if len(chunk) <= MAX_CHUNK_SIZE:
            final_chunks.append(chunk)
            continue

        # Very long paragraphs are split by character length.
        for start in range(0, len(chunk), MAX_CHUNK_SIZE):
            final_chunks.append(chunk[start : start + MAX_CHUNK_SIZE])

    if len(final_chunks) > 1:
        return final_chunks

    # Small files are still useful as one chunk.
    return final_chunks


def build_index() -> dict:
    # Read every .txt file and turn it into searchable chunks.
    chunks = []
    chunk_number = 1

    if not DOCS_DIR.exists():
        return {"chunks": []}

    for text_file in sorted(DOCS_DIR.glob("*.txt")):
        content = text_file.read_text(encoding="utf-8").strip()
        if not content:
            continue

        for chunk_content in split_text_into_chunks(content):
            chunks.append(
                {
                    "chunk_id": f"chunk-{chunk_number}",
                    "source_file": text_file.name,
                    "content": chunk_content,
                }
            )
            chunk_number += 1

    return {"chunks": chunks}


def main() -> None:
    index_data = build_index()
    INDEX_DIR.mkdir(exist_ok=True)
    INDEX_FILE.write_text(
        json.dumps(index_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Indexed chunks: {len(index_data['chunks'])}")
    print(f"Output file: {INDEX_FILE}")


if __name__ == "__main__":
    main()
