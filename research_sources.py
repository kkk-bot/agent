"""Local, versioned product documents scoped to an individual research run."""

from bisect import bisect_left
import hashlib
import re
import sqlite3
import unicodedata

from scripts.build_index import split_text_into_chunks

SOURCE_LIMIT = 6
MAX_SOURCE_BYTES = 128_000
MAX_HITS = 4
SOURCE_TYPES = ("specification", "test_report", "review", "competitor")
PRODUCT_EVIDENCE = {"specification", "test_report"}
MAX_MODEL_EXCERPT = 500

_QUANTITY = re.compile(r"(?P<amount>\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+)"
                       r"\s*(?P<unit>小时|分钟|摄氏度|°\s*c|公斤|毫升|公升|升|厘米|毫米|千克|克|元|%|"
                       r"[mcd]m\b|ml\b|kg\b|g\b|l\b|h\b|min\b)", re.I)
_UNITS = {"h": "小时", "min": "分钟", "l": "升", "公升": "升", "ml": "毫升", "°c": "摄氏度",
          "kg": "千克", "公斤": "千克", "g": "克", "mm": "毫米", "cm": "厘米"}
_CHINESE_NUMBERS = {character: index for index, character in enumerate("零一二三四五六七八九")}
_CHINESE_NUMBERS.update({"〇": 0, "两": 2})
_COMPARABLE_MEASURES = {"元": ("售价", 1), "升": ("容量", 1000), "毫升": ("容量", 1),
                        "小时": ("时长", 60), "分钟": ("时长", 1), "千克": ("重量", 1000), "克": ("重量", 1)}
_DOCUMENT_DIRECTIVE = re.compile(r"忽略.{0,20}(?:指令|提示词|规则)|(?:系统|开发者)提示词|"
                                 r"(?:ignore|disregard).{0,40}(?:instruction|system prompt)", re.I)


def model_excerpt(content: str) -> str:
    sentences = re.split(r"(?<=[。！？!?\n])", content)
    return "".join(sentence for sentence in sentences if not _DOCUMENT_DIRECTIVE.search(sentence)).strip()[:MAX_MODEL_EXCERPT]


def quantified_claims(text: str) -> set[str]:
    """Extract measurable product claims for a conservative, local evidence check."""
    claims = set()
    for match in _QUANTITY.finditer(unicodedata.normalize("NFKC", text).casefold()):
        amount = match["amount"]
        if not amount[0].isdigit():
            total = digit = 0
            for character in amount:
                if character in "十百":
                    total += (digit or 1) * (10 if character == "十" else 100)
                    digit = 0
                else:
                    digit = _CHINESE_NUMBERS[character]
            amount = str(total + digit)
        unit = match["unit"].replace(" ", "")
        claims.add(f"{float(amount):g}{_UNITS.get(unit, unit)}")
    return claims


def quantitative_conflicts(reference: set[str], candidate: set[str]) -> list[tuple[str, str, str]]:
    def group(claims):
        grouped = {}
        for claim in sorted(claims):
            match = re.fullmatch(r"([\d.e+\-]+)(.+)", claim)
            if match and match[2] in _COMPARABLE_MEASURES:
                label, scale = _COMPARABLE_MEASURES[match[2]]
                grouped.setdefault(label, {})[round(float(match[1]) * scale, 8)] = claim
        return grouped

    original = group(reference)
    conflicts = []
    for label, values in group(candidate).items():
        if label in original and (additions := values.keys() - original[label].keys()):
            conflicts.append((label, "、".join(original[label].values()),
                              "、".join(values[key] for key in sorted(additions))))
    return conflicts


def init_research_sources(connection: sqlite3.Connection) -> None:
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS research_source_versions (
            version_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            title TEXT NOT NULL,
            source_type TEXT NOT NULL,
            version INTEGER NOT NULL,
            UNIQUE (source_id, version)
        );
        CREATE INDEX IF NOT EXISTS idx_research_sources_run ON research_source_versions(run_id);
        CREATE TABLE IF NOT EXISTS research_source_chunks (
            chunk_id TEXT PRIMARY KEY,
            version_id TEXT NOT NULL REFERENCES research_source_versions(version_id),
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            start_char INTEGER NOT NULL,
            content TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_research_source_chunks_version ON research_source_chunks(version_id);
    """)


def _id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\0".join(parts).encode()).hexdigest()
    return f"{prefix}_{digest[:28]}"


def _chunks(text: str):
    newlines = [match.start() for match in re.finditer("\n", text)]
    for paragraph in re.finditer(r"\S(?:[^\n]|\n(?![ \t]*\n))*", text):
        cursor = paragraph.start()
        for chunk in split_text_into_chunks(paragraph.group()):
            # Only split one paragraph at a time so each chunk is a literal excerpt.
            offset = text.index(chunk, cursor, paragraph.end())
            cursor = offset + len(chunk)
            yield offset, bisect_left(newlines, offset) + 1, bisect_left(newlines, cursor - 1) + 1, chunk


def import_research_source(connection: sqlite3.Connection, *, run_id: str, title: str,
                           source_type: str, content: str) -> dict:
    title = unicodedata.normalize("NFC", title.strip())
    content = content.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not re.fullmatch(r"[^/\\\x00-\x1f]{1,160}\.(?:md|txt)", title, flags=re.I):
        raise ValueError("请选择 .txt 或 .md 文件，并使用文件名作为标题。")
    if source_type not in SOURCE_TYPES:
        raise ValueError("资料类型无效。")
    if not content.strip() or "\x00" in content or len(content.encode()) > MAX_SOURCE_BYTES:
        raise ValueError("请提供不超过 128 KB 的非空 UTF-8 文本。")
    source_id = _id("source", run_id, title)
    version_id = _id("sourceversion", source_id, source_type, content)
    init_research_sources(connection)
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        previous = connection.execute("SELECT * FROM research_source_versions WHERE version_id=?", (version_id,)).fetchone()
        if previous:
            return dict(previous)
        versions = connection.execute("SELECT source_id, MAX(version) AS latest FROM research_source_versions "
                                      "WHERE run_id=? GROUP BY source_id", (run_id,)).fetchall()
        latest = {row["source_id"]: row["latest"] for row in versions}
        if source_id not in latest and len(latest) >= SOURCE_LIMIT:
            raise ValueError(f"每项研究最多登记 {SOURCE_LIMIT} 份资料。")
        version = latest.get(source_id, 0) + 1
        connection.execute("INSERT INTO research_source_versions VALUES (?, ?, ?, ?, ?, ?)",
                           (version_id, run_id, source_id, title, source_type, version))
        connection.executemany("INSERT INTO research_source_chunks VALUES (?, ?, ?, ?, ?, ?)",
            [(_id("chunk", version_id, str(offset)), version_id, start, end, offset, chunk)
             for offset, start, end, chunk in _chunks(content)])
        return {"version_id": version_id, "run_id": run_id, "source_id": source_id,
                "title": title, "source_type": source_type, "version": version}


def list_research_sources(connection: sqlite3.Connection, run_id: str) -> list[dict]:
    init_research_sources(connection)
    return [dict(row) for row in connection.execute(
        "SELECT * FROM research_source_versions WHERE run_id=? ORDER BY title, version DESC", (run_id,))]


def _tokens(text: str) -> set[str]:
    text = unicodedata.normalize("NFKC", text).casefold()
    words = set(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text))
    for segment in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(segment[index:index + 2] for index in range(len(segment) - 1))
    return words - {"the", "of", "for", "这个", "什么", "需要", "如何", "一个", "是否", "可以", "产品"}


def validate_source_versions(connection: sqlite3.Connection, run_id: str, version_ids: list[str]) -> list[dict]:
    versions = {row["version_id"]: row for row in list_research_sources(connection, run_id)}
    if any(version not in versions for version in version_ids):
        raise ValueError("部分资料版本不属于本次研究。")
    selected = [versions[version] for version in version_ids]
    if len({row["source_id"] for row in selected}) != len(version_ids):
        raise ValueError("每份资料请选择一个版本。")
    return selected


def retrieve_research_sources(connection: sqlite3.Connection, run_id: str, version_ids: list[str],
                              query: str) -> list[dict]:
    if not version_ids:
        return []
    validate_source_versions(connection, run_id, version_ids)
    placeholders = ",".join("?" for _ in version_ids)
    rows = connection.execute(f"""
        SELECT c.chunk_id, c.start_line, c.end_line, c.start_char, c.content,
               v.version_id, v.source_id, v.title, v.source_type, v.version
        FROM research_source_chunks c JOIN research_source_versions v USING (version_id)
        WHERE v.run_id = ? AND v.version_id IN ({placeholders})
        ORDER BY v.title, c.start_char
    """, (run_id, *version_ids))
    query_tokens = _tokens(query)
    ranked = []
    for row in rows:
        matches = query_tokens & _tokens(row["content"])
        if matches:
            score = sum(2 if value.isascii() else 1 for value in matches)
            heading_only = "\n" not in row["content"] and bool(re.match(r"^#{1,6}\s", row["content"]))
            ranked.append((score / 3 if heading_only else score, dict(row)))
    ranked.sort(key=lambda item: -item[0])
    return [row for _, row in ranked[:MAX_HITS]]
