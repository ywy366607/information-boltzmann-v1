"""Build the exam corpus under data/exam_corpus_20261220/ (stdlib only).

Sources:
- Chinese (zh):
    data/cgb_chinese_stories_20261124/{train,validation}.bin
    data/cgb_chinese_prose_science_20261125/{train,validation}.bin
    data/cgb_chinese_gentle_prose_20261126/{train,validation}.bin
- English (en):
    data/cgb_bilingual_dialogue_20261124/dialogues.jsonl (scene == "soda_en")
    data/cgb_early_english_reader_20261204/{14640,14642}.txt

Split rule:
    sha256(canonical_doc_utf8_bytes) integer value mod 32:
      == 0 -> sealed/
      == 1 -> validation/
      >= 2 -> public/

This script is strictly deterministic and uses only the Python standard library.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

ZH_SOURCES = [
    (
        "data/cgb_chinese_stories_20261124/train.bin",
        "TinyStories-Zh-2M shard 0 train split; documents separated by \\n\\n.",
    ),
    (
        "data/cgb_chinese_stories_20261124/validation.bin",
        "TinyStories-Zh-2M shard 0 validation split; documents separated by \\n\\n.",
    ),
    (
        "data/cgb_chinese_prose_science_20261125/train.bin",
        "Source manifest lists 1671 total docs (1618 train + 53 val), while fetch_chinese_prose_science.py kept internal \\n\\n paragraph breaks and appended \\n\\n between docs; splitting on \\n\\n yields 2186 blocks in train.bin.",
    ),
    (
        "data/cgb_chinese_prose_science_20261125/validation.bin",
        "Source manifest lists 1671 total docs (1618 train + 53 val), while fetch_chinese_prose_science.py kept internal \\n\\n paragraph breaks and appended \\n\\n between docs; splitting on \\n\\n yields 61 blocks in validation.bin.",
    ),
    (
        "data/cgb_chinese_gentle_prose_20261126/train.bin",
        "Filtered subset of cgb_chinese_prose_science_20261125 (source_corpus in manifest); exact SHA-256 deduplication removes overlapping blocks.",
    ),
    (
        "data/cgb_chinese_gentle_prose_20261126/validation.bin",
        "Filtered subset of cgb_chinese_prose_science_20261125 (source_corpus in manifest); exact SHA-256 deduplication removes overlapping blocks.",
    ),
]

DIALOGUE_SOURCE = "data/cgb_bilingual_dialogue_20261124/dialogues.jsonl"

READER_SOURCES = [
    (
        "data/cgb_early_english_reader_20261204/14640.txt",
        "Project Gutenberg #14640 (McGuffey's First Eclectic Reader); extracted via assemble.py read_prose logic per LESSON, paragraphs joined by \\n so \\n\\n uniquely separates documents.",
    ),
    (
        "data/cgb_early_english_reader_20261204/14642.txt",
        "Project Gutenberg #14642 (McGuffey's Eclectic Primer); extracted via assemble.py read_prose logic per LESSON, paragraphs joined by \\n so \\n\\n uniquely separates documents.",
    ),
]

EXCLUDED_SOURCES = [
    {
        "path": "data/cgb_chinese_natural_20261124/",
        "reason": "Source manifest claims Simplified Chinese, but actual text is Traditional Chinese.",
    },
    {
        "path": "data/ib_owt_gpt2/",
        "reason": "Contains GPT-2 token ID arrays (.npy), not UTF-8 text; cannot be decoded locally without tiktoken/BPE tables.",
    },
    {
        "path": "data/ib_owt_gpt2_31m/",
        "reason": "Contains GPT-2 token ID arrays (.npy), not UTF-8 text; cannot be decoded locally without tiktoken/BPE tables.",
    },
    {
        "path": "data/ib_owt_smoke/",
        "reason": "Contains GPT-2 token ID arrays (.npy), not UTF-8 text; cannot be decoded locally without tiktoken/BPE tables.",
    },
    {
        "path": "data/ib_owt_10000/",
        "reason": "Directory is empty.",
    },
    {
        "path": "data/cgb_bilingual_dialogue_20261124/dialogues.jsonl (scene != 'soda_en')",
        "reason": "Chinese dialogue scenes (naturalconv_zh, kdconv_zh) excluded from English corpus; only soda_en scenes are included in en.txt.",
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_name(digest_hex: str) -> str:
    rem = int(digest_hex, 16) % 32
    if rem == 0:
        return "sealed"
    if rem == 1:
        return "validation"
    return "public"


def extract_reader_lessons(raw: bytes) -> list[str]:
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    text = re.split(r"\*\*\* END OF|End of the Project Gutenberg", text, maxsplit=1)[0]
    marks = list(re.finditer(r"^LESSON ([IVXLCDM]+)\b[^\n]*", text, re.M))
    docs: list[str] = []
    for mark, next_mark in zip(marks, [*marks[1:], None]):
        lesson = text[mark.end() : next_mark.start() if next_mark else len(text)]
        lesson = re.sub(r"\[[^\]]*\]", "\n\n", lesson, flags=re.S)
        blocks = re.split(r"\n\s*\n", lesson.strip())
        prose: list[str] = []
        for block in blocks:
            lines = block.strip().splitlines()
            if any(re.match(r"\s*(?:SCRIPT|THE ALPHABET|NOTES|EXERCISE)\b", line) for line in lines):
                break
            paragraph = " ".join(" ".join(lines).split())
            if not re.search(r'[.!?]["\']?$', paragraph):
                continue
            if not re.search(r"[A-Za-z]{2,}\s+[a-zA-Z]", paragraph):
                continue
            prose.append(paragraph)
        if prose:
            docs.append("\n".join(prose).strip())
    return docs


def main() -> int:
    source_records: list[dict] = []
    buckets: dict[str, dict[str, list[str]]] = {
        "public": {"zh": [], "en": []},
        "validation": {"zh": [], "en": []},
        "sealed": {"zh": [], "en": []},
    }
    bucket_hashes: dict[str, dict[str, set[str]]] = {
        "public": {"zh": set(), "en": set()},
        "validation": {"zh": set(), "en": set()},
        "sealed": {"zh": set(), "en": set()},
    }

    seen_zh: set[str] = set()
    for rel, note in ZH_SOURCES:
        path = ROOT / rel
        raw = path.read_bytes()
        text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        chunks = [part.strip() for part in text.split("\n\n") if part.strip()]
        kept = 0
        dups = 0
        for doc in chunks:
            digest = sha256_bytes(doc.encode("utf-8"))
            if digest in seen_zh:
                dups += 1
                continue
            seen_zh.add(digest)
            sp = split_name(digest)
            buckets[sp]["zh"].append(doc)
            bucket_hashes[sp]["zh"].add(digest)
            kept += 1
        source_records.append(
            {
                "lang": "zh",
                "path": rel,
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "raw_documents": len(chunks),
                "kept_documents": kept,
                "duplicates_skipped": dups,
                "notes": note,
            }
        )

    seen_en: set[str] = set()

    # English dialogues (soda_en only)
    dlg_path = ROOT / DIALOGUE_SOURCE
    dlg_raw = dlg_path.read_bytes()
    dlg_text = dlg_raw.decode("utf-8")
    excluded_scene_counts: dict[str, int] = {}
    en_scene_count = 0
    dlg_kept = 0
    dlg_dups = 0
    for line in dlg_text.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        scene = obj.get("scene")
        if scene != "soda_en":
            key = str(scene)
            excluded_scene_counts[key] = excluded_scene_counts.get(key, 0) + 1
            continue
        en_scene_count += 1
        turn_lines = [
            f"{t['speaker'].strip()}: {t['text'].strip()}"
            for t in obj.get("turns", [])
            if isinstance(t.get("text"), str) and t["text"].strip()
        ]
        if not turn_lines:
            continue
        doc = "\n".join(turn_lines)
        digest = sha256_bytes(doc.encode("utf-8"))
        if digest in seen_en:
            dlg_dups += 1
            continue
        seen_en.add(digest)
        sp = split_name(digest)
        buckets[sp]["en"].append(doc)
        bucket_hashes[sp]["en"].add(digest)
        dlg_kept += 1

    if en_scene_count != 8000:
        raise RuntimeError(f"Expected 8000 soda_en scenes, got {en_scene_count}")

    source_records.append(
        {
            "lang": "en",
            "path": DIALOGUE_SOURCE,
            "bytes": len(dlg_raw),
            "sha256": sha256_bytes(dlg_raw),
            "raw_documents": en_scene_count,
            "kept_documents": dlg_kept,
            "duplicates_skipped": dlg_dups,
            "excluded_scene_counts": dict(sorted(excluded_scene_counts.items())),
            "notes": "Kept only scene == 'soda_en'; formatted each turn as 'speaker: text' joined by \\n (matching project English convention in scripts/run_continuation_contact_pair.py).",
        }
    )

    # Early English reader books
    for rel, note in READER_SOURCES:
        path = ROOT / rel
        raw = path.read_bytes()
        docs = extract_reader_lessons(raw)
        kept = 0
        dups = 0
        for doc in docs:
            digest = sha256_bytes(doc.encode("utf-8"))
            if digest in seen_en:
                dups += 1
                continue
            seen_en.add(digest)
            sp = split_name(digest)
            buckets[sp]["en"].append(doc)
            bucket_hashes[sp]["en"].add(digest)
            kept += 1
        source_records.append(
            {
                "lang": "en",
                "path": rel,
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "raw_documents": len(docs),
                "kept_documents": kept,
                "duplicates_skipped": dups,
                "notes": note,
            }
        )

    # Cross-split overlap check
    pairs = [("public", "validation"), ("public", "sealed"), ("validation", "sealed")]
    overlap_check: dict[str, dict[str, int]] = {"zh": {}, "en": {}, "combined": {}}
    combined_hashes = {
        sp: bucket_hashes[sp]["zh"] | bucket_hashes[sp]["en"]
        for sp in ("public", "validation", "sealed")
    }
    for a, b in pairs:
        label = f"{a}_vs_{b}"
        overlap_check["zh"][label] = len(bucket_hashes[a]["zh"] & bucket_hashes[b]["zh"])
        overlap_check["en"][label] = len(bucket_hashes[a]["en"] & bucket_hashes[b]["en"])
        overlap_check["combined"][label] = len(combined_hashes[a] & combined_hashes[b])
        if overlap_check["combined"][label] != 0:
            raise RuntimeError(f"Cross-split overlap detected for {label}: {overlap_check['combined'][label]}")

    # Write outputs and verify UTF-8 by reading raw bytes back
    outputs: dict[str, dict] = {}
    all_utf8_valid = True
    for sp in ("public", "validation", "sealed"):
        sp_dir = OUT_DIR / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        for lang in ("zh", "en"):
            docs = buckets[sp][lang]
            content = ("\n\n".join(docs) + "\n") if docs else ""
            raw_out = content.encode("utf-8")
            out_path = sp_dir / f"{lang}.txt"
            out_path.write_bytes(raw_out)

            check_raw = out_path.read_bytes()
            check_text = check_raw.decode("utf-8")
            utf8_ok = (check_raw == raw_out)
            if not utf8_ok:
                all_utf8_valid = False
            outputs[f"{sp}/{lang}.txt"] = {
                "bytes": len(check_raw),
                "documents": len(docs),
                "sha256": sha256_bytes(check_raw),
                "utf8_valid": utf8_ok,
                "brackets": {
                    "【": check_text.count("【"),
                    "】": check_text.count("】"),
                },
            }

    manifest = {
        "schema": 1,
        "script": "data/exam_corpus_20261220/prepare.py",
        "stdlib_only": True,
        "split_rule": "int(sha256(doc_utf8_bytes).hexdigest(), 16) % 32: 0 -> sealed, 1 -> validation, 2..31 -> public",
        "doc_separator": "\\n\\n (with trailing \\n if non-empty; internal document line breaks are single \\n)",
        "dialogue_format": "speaker: text (one turn per line; scenes separated by \\n\\n)",
        "sources": source_records,
        "excluded_sources": EXCLUDED_SOURCES,
        "outputs": outputs,
        "totals": {
            "zh_unique_documents": len(seen_zh),
            "en_unique_documents": len(seen_en),
            "total_unique_documents": len(seen_zh) + len(seen_en),
        },
        "cross_split_overlap_check": overlap_check,
        "self_check": {
            "stdlib_only": True,
            "all_outputs_utf8_valid": all_utf8_valid,
            "zero_cross_split_overlap": all(
                v == 0 for scope in overlap_check.values() for v in scope.values()
            ),
            "soda_en_scenes_verified": en_scene_count == 8000,
            "deterministic_no_timestamps": True,
        },
    }

    manifest_path = OUT_DIR / "manifest.json"
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)

    print("Wrote exam corpus to", OUT_DIR)
    for k, v in outputs.items():
        print(
            f"  {k:20s} bytes={v['bytes']:9d} docs={v['documents']:6d} "
            f"sha256={v['sha256']} 【={v['brackets']['【']} 】={v['brackets']['】']}"
        )
    print(f"  {'manifest.json':20s} bytes={len(manifest_bytes):9d} sha256={sha256_bytes(manifest_bytes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
