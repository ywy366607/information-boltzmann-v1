"""Fetch & curate a clean Simplified Chinese literary prose & popular-science corpus.

Sources (zero SFT instruction wrappers, zero politics/law/corporate/SEO boilerplate):
  1. AJpaka/chinese-novel-dataset (literary essays & prose, instruction stripped)
  2. fjcanyue/wikipedia-zh-cn (curated popular science, nature, history, arts & culture)
  3. opencsg/Fineweb-Edu-Chinese-V2.1 (4_5 high-score educational prose & popular science)

All text is normalized to Simplified Chinese via OpenCC (t2s), strictly deduplicated
by SHA-256, shuffled deterministically to interleave genres, and split 31:1 into
train.bin / validation.bin (`int(sha256[:8], 16) % 32 == 0`).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import time
from pathlib import Path

import certifi
import opencc
import pyarrow.parquet as pq
import requests


OUT_DIR = Path('D:/information-boltzmann-v1/data/cgb_chinese_prose_science_20261125').resolve()
TMP_DIR = Path('E:/tmp_cn_prose').resolve()

NOVEL_URL = 'https://huggingface.co/datasets/AJpaka/chinese-novel-dataset/resolve/main/dataset.json'
WIKI_API = 'https://datasets-server.huggingface.co/rows'
WIKI_DATASET = 'fjcanyue/wikipedia-zh-cn'
FW_EDU_SHARDS = (
    '4_5/000100.parquet',
    '4_5/000250.parquet',
    '4_5/000400.parquet',
    '4_5/000550.parquet',
    '4_5/000700.parquet',
    '4_5/000850.parquet',
    '4_5/000950.parquet',
    '4_5/000175.parquet',
    '4_5/000475.parquet',
    '4_5/000775.parquet',
)

TARGET_WIKI_BYTES = int(3.5 * 1024 * 1024)
TARGET_FW_BYTES = int(6.0 * 1024 * 1024)
MAX_WIKI_OFFSET = 4000

_CC = opencc.OpenCC('t2s')

_BOILERPLATE_RE = re.compile(
    r'http://|https://|www\.|<div|<p>|SELECT\s|#include|function\(|Copyright|版权所有|责任编辑|点击下载|扫码关注|微信公众',
    re.IGNORECASE,
)
_MD_TABLE_RE = re.compile(r'^\s*\|.*\|', re.MULTILINE)
_BAD_TOPIC_RE = re.compile(
    r'习近平|党委|党支部|十九大|二十大|社会主义|马克思主义|贯彻落实|国务院|人民政府|人民法院|'
    r'律师事务所|物权法|司法解释|公司清算|采购|招标|中标|股权|证券|期货|财务|税务|审计|发票|'
    r'投资风险|股份有限公司|有限公司|客服电话|招生|报考|模拟题|参考答案|选择题|填空题|'
    r'【教学目的|【教学重点|点击查看|免费领取'
)
_WIKI_EXCLUDE_RE = re.compile(
    r'政治|法学|法律|军事|政党|选举|行政区|中共|国务院|政府|法院|检察|税务|股票|公司|银行|货币|战争|军队|人物列表|消歧义|外交|总统|总理|议员|宪法|刑法|民法'
)
_WIKI_PREFER_RE = re.compile(
    r'自然|科学|物理|化学|生物|动物|植物|天文|宇宙|地球|地理|海洋|森林|河流|数学|历史|文化|文学|艺术|音乐|绘画|建筑|哲学|心理|美食|鸟|花|鱼|树|昆虫|生态|医学|生理|语言|太阳|行星|星系'
)
_WIKI_CITE_RE = re.compile(r'\[(?:注\s*)?\d+\]|\[来源请求\]|\[谁？\]|\[何时？\]|\[需要解释\]')
_NOISY_SYM_RE = re.compile(r'[↓→★■●※◆｜]')

_POSITIVE_KEYWORDS = (
    '自然', '科学', '宇宙', '星空', '地球', '海洋', '森林', '河流', '动物', '植物',
    '鸟', '花', '春天', '秋天', '冬天', '夏天', '生命', '进化', '细胞', '基因',
    '物理', '化学', '天文', '地理', '历史', '文化', '文学', '散文', '诗歌', '艺术',
    '音乐', '绘画', '哲学', '心理', '记忆', '语言', '思考', '故事', '阅读', '书',
    '发现', '实验', '观察', '研究', '探索', '世界', '人间', '时光', '岁月', '风景',
    '山水', '太阳', '月亮', '雨水', '风', '云',
)


def _cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    cjk = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    return cjk / len(text)


def _digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    digits = sum(1 for c in text if c.isdigit())
    return digits / len(text)


def _is_menu_block(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 5:
        short = sum(1 for ln in lines if len(ln) < 16)
        if short / len(lines) > 0.45:
            return True
    return False


def _clean_text(text: str) -> str:
    text = _CC.convert(text or '')
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[ \t]+\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _passes_common_prose_filter(text: str, *, min_len: int, max_len: int, min_cjk: float = 0.68) -> bool:
    if len(text) < min_len or len(text) > max_len:
        return False
    if _cjk_ratio(text) < min_cjk:
        return False
    if _digit_ratio(text) > 0.04:
        return False
    if _BOILERPLATE_RE.search(text) or _MD_TABLE_RE.search(text):
        return False
    if _BAD_TOPIC_RE.search(text):
        return False
    if _NOISY_SYM_RE.search(text):
        return False
    if _is_menu_block(text):
        return False
    return True


def _fetch_literary_essays(session: requests.Session) -> list[tuple[str, str]]:
    print('[1/3] Fetching AJpaka/chinese-novel-dataset...', flush=True)
    r = session.get(NOVEL_URL, timeout=30)
    r.raise_for_status()
    raw = r.text.strip()
    if raw.startswith('['):
        rows = json.loads(raw)
    else:
        rows = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]

    docs: list[tuple[str, str]] = []
    prev_out = ''
    for row in rows:
        inp = _clean_text(str(row.get('input') or ''))
        out = _clean_text(str(row.get('output') or ''))
        # Deduplicate sliding-window overlap if `input` starts with previous `output` tail
        if prev_out and inp:
            tail = prev_out[-120:]
            pos = inp.find(tail[:60])
            if 0 <= pos < 160:
                inp = inp[pos + len(tail[:60]):].lstrip()
            elif inp[:60] in prev_out:
                # Skip duplicated lead sentence
                idx = prev_out.find(inp[:60])
                overlap_len = len(prev_out) - idx
                if overlap_len > 40 and inp.startswith(prev_out[idx:]):
                    inp = inp[overlap_len:].lstrip()
        prev_out = out
        combined = '\n'.join(p for p in (inp, out) if p).strip()
        if _passes_common_prose_filter(combined, min_len=150, max_len=8000, min_cjk=0.60):
            docs.append(('ajpaka_essay', combined))
    print(f'  -> literary essays accepted: {len(docs)}', flush=True)
    return docs


def _fetch_wikipedia_science(session: requests.Session) -> list[tuple[str, str]]:
    print('[2/3] Fetching fjcanyue/wikipedia-zh-cn (popular science & culture)...', flush=True)
    docs: list[tuple[str, str]] = []
    total_bytes = 0
    offset = 0
    batch_len = 100

    while total_bytes < TARGET_WIKI_BYTES and offset < MAX_WIKI_OFFSET:
        resp = None
        for attempt in range(5):
            try:
                r = session.get(
                    WIKI_API,
                    params=dict(dataset=WIKI_DATASET, config='default', split='train',
                                offset=offset, length=batch_len),
                    timeout=20,
                )
                if r.status_code == 200:
                    resp = r
                    break
                if r.status_code == 429:
                    time.sleep(3.0 * (attempt + 1))
                    continue
            except Exception:
                pass
            time.sleep(1.5 * (attempt + 1))
        if resp is None:
            print(f'  [WARN] wiki API stopped early at offset={offset}', flush=True)
            break
        rows = resp.json().get('rows', [])
        if not rows:
            break
        offset += len(rows)

        for item in rows:
            if item.get('truncated_cells'):
                continue
            row = item.get('row') or {}
            title = _clean_text(str(row.get('title') or ''))
            tags = _clean_text(str(row.get('tags') or ''))
            body = _clean_text(str(row.get('text') or ''))
            body = _WIKI_CITE_RE.sub('', body)
            if not title or len(body) < 400:
                continue
            if re.match(r'^\d{1,4}年', title) or '列表' in title:
                continue
            if _WIKI_EXCLUDE_RE.search(title) or _WIKI_EXCLUDE_RE.search(tags) or _WIKI_EXCLUDE_RE.search(body[:300]):
                continue
            # Prefer science/nature/culture/history/art/humanities topics
            if not (_WIKI_PREFER_RE.search(tags) or _WIKI_PREFER_RE.search(title) or _WIKI_PREFER_RE.search(body[:400])):
                continue
            if len(body) > 5200:
                cut = body[:5200].rfind('。')
                body = body[:cut + 1] if cut > 1200 else body[:5200]
            full = f'{title}\n{body}'.strip()
            if _passes_common_prose_filter(full, min_len=400, max_len=6000, min_cjk=0.62):
                docs.append(('wikipedia_zh_cn', full))
                total_bytes += len((full + '\n\n').encode('utf-8'))
                if total_bytes >= TARGET_WIKI_BYTES:
                    break
        if offset % 1000 == 0:
            print(f'  wiki offset={offset}: {len(docs)} docs ({total_bytes / 1024 / 1024:.2f} MiB)', flush=True)
        time.sleep(0.15)

    print(f'  -> wikipedia science/culture accepted: {len(docs)} ({total_bytes / 1024 / 1024:.2f} MiB)', flush=True)
    return docs


def _fetch_fineweb_edu_zh(session: requests.Session) -> list[tuple[str, str]]:
    print('[3/3] Fetching opencsg/Fineweb-Edu-Chinese-V2.1 (4_5 prose/science)...', flush=True)
    docs: list[tuple[str, str]] = []
    total_bytes = 0
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    for shard in FW_EDU_SHARDS:
        if total_bytes >= TARGET_FW_BYTES:
            break
        url = f'https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/{shard}'
        local_pq = TMP_DIR / shard.replace('/', '_')
        try:
            with session.get(url, stream=True, timeout=45) as r:
                r.raise_for_status()
                with local_pq.open('wb') as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            table = pq.read_table(local_pq, columns=['text'])
            kept_shard = 0
            for raw_val in table['text'].to_pylist():
                if not isinstance(raw_val, str):
                    continue
                txt = _clean_text(raw_val)
                if not _passes_common_prose_filter(txt, min_len=280, max_len=6000, min_cjk=0.68):
                    continue
                hits = sum(1 for kw in _POSITIVE_KEYWORDS if kw in txt)
                if hits < 2:
                    continue
                docs.append(('fineweb_edu_zh_4_5', txt))
                total_bytes += len((txt + '\n\n').encode('utf-8'))
                kept_shard += 1
                if total_bytes >= TARGET_FW_BYTES:
                    break
            print(f'  shard {shard}: kept {kept_shard} -> cum {total_bytes / 1024 / 1024:.2f} MiB', flush=True)
            del table
        finally:
            try:
                local_pq.unlink()
            except OSError:
                pass

    print(f'  -> Fineweb-Edu-Chinese accepted: {len(docs)} ({total_bytes / 1024 / 1024:.2f} MiB)', flush=True)
    return docs


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.verify = certifi.where()
    session.headers.update({'User-Agent': 'MengLi-Corpus-Builder/1.0'})

    try:
        all_items: list[tuple[str, str]] = []
        all_items.extend(_fetch_literary_essays(session))
        all_items.extend(_fetch_wikipedia_science(session))
        all_items.extend(_fetch_fineweb_edu_zh(session))
    finally:
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    # Deduplicate by SHA-256 and deterministically interleave genres
    seen: set[str] = set()
    deduped: list[tuple[str, bytes, str]] = []
    for src, txt in all_items:
        doc_bytes = (txt + '\n\n').encode('utf-8')
        digest = hashlib.sha256(doc_bytes).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        deduped.append((src, doc_bytes, digest))

    rng = random.Random(20261125)
    rng.shuffle(deduped)

    train_chunks: list[bytes] = []
    val_chunks: list[bytes] = []
    per_source_counts: dict[str, int] = {}
    per_source_bytes: dict[str, int] = {}
    train_texts: list[str] = []

    for src, doc_bytes, digest in deduped:
        per_source_counts[src] = per_source_counts.get(src, 0) + 1
        per_source_bytes[src] = per_source_bytes.get(src, 0) + len(doc_bytes)
        if int(digest[:8], 16) % 32 == 0:
            val_chunks.append(doc_bytes)
        else:
            train_chunks.append(doc_bytes)
            train_texts.append(doc_bytes.decode('utf-8').strip())

    train_raw = b''.join(train_chunks)
    val_raw = b''.join(val_chunks)
    train_path = OUT_DIR / 'train.bin'
    val_path = OUT_DIR / 'validation.bin'
    train_path.write_bytes(train_raw)
    val_path.write_bytes(val_raw)

    manifest = dict(
        schema=1,
        content='Curated Simplified Chinese literary prose, popular science, nature, history & humanities (zero SFT prompts, zero politics/law/SEO)',
        sources={
            'ajpaka_essay': 'AJpaka/chinese-novel-dataset (instruction stripped, OpenCC t2s)',
            'wikipedia_zh_cn': 'fjcanyue/wikipedia-zh-cn (science/nature/culture/history filtered, OpenCC t2s)',
            'fineweb_edu_zh_4_5': 'opencsg/Fineweb-Edu-Chinese-V2.1 4_5 (strict prose/science cleanliness + affinity filter, OpenCC t2s)',
        },
        partition='SHA256(doc) mod 32 == 0 held out; exact SHA-256 deduplication; deterministic shuffle seed=20261125',
        documents_total=len(deduped),
        train_documents=len(train_chunks),
        validation_documents=len(val_chunks),
        per_source_counts=per_source_counts,
        per_source_mib={k: round(v / 1024 / 1024, 3) for k, v in per_source_bytes.items()},
        train_path=str(train_path),
        train_bytes=len(train_raw),
        train_sha256=hashlib.sha256(train_raw).hexdigest(),
        validation_path=str(val_path),
        validation_bytes=len(val_raw),
        validation_sha256=hashlib.sha256(val_raw).hexdigest(),
    )
    (OUT_DIR / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    print('\n=== CHINESE PROSE & SCIENCE CORPUS BUILT ===', flush=True)
    print(f'  total docs={len(deduped)} (train={len(train_chunks)}, val={len(val_chunks)}) in {time.perf_counter()-t0:.1f}s', flush=True)
    print(f'  train={len(train_raw)/1024/1024:.2f} MiB ({manifest["train_sha256"][:12]}) | val={len(val_raw)/1024:.1f} KiB', flush=True)
    print(f'  per_source_counts={per_source_counts}', flush=True)
    print(f'  per_source_mib={manifest["per_source_mib"]}', flush=True)
    print('\n--- 10 Evenly-Spaced Sample Excerpts from train.bin ---', flush=True)
    for k in range(10):
        idx = (k * len(train_texts)) // 10
        excerpt = train_texts[idx][:180].replace('\n', ' ')
        print(f'  [{idx:4d}] {excerpt}', flush=True)


if __name__ == '__main__':
    main()
