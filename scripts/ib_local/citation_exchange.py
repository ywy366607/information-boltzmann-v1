"""A local v21 participant for finding and checking citations in a real corpus."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import re
import time


@dataclass(frozen=True)
class Article:
    address: str
    body: bytes
    digest: str


def load_articles(root, split):
    raw = (root / f'{split}.bin').read_bytes()
    result = []
    for line in (root / 'documents.jsonl').read_text(encoding='utf-8').splitlines():
        record = json.loads(line)
        if record['split'] != split:
            continue
        start = record['start']
        body = raw[start:start + record['bytes']]
        digest = record['sha256']
        if hashlib.sha256(body).hexdigest() != digest:
            raise ValueError(f'corpus offset or digest mismatch at row {record["row"]}')
        result.append(Article(record['url'], body, digest))
    return result


def words(raw):
    return re.findall(rb"[A-Za-z]+", raw.lower())


class CitationDesk:
    """The index sees public articles and the received message only."""

    def __init__(self, articles):
        self.articles = articles
        self.postings = defaultdict(list)
        for index, article in enumerate(articles):
            for word in set(words(article.body)):
                self.postings[word].append(index)
        self.calls = self.postings_read = 0
        self.seconds = 0.

    def __call__(self, message):
        start = time.perf_counter()
        votes = Counter()
        for word in set(words(message.encode('utf-8'))):
            matches = self.postings.get(word, ())
            self.postings_read += len(matches)
            weight = math.log1p(len(self.articles) / max(1, len(matches)))
            for index in matches:
                votes[index] += weight
        self.calls += 1
        # Corpus order resolves ties independently of the requested source.
        reply = self.articles[min(votes, key=lambda i: (-votes[i], i))].address if votes else 'No match.'
        self.seconds += time.perf_counter() - start
        return reply


def check_source(shelf, passage, address):
    """Open the suggested source first, then search remaining articles in order."""
    address = address.strip()
    suggested = [a for a in shelf if a.address == address]
    order = suggested + [a for a in shelf if a.address != address]
    read_bytes = 0
    for count, article in enumerate(order, 1):
        read_bytes += len(article.body)
        if passage in article.body:
            return article.digest, count, read_bytes
    raise ValueError('no source for this passage on the shelf')


def passages(article):
    tokens = list(re.finditer(rb"\S+", article.body))
    if len(tokens) < 32:
        return None
    def extract(at):
        return article.body[tokens[at].start():tokens[at + 7].end()]
    early, later = extract(len(tokens) // 4), extract(len(tokens) * 3 // 4 - 1)
    if early == later or max(len(early), len(later)) > 192:
        return None
    return early, later


def quote_ranges(passage):
    """Offer the full observed passage and individual words from that passage."""
    return list(dict.fromkeys([(0, len(passage))] +
                              [m.span() for m in re.finditer(rb"[A-Za-z]+", passage)]))
