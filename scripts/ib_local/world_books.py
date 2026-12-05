"""Book editions, sequential and addressed reading, and checkpointed reader position."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from scripts.ib_local.world_streams import SidecarCorpusStream


class WorldBooks:
    """Route reads to an edition. The event ledger separately records actual consumption."""

    def __init__(self, base, *, english_corpus, chinese_corpus):
        self.base = base
        self.english = SidecarCorpusStream(english_corpus, source_name='text') if english_corpus is not None else None
        self.chinese = SidecarCorpusStream(chinese_corpus) if chinese_corpus is not None else None
        self.source = 'text'
        self.page = bytearray()
        self.page_cap = 2048
        self._base_hybrid_index = None
        self._base_hybrid_offset = 0
        self._base_hybrid_checked = False

    def remember(self, *pieces):
        for piece in pieces:
            self.page.extend(bytes(piece))
        if len(self.page) > self.page_cap:
            del self.page[:-self.page_cap]

    def _select(self, source):
        if self.source != source:
            self.page.clear()
        self.source = source

    def _read_base(self, query, response_bytes, holdout_bytes):
        if response_bytes == 0:
            return self._take_base_zero_response(holdout_bytes)
        return self.base.take(query, response_bytes, holdout_bytes)

    def read(self, response_bytes, holdout_bytes, *, source=None):
        """Continue the active edition, or open the edition selected by the reading schedule."""
        source = self.source if source is None else source
        stream = self.chinese if source == 'chinese_storybook' and self.chinese is not None else self.english
        response_bytes = max(0, int(response_bytes))
        if stream is None:
            page = self._read_base(b'', response_bytes, holdout_bytes)
        else:
            page = stream.take_ambient(response_bytes, holdout_bytes)
        self._select('chinese_storybook' if stream is not None and stream is self.chinese else 'text')
        return page

    def navigate(self, query_bytes, query_clean, response_bytes, holdout_bytes):
        """Look up an address while retaining the active language for ambiguous short cues."""
        use_chinese = self.chinese is not None and (
            re.search(r'[\u4e00-\u9fff]', query_clean or '') or
            (self.source == 'chinese_storybook' and sum('a' <= ch.lower() <= 'z' for ch in query_clean) < 4)
        )
        stream = self.chinese if use_chinese else self.english
        if stream is None:
            page = self._navigate_base_hybrid(query_clean, response_bytes, holdout_bytes)
            if page is None:
                page = self._read_base(query_bytes, response_bytes, holdout_bytes)
        else:
            page = stream.take(query_bytes, response_bytes, holdout_bytes)
        self._select('chinese_storybook' if use_chinese else 'text')
        return page

    def _editions(self):
        return (('english', self.english, 'english_sidecar_cursor'),
                ('chinese', self.chinese, 'sidecar_cursor'))

    def state_dict(self):
        return dict(shared_page_hex=self.page.hex(), last_book_source=self.source,
                    book_streams={name: stream.state_dict() for name, stream, _ in self._editions()
                                  if stream is not None})

    def restore(self, state):
        self.page[:] = bytes.fromhex(state.get('shared_page_hex', ''))
        self.source = str(state.get('last_book_source', 'text'))
        editions = state.get('book_streams', {})
        for name, stream, legacy_cursor in self._editions():
            if stream is not None:
                saved = editions.get(name)
                stream.restore_position(saved, state.get(legacy_cursor))
                if saved and saved['sha256'] != stream.sha256:
                    self.page.clear()

    def reconcile_legacy_edition(self, previous_path, state):
        """Older checkpoints carry a cursor and an external filename instead of an edition digest."""
        if ('book_streams' not in state and self.english is not None and previous_path
                and Path(previous_path).resolve() != self.english.path):
            self.english.restore_position(None, 0)
            self.page.clear()

    def _take_base_at(self, inner, start, response_bytes, holdout_bytes, *, moved, **retrieval):
        """Commit one contiguous read to the inherited world's exposure map and cursor."""
        split = start + response_bytes
        end = split + holdout_bytes
        prior_resp = int(inner.seen[start:split].sum())
        prior_hold = int(inner.seen[split:end].sum())
        inner.seen[start:end] = True
        inner.cursor = end
        if hasattr(inner, 'anchor'):
            inner.anchor = start
        if hasattr(inner, 'offset'):
            size = end - start
            inner.offset = size % max(1, int(getattr(inner, 'window', size)))
        if moved and hasattr(inner, 'moves'):
            inner.moves += 1
        response = inner.data[start:split].copy()
        continuation = inner.data[split:end].copy()
        return response, continuation, dict(
            start=start, anchor=start, match=int(moved), navigation_response_bytes=len(response),
            response_previously_seen_bytes=prior_resp, holdout_previously_seen_bytes=prior_hold,
            holdout_position_fresh=(prior_hold == 0), source='matched' if moved else 'topic', **retrieval,
        )

    def _take_base_zero_response(self, holdout_bytes):
        inner = getattr(self.base, 'base', self.base)
        if (isinstance(getattr(inner, 'data', None), np.ndarray)
                and isinstance(getattr(inner, 'seen', None), np.ndarray) and hasattr(inner, 'cursor')):
            start = int(inner.cursor)
            if start + holdout_bytes > len(inner.data):
                start = 0
            return self._take_base_at(inner, start, 0, holdout_bytes, moved=False)
        # A legacy provider exposing only take() requires a nonempty response request.
        _, cont, info = self.base.take(b'', 1, holdout_bytes)
        return np.empty((0,), dtype=np.uint8), cont, dict(info, navigation_response_bytes=0)

    def _ensure_base_hybrid_index(self):
        """Lazily attach a prebuilt HybridBookIndex for the English natural-text book if present."""
        if self._base_hybrid_checked:
            return self._base_hybrid_index
        self._base_hybrid_checked = True
        inner = getattr(self.base, 'base', self.base)
        data = getattr(inner, 'data', None)
        if not isinstance(data, np.ndarray) or len(data) < 65536 or not hasattr(inner, 'seen'):
            return None
        manifest = getattr(self.base, 'source_manifest', None)
        train_path = None
        if isinstance(manifest, dict) and manifest.get('train_path'):
            train_path = Path(manifest['train_path'])
        else:
            cand = Path(__file__).resolve().parents[2] / 'data' / 'cgb_natural_text_20261115' / 'train.bin'
            if cand.exists():
                train_path = cand
        if train_path is None or not train_path.exists():
            return None
        idx_prefix = train_path.parent / 'hybrid_gemma2_index'
        if not (idx_prefix.with_suffix('.npz').exists() and idx_prefix.with_suffix('.json').exists()):
            return None
        try:
            raw_train = train_path.read_bytes()
            if len(data) >= len(raw_train):
                tail = data[-len(raw_train):].tobytes()
                if hashlib.sha256(tail).hexdigest() == hashlib.sha256(raw_train).hexdigest():
                    from scripts.ib_local.book_semantic_index import HybridBookIndex
                    self._base_hybrid_index = HybridBookIndex.load(idx_prefix, raw_train)
                    self._base_hybrid_offset = int(len(data) - len(raw_train))
        except Exception:
            self._base_hybrid_index = None
        return self._base_hybrid_index

    def _navigate_base_hybrid(self, query_clean: str, response_bytes: int, holdout_bytes: int):
        """Navigate the English book via Hybrid EmbeddingGemma-2 + e-means + IDF with noise gating."""
        idx = self._ensure_base_hybrid_index()
        if idx is None:
            return None
        inner = getattr(self.base, 'base', self.base)
        req = int(response_bytes) + int(holdout_bytes)
        cur_rel = max(0, int(getattr(inner, 'cursor', 0)) - self._base_hybrid_offset)
        hit = idx.search(query_clean, cursor=cur_rel)
        if hit is None:
            # Below relevance threshold (garbled/1-char noise) -> calm sequential read, zero random jump.
            resp, cont, info = self._read_base(b'', response_bytes, holdout_bytes)
            info = dict(info, match=0, retrieval_method='hybrid_gated_continue')
            return resp, cont, info
        start = self._base_hybrid_offset + int(hit['start'])
        n = int(len(inner.data))
        if start + req > n:
            start = max(self._base_hybrid_offset, n - req)
        return self._take_base_at(
            inner, start, response_bytes, holdout_bytes, moved=True,
            matched_term=str(hit.get('matched_term') or ''),
            retrieval_method=str(hit.get('method') or 'hybrid_gemma2_emeans_idf'),
            retrieval_score=float(hit.get('score', 0.0)),
            retrieval_semantic_cos=float(hit.get('semantic_cos', 0.0)),
        )
