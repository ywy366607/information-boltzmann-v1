"""Disk-backed natural-text and multi-source dialogue streams."""
from __future__ import annotations
from bisect import bisect_right
import hashlib
import json
import re
import zlib
from pathlib import Path
import numpy as np
from scripts.ib_local.body_mirror import clean_utf8_excerpt
from scripts.ib_local.world_source import truncate_utf8_safe


class SidecarCorpusStream:
    """Contiguous UTF-8 sidecar storybook (e.g., Chinese corpus) with exact cursor, seen mask & keyword navigation."""

    def __init__(self, path: str | Path, *, cursor: int = 0, source_name: str = 'chinese_storybook'):
        self.path = Path(path).resolve()
        self.source_name = str(source_name or 'chinese_storybook')
        raw = self.path.read_bytes()
        if len(raw) < 2048:
            raise ValueError(f'sidecar corpus too small ({len(raw)} bytes): {self.path}')
        self._raw_bytes = raw
        self.data = np.frombuffer(raw, dtype=np.uint8)
        self.seen = np.zeros(len(self.data), dtype=bool)
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.cursor = int(cursor) % len(self.data)
        self.sections = self._load_sections()
        self._section_starts = [section['start'] for section in self.sections]
        self.hybrid_index = None
        idx_prefix = self.path.parent / 'hybrid_gemma2_index'
        if idx_prefix.with_suffix('.npz').exists() and idx_prefix.with_suffix('.json').exists():
            try:
                from scripts.ib_local.book_semantic_index import HybridBookIndex
                cand_idx = HybridBookIndex.load(idx_prefix, raw)
                if not cand_idx.corpus_sha256 or cand_idx.corpus_sha256 == self.sha256:
                    self.hybrid_index = cand_idx
            except Exception:
                self.hybrid_index = None

    def _load_sections(self):
        index = self.path.with_suffix('.sections.json')
        if not index.exists():
            return []
        manifest = json.loads(index.read_text(encoding='utf-8'))
        sections = manifest['sections']
        if manifest['sha256'] != self.sha256 or not sections:
            raise ValueError('reading sections must identify this edition')
        end = 0
        for section in sections:
            start, stop = section['start'], section['end']
            if start != end or not start < stop <= len(self.data):
                raise ValueError('reading sections must partition the edition')
            self._raw_bytes[start:stop].decode('utf-8')
            end = stop
        if end != len(self.data):
            raise ValueError('reading sections must cover the edition')
        return sections

    def section_at(self, start):
        if self.sections:
            return self.sections[bisect_right(self._section_starts, start) - 1]
        return None

    def section_metadata(self, start):
        section = self.section_at(start)
        return {} if section is None else dict(book_edition=self.sha256,
            book_section=section['id'], book_section_title=section['title'])

    def passage(self, start: int, budget: int):
        """A contiguous passage of this edition without touching a reader's cursor or exposure."""
        start = self._align_utf8_start(start)
        raw = self._raw_bytes
        section = self.section_at(start)
        boundary = len(raw) if section is None else section['end']
        end = min(boundary, start + budget)
        while end < len(raw) and end > start and raw[end] & 0xC0 == 0x80:
            end -= 1
        if end < boundary:
            passage = raw[start:end]
            for delimiter in (b'\n', b'. ', b' '):
                split = passage.rfind(delimiter)
                if split >= 0 and passage[:split].strip():
                    end = start + split + len(delimiter)
                    break
        return start, end

    def state_dict(self):
        packed = np.packbits(self.seen).tobytes()
        return dict(sha256=self.sha256, cursor=self.cursor, seen=zlib.compress(packed).hex())

    def restore_position(self, saved, legacy_cursor):
        if saved is None:
            self.seen.fill(False)
            self.cursor = int(legacy_cursor or 0) % len(self.data)
            return
        if saved['sha256'] != self.sha256:
            self.cursor = 0
            self.seen.fill(False)
            return
        bits = zlib.decompress(bytes.fromhex(saved['seen']))
        if len(bits) != (len(self.data) + 7) // 8:
            raise ValueError('invalid exposure bitmap for this corpus')
        self.seen[:] = np.unpackbits(np.frombuffer(bits, dtype=np.uint8), count=len(self.data))
        self.cursor = int(saved['cursor']) % len(self.data)

    def _align_utf8_start(self, pos: int) -> int:
        """Advance past at most 3 UTF-8 continuation bytes (0x80..0xBF) so slices never split a character."""
        n = len(self.data)
        p = int(pos) % n
        for _ in range(3):
            if 0x80 <= int(self.data[p]) < 0xC0:
                p = (p + 1) % n
            else:
                break
        return p

    @staticmethod
    def _incomplete_utf8_tail_len(arr: np.ndarray) -> int:
        """Return number of trailing bytes (0..3) forming an incomplete UTF-8 sequence."""
        n = len(arr)
        if n == 0:
            return 0
        k = 0
        while k < 3 and k < n and 0x80 <= int(arr[n - 1 - k]) < 0xC0:
            k += 1
        if k == n:
            return k
        lead = int(arr[n - 1 - k])
        if lead < 0x80:
            return 0 if k == 0 else k
        if (lead & 0xE0) == 0xC0:
            expected = 2
        elif (lead & 0xF0) == 0xE0:
            expected = 3
        elif (lead & 0xF8) == 0xF0:
            expected = 4
        else:
            return k + 1
        actual = k + 1
        return actual if actual < expected else 0

    def _slice_from(self, start: int, response_bytes: int, holdout_bytes: int) -> tuple[np.ndarray, np.ndarray, int, int, int]:
        response_bytes = int(response_bytes)
        holdout_bytes = int(holdout_bytes)
        total = response_bytes + holdout_bytes
        n = len(self.data)
        start = self._align_utf8_start(start)
        section = self.section_at(start)
        offsets = ((start + np.arange(total)) % n if section is None
                   else np.arange(start, min(start + total, section['end'])))
        buf = self.data[offsets].copy()
        tail = self._incomplete_utf8_tail_len(buf)
        used = len(buf) - tail
        # Padding is not exposure to any corpus byte. Preserve the leading
        # byte of a split character for the next normal-sized window.
        if tail and section is not None:
            buf = buf[:used]
        elif tail:
            buf[used:] = ord('\n')
        # Later laps in this same read revisit bytes exposed on its first lap.
        prior = self.seen[offsets[:used]]
        prior[n:] = True
        prior_resp = int(prior[:response_bytes].sum())
        prior_hold = int(prior[response_bytes:].sum())
        self.seen[offsets[:used]] = True
        self.cursor = (start + used) % n
        resp_arr = buf[:response_bytes] if response_bytes > 0 else np.empty((0,), dtype=np.uint8)
        return resp_arr, buf[response_bytes:], start, prior_resp, prior_hold

    def _read_at(self, start, response_bytes, holdout_bytes, *, anchor=None, advance=True, **retrieval):
        if response_bytes < 0 or holdout_bytes < 1:
            raise ValueError('non-negative response and positive holdout lengths required')
        cursor = self.cursor
        resp, cont, actual_start, prior_resp, prior_hold = self._slice_from(start, response_bytes, holdout_bytes)
        if not advance:
            self.cursor = cursor
        info = dict(
            start=int(actual_start), anchor=int(actual_start if anchor is None else anchor),
            match=int(anchor is not None), navigation_response_bytes=len(resp),
            response_previously_seen_bytes=prior_resp, holdout_previously_seen_bytes=prior_hold,
            holdout_position_fresh=(prior_hold == 0), source=self.source_name,
            sidecar_corpus=self.path.name, sidecar_cursor=int(self.cursor),
            **self.section_metadata(actual_start), **retrieval,
        )
        return resp, cont, info

    def take_ambient(self, response_bytes: int, holdout_bytes: int) -> tuple[np.ndarray, np.ndarray, dict]:
        return self._read_at(self.cursor, response_bytes, holdout_bytes)

    def take(self, utterance: bytes, response_bytes: int, holdout_bytes: int, *,
             section_hint=None) -> tuple[np.ndarray, np.ndarray, dict]:
        """Address this edition by hybrid retrieval or a lexical match."""
        query_text = clean_utf8_excerpt(utterance, max_chars=96) if utterance else ''
        if self.sections:
            from scripts.ib_local.book_semantic_index import extract_lexical_terms
            terms = {term.lower() for term in extract_lexical_terms(query_text)}
            origin = bisect_right(self._section_starts, self.cursor) - 1
            best_score, match, words = (0, False, 0), None, set()
            for i, section in enumerate(self.sections):
                hinted = section['id'] == section_hint
                content = self._raw_bytes[section['start']:section['end']].decode('utf-8')
                shared = terms.intersection(re.findall(r"\b\w+\b", content.lower()))
                score = len(shared), hinted, -abs(i-origin)
                if (shared or hinted) and (match is None or score > best_score):
                    best_score, match, words = score, section, shared
            if match is None:
                return self.take_ambient(response_bytes, holdout_bytes)
            return self._read_at(match['start'], response_bytes, holdout_bytes,
                anchor=match['start'], advance=False, matched_term=' '.join(sorted(words)),
                retrieval_method='section_reference' if match['id'] == section_hint else 'section_terms')

        if query_text and self.hybrid_index is not None:
            hit = self.hybrid_index.search(query_text, cursor=self.cursor)
            if hit is not None:
                return self._read_at(
                    int(hit['start']), response_bytes, holdout_bytes, anchor=hit['start'],
                    matched_term=str(hit.get('matched_term') or ''),
                    retrieval_method=str(hit.get('method') or 'hybrid_gemma2_emeans_idf'),
                    retrieval_score=float(hit.get('score', 0.0)),
                    retrieval_semantic_cos=float(hit.get('semantic_cos', 0.0)),
                )
            return self.take_ambient(response_bytes, holdout_bytes)

        # Fallback lexical search (when no prebuilt index exists): slide over ALL 2-4 char
        # CJK n-grams & 3+ char English words — NEVER search noisy single characters!
        from scripts.ib_local.book_semantic_index import extract_lexical_terms
        candidates = extract_lexical_terms(query_text) if query_text else []

        hit_pos = -1
        matched_term = ''
        n = len(self._raw_bytes)
        search_from = (self.cursor + 1) % n
        for term in candidates[:12]:
            needle = term.encode('utf-8')
            pos = self._raw_bytes.find(needle, search_from)
            if pos < 0:
                pos = self._raw_bytes.find(needle, 0, search_from)
            if pos >= 0:
                hit_pos = pos
                matched_term = term
                break

        if hit_pos >= 0:
            section = self.section_at(hit_pos)
            win_start = max(0 if section is None else section['start'], hit_pos - 96)
            prefix = self._raw_bytes[win_start:hit_pos]
            nl = prefix.rfind(b'\n')
            dot = prefix.rfind('。'.encode('utf-8'))
            if nl >= 0:
                start = win_start + nl + 1
            elif dot >= 0:
                start = win_start + dot + 3
            else:
                start = hit_pos
            return self._read_at(start, response_bytes, holdout_bytes, anchor=hit_pos,
                                 matched_term=matched_term, retrieval_method='sliding_ngram_fallback')
        return self.take_ambient(response_bytes, holdout_bytes)


class PrivateReading:
    """The caregiver's position in a shared edition, independent of the learner's cursor."""

    def __init__(self, book, *, reunion_pending):
        if book is None:
            raise ValueError('separate bookmarks require a disk-backed English book')
        self.book = book
        self.bookmark = None
        self.reunion_pending = reunion_pending

    def advance(self):
        if self.bookmark is None:
            start = self.book.cursor
            if not getattr(self.book, 'sections', ()):
                _, start = self.book.passage(start, 512)
        else:
            start = self.bookmark['end']
        start, end = self.book.passage(start, 512)
        self.bookmark = dict(edition=self.book.sha256, start=start, end=end)

    def current(self):
        if self.bookmark is None:
            self.advance()
        mark = self.bookmark
        return self.book.data[mark['start']:mark['end']].tobytes(), dict(mark)

    def state_dict(self):
        return dict(mother_bookmark=dict(self.bookmark) if self.bookmark else None,
                    reading_reunion_pending=self.reunion_pending)

    def restore(self, state):
        mark = state.get('mother_bookmark')
        if mark is not None:
            if mark['edition'] != self.book.sha256:
                return
            if not 0 <= mark['start'] < mark['end'] <= len(self.book.data):
                raise ValueError('saved mother bookmark outside the book')
        self.bookmark = dict(mark) if mark else None
        self.reunion_pending = bool(state.get('reading_reunion_pending', self.reunion_pending))


class MultiSourceEventStream:
    """Unified multi-source event stream over the single UTF-8 Membrane.

    Reads structured JSONL multi-speaker records (e.g., large-scale offline bilingual
    natural dialogues) and emits exact byte-level `source_transitions` and
    `envelope_mask_spans`:
      - Every speaker/source header (`妈妈：`, `爸爸：`, `[在场] ...\\n`, etc.) enters
        the 32-layer GDN state in full while being masked out of BOTH neural LM loss
        and Fast Table writes.
      - Every spoken body byte and turn-ending newline is learned normally (`score_mask=1`).
      - Strictly marked `is_action_consequence=False` so observational streams are NEVER
        conflated with the consequences of MengLi's own actions.
    """

    def __init__(self, path: str | Path, *, cursor: int = 0, source_name: str = 'chinese_storybook'):
        self.path = Path(path).resolve()
        self.source_name = str(source_name or 'chinese_storybook')
        if not self.path.exists():
            raise FileNotFoundError(f'multi-source event corpus not found: {self.path}')
        # Store only lightweight byte offsets (~128 KB for 16k scenes instead of ~300 MB of Python dicts).
        offsets: list[int] = []
        digest = hashlib.sha256()
        with self.path.open('rb') as f:
            while True:
                pos = f.tell()
                raw_line = f.readline()
                if not raw_line:
                    break
                digest.update(raw_line)
                if raw_line.strip():
                    offsets.append(pos)
        if not offsets:
            raise ValueError(f'multi-source event corpus has no valid scenes: {self.path}')
        self.sha256 = digest.hexdigest()
        self._offsets = offsets
        self.scene_count = len(offsets)
        self.cursor = int(cursor) % self.scene_count

    @property
    def scenes(self) -> list[int]:
        """Lightweight length-compatible view (`len(stream.scenes)` without holding parsed dicts in RAM)."""
        return self._offsets

    def _read_scene(self, index: int) -> dict | None:
        pos = self._offsets[int(index) % self.scene_count]
        with self.path.open('rb') as f:
            f.seek(pos)
            raw_line = f.readline()
        line = raw_line.decode('utf-8', errors='replace').strip()
        if not line:
            return None
        obj = json.loads(line)
        turns = obj.get('turns')
        return obj if isinstance(turns, list) and turns else None

    @staticmethod
    def _format_header(speaker: str) -> str:
        s = str(speaker).strip()
        if not s:
            return ''
        if s.startswith('工具:') or s.startswith('tool:'):
            return f'[{s}] '
        return f'{s}：'

    @staticmethod
    def _speaker_object_id(turn: dict) -> str:
        oid = turn.get('id') or turn.get('speaker_id')
        if isinstance(oid, str) and oid.strip():
            return oid.strip()
        sp = str(turn.get('speaker', '')).strip()
        if sp in ('妈妈', 'Mom', 'Mother', 'mother'):
            return 'mother'
        if sp in ('爸爸', 'Dad', 'Father', 'parent'):
            return 'parent'
        if sp.startswith('工具:'):
            return 'tool:' + sp.split(':', 1)[1].strip()
        if sp.startswith('tool:'):
            return sp
        return sp or 'unknown'

    @staticmethod
    def _infer_addressee_id(turn: dict, participants: list[str], speaker_id: str) -> str:
        explicit = turn.get('addressee_id') or turn.get('addressee')
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        others = [p for p in participants if p != speaker_id]
        if len(others) == 1:
            return others[0]
        return 'all' if others else 'observer'

    def _encode_scene(self, scene: dict) -> tuple[bytes, list[tuple[int, int]], list[dict], list[tuple[str, bytes]]]:
        buf = bytearray()
        spans: list[tuple[int, int]] = []
        transitions: list[dict] = []
        observed: list[tuple[str, bytes]] = []
        turns = scene.get('turns', [])
        participants: list[str] = []
        for t in turns:
            oid = self._speaker_object_id(t)
            if oid not in participants:
                participants.append(oid)

        roster = scene.get('roster')
        if isinstance(roster, str) and roster.strip():
            start = len(buf)
            buf.extend((roster.strip() + '\n').encode('utf-8'))
            spans.append((start, len(buf)))
            transitions.append(dict(
                offset=start,
                speaker_id='umwelt',
                addressee_id='mengli',
                mask_start=start,
                mask_end=len(buf),
            ))
        for turn in turns:
            text = str(turn.get('text', '')).strip()
            if not text:
                continue
            oid = self._speaker_object_id(turn)
            addr = self._infer_addressee_id(turn, participants, oid)
            header = self._format_header(turn.get('speaker', ''))
            hs = len(buf)
            if header:
                buf.extend(header.encode('utf-8'))
                he = len(buf)
                spans.append((hs, he))
            else:
                he = hs
            transitions.append(dict(
                offset=hs,
                speaker_id=oid,
                addressee_id=addr,
                mask_start=hs,
                mask_end=he,
            ))
            body_b = (text + '\n').encode('utf-8')
            buf.extend(body_b)
            if oid != 'unknown':
                observed.append((oid, body_b))
        return bytes(buf), spans, transitions, observed

    def take_ambient(self, response_bytes: int, holdout_bytes: int) -> tuple[np.ndarray, np.ndarray, dict]:
        if response_bytes < 1 or holdout_bytes < 1:
            raise ValueError('positive response and holdout lengths required')
        total = int(response_bytes + holdout_bytes)
        buf = bytearray()
        spans: list[tuple[int, int]] = []
        transitions: list[dict] = []
        observed: list[tuple[str, bytes]] = []
        scene_names: list[str] = []
        start_cursor = int(self.cursor)

        guard = 0
        while len(buf) < total and guard < self.scene_count * 4 + 4:
            guard += 1
            sc = self._read_scene(self.cursor)
            self.cursor = (self.cursor + 1) % self.scene_count
            if sc is None:
                continue
            sc_bytes, sc_spans, sc_trans, sc_obs = self._encode_scene(sc)
            if not sc_bytes:
                continue
            offset = len(buf)
            scene_names.append(str(sc.get('scene', 'dialogue')))
            for s, e in sc_spans:
                spans.append((offset + s, offset + e))
            for tr in sc_trans:
                transitions.append(dict(
                    offset=offset + int(tr['offset']),
                    speaker_id=tr['speaker_id'],
                    addressee_id=tr['addressee_id'],
                    mask_start=offset + int(tr['mask_start']),
                    mask_end=offset + int(tr['mask_end']),
                ))
            buf.extend(sc_bytes)
            observed.extend(sc_obs)

        raw = truncate_utf8_safe(bytes(buf), total)
        if len(raw) < total:
            raw = raw + (b'\n' * (total - len(raw)))
        clipped_spans = [(s, min(e, total)) for s, e in spans if s < total and min(e, total) > s]
        clipped_trans = [
            dict(
                offset=int(tr['offset']),
                speaker_id=str(tr['speaker_id']),
                addressee_id=str(tr['addressee_id']),
                mask_start=int(tr['mask_start']),
                mask_end=min(int(tr['mask_end']), total),
            )
            for tr in transitions
            if int(tr['offset']) < total
        ]
        primary_speaker = next(
            (t['speaker_id'] for t in clipped_trans if t['speaker_id'] != 'umwelt'),
            'multi',
        )
        primary_addressee = next(
            (t['addressee_id'] for t in clipped_trans if t['speaker_id'] != 'umwelt'),
            'observer',
        )
        arr = np.frombuffer(raw, dtype=np.uint8).copy()
        resp = arr[:response_bytes]
        cont = arr[response_bytes:total]
        info = dict(
            source='observational_dialogue',
            dialogue_corpus=self.path.name,
            dialogue_start_cursor=start_cursor,
            dialogue_cursor=int(self.cursor),
            dialogue_scenes=scene_names,
            speaker_id=primary_speaker,
            addressee_id=primary_addressee,
            is_action_consequence=False,
            source_transitions=clipped_trans,
            envelope_mask_spans=clipped_spans,
            observed_speakers=observed,
            navigation_response_bytes=int(len(resp)),
        )
        return resp, cont, info
