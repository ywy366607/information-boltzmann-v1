"""Interpret caregiver directives and dialogue cues before delivering world bytes."""
import re


_TERM_RE = re.compile(r'[a-z]{3,}|[\u4e00-\u9fff]{2,}')
_VOCAL_MOTHER_RE = re.compile(r'(妈妈|妈咪|^\s*(?:mama|mommy|mom)\b)', re.IGNORECASE)
_VOCAL_PARENT_RE = re.compile(r'(爸爸|爹地|^\s*(?:papa|daddy|dad)\b)', re.IGNORECASE)
_NAME_OPENING_RE = re.compile(r'^\s*(?:小?梦漓|meng\s*li)\b|^\s*小?梦漓', re.IGNORECASE)
_LEADING_STAGE_RE = re.compile(r'^\s*(?:[（(][^（）()]{1,24}[）)]|\*[^*\n]{1,30}\*)\s*')
_INLINE_STAGE_RE = re.compile(
    r'[（(][^（）()]{0,12}(?:笑|微笑|轻声|柔声|点头|眨眼|摸|抱|拍|叹|顿|看|指|摇|低声|温声|smile|laugh|chuckl|nod|gently|softly|whisper|hug|pat|warm)[^（）()]{0,12}[）)]|\*[^*\n]{1,30}\*',
    re.IGNORECASE,
)


def _interaction_label_zh(
    send_target: str | None,
    observe_target: str | None,
    child_vocal: bool,
    active_floor: str | None = None,
) -> str:
    """Honest Chinese description separating spoken output (`send_target`) from attention (`observe_target`)."""
    st = send_target or ('mother' if child_vocal and active_floor == 'mother' else 'none')
    ob = observe_target or (active_floor or 'book')
    if st == 'none' and ob == 'mother':
        return '自语，同时留意妈妈' if child_vocal else '看着妈妈听'
    if st == 'mother' and ob == 'mother':
        return '对妈妈说' if child_vocal else '看着妈妈'
    if st == 'mother' and ob == 'book':
        return '边看书边对妈妈说' if child_vocal else '和妈妈看书'
    if st == 'none' and ob == 'none':
        return '轻声自语' if child_vocal else '安静思考'
    if st == 'book' and ob == 'book':
        return '看书页'
    if st == 'none' and ob == 'book':
        return '自言自语看书' if child_vocal else '安静看书'
    return f'{st}→{ob}'


_MOTHER_QUIET_RE = re.compile(
    r'^\s*@?(?:安静陪伴|静静陪着|保持安静|quiet|silent)\s*[。！!,.，]*\s*$',
    re.IGNORECASE,
)
_MOTHER_QUIET_PREFIX_RE = re.compile(
    r'^\s*@(?:安静陪伴|静静陪着|保持安静|quiet|silent)\s*[:：]\s*(.+)$',
    re.IGNORECASE | re.DOTALL,
)
_MOTHER_BOOK_RE = re.compile(
    r'^\s*@(?:翻书|找书|书页|book)\s*[:：]\s*([^\s\n，。！？!?]{1,48})(?:[\s，,]+(.*))?$',
    re.IGNORECASE | re.DOTALL,
)
_MOTHER_PARENT_RE = re.compile(
    r'^\s*@(?:对爸爸|爸爸|dad|parent)\s*[:：]?\s*(.*)$',
    re.IGNORECASE | re.DOTALL,
)
_MOTHER_MENGLI_RE = re.compile(
    r'^\s*@(?:对梦漓|梦漓|mengli)\s*[:：]?\s*(.*)$',
    re.IGNORECASE | re.DOTALL,
)


def _strip_stage_directions(text: str) -> str:
    """Remove theatrical stage directions like `（轻声笑）`, `(smiles)`, `*chuckles*` before delivery."""
    cleaned = _LEADING_STAGE_RE.sub('', text)
    cleaned = _INLINE_STAGE_RE.sub('', cleaned)
    cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip()
    return cleaned or text.strip()


def parse_mother_direction(raw_reply: str) -> tuple[str, str, str]:
    """Parse & strip Mother's optional leading action directive before MengLi's UTF-8 Membrane sees it.

    Returns ``(mother_out, book_query, clean_spoken_text)`` where ``mother_out`` is one of:
      - ``'none'``:   ``@安静陪伴`` — Mother chooses non-interrupting silent presence (0 spoken bytes).
      - ``'book'``:   ``@翻书:<关键词> [口语]`` — Mother flips the active storybook before optional speech.
      - ``'parent'``: ``@对爸爸 [口语]`` — Mother addresses Dad (when present); MengLi overhears.
      - ``'mengli'``: default or ``@对梦漓 [口语]`` — Mother speaks directly to MengLi.
    """
    text = (raw_reply or '').strip()
    if not text:
        return 'mengli', '', ''
    if _MOTHER_QUIET_RE.match(text):
        return 'none', '', ''
    m_quiet_spoken = _MOTHER_QUIET_PREFIX_RE.match(text)
    if m_quiet_spoken:
        rest = (m_quiet_spoken.group(1) or '').strip()
        clean = _strip_stage_directions(rest) if rest else ''
        return ('mengli', '', clean) if clean else ('none', '', '')
    m_book = _MOTHER_BOOK_RE.match(text)
    if m_book:
        query = m_book.group(1).strip()
        rest = (m_book.group(2) or '').strip()
        clean = _strip_stage_directions(rest) if rest else ''
        return 'book', query, clean
    # The provider can place an explicit command after its spoken sentence.
    # Accept only a final unquoted command at a sentence/newline boundary.
    trailing = re.search(r'(?:^|(?<=[。！？.!?\n]))\s*@(?:翻书|找书|书页|book)\s*[:：]\s*([^\s\n，。！？!?\"“”]{1,48})\s*$', text, re.IGNORECASE)
    if trailing:
        return 'book', trailing.group(1), _strip_stage_directions(text[:trailing.start()].strip())
    m_parent = _MOTHER_PARENT_RE.match(text)
    if m_parent:
        rest = (m_parent.group(1) or '').strip()
        clean = _strip_stage_directions(rest) if rest else ''
        return 'parent', '', clean
    m_mengli = _MOTHER_MENGLI_RE.match(text)
    if m_mengli:
        rest = (m_mengli.group(1) or '').strip()
        clean = _strip_stage_directions(rest) if rest else ''
        return 'mengli', '', clean
    return 'mengli', '', _strip_stage_directions(text)


def _terms(text: str) -> set[str]:
    return set(_TERM_RE.findall(text.lower()))


def _is_vocal_mother_call(text: str) -> bool:
    return bool(text and _VOCAL_MOTHER_RE.search(text))


def _is_vocal_parent_call(text: str) -> bool:
    return bool(text and _VOCAL_PARENT_RE.search(text))
