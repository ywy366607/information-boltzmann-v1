export function speechFromHistory(turn) {
  const text = typeof turn.content === 'string' ? turn.content : '';
  if (turn.kind === 'context_summary' || text.includes('<compacted-summary>') ||
      text.includes('automatically generated checkpoint condensing') ||
      !['user', 'assistant'].includes(turn.role)) return null;
  if (turn.role === 'assistant') {
    // World actions remain in the original provider history; the speech view
    // shows the utterance delivered through the membrane.
    if (/^\s*@?(?:安静陪伴|静静陪着|保持安静|quiet|silent)\s*[。！!,.，]*\s*$/i.test(text)) return '';
    const leading = text.match(/^\s*@(?:翻书|找书|书页|book)\s*[:：]\s*([^\s\n，。！？!?]{1,48})(?:[\s，,]+([^]*))?$/i);
    if (leading) return (leading[2] || '').trim();
    return text.replace(/(?:^|(?<=[。！？.!?\n]))\s*@(?:翻书|找书|书页|book)\s*[:：]\s*([^\s\n，。！？!?"“”]{1,48})\s*$/i, '').trim();
  }
  if (text.includes('[梦漓]')) {
    const match = text.match(/(?:^|\n)\[梦漓\]([^]*?)(?=\n\[(?:语言|提示|书页|视界|现场|学习链|来源)\]|$)/);
    if (!match) return null;
    const spoken = match[1].trim().replace(/^（零散字符）/, '');
    return spoken === '（安静未开口）' ? '' : spoken;
  }
  if (/^\[(?:仅见书页|可见视界|复盘|系统)/.test(text)) return null;
  return text;
}
