const el = id => document.getElementById(id);
const nodeMap = new Map(ctNodes.map(n => [n[0], n]));
const datasets = [...ctDemo];
let dataset = 0, index = 0, node = 'gaze', focusId;
const phases = {receive:'实收', express:'表达', calm:'静拍'};
const nameOf = id => nodeMap.get(id)[1];
const label = beat => `#${beat.cycle} · ${phases[beat.phase] || beat.phase || '内部拍'}`;
const option = (text, value) => new Option(text, value);
function tag(type, text) { const v = document.createElement(type); if (text != null) v.textContent = text; return v; }
function button(text, click) { const v = tag('button', text); v.type = 'button'; v.onclick = click; return v; }
function switchNode(id) { node = id; render(); }
function svgTag(type, attrs, text) {
  const v = document.createElementNS('http://www.w3.org/2000/svg', type);
  for (const [key,value] of Object.entries(attrs)) v.setAttribute(key,value);
  if (text != null) v.textContent = text;
  return v;
}
function buildMap() {
  const svg = svgTag('svg',{viewBox:'0 0 1160 1118',role:'group','aria-label':'梦漓全身数据流与返回路径'});
  const defs = svgTag('defs',{});
  for (const [id,fill] of [['ct-arrow','var(--wire)'],['ct-active-arrow','var(--focus)']]) {
    const marker = svgTag('marker',{id,markerWidth:7,markerHeight:7,refX:6,refY:3.5,orient:'auto'});
    marker.append(svgTag('path',{d:'M0 0 L7 3.5 L0 7 Z',fill})); defs.append(marker);
  }
  svg.append(defs);
  for (const [x,y,width,height,heading] of ctBands) {
    svg.append(svgTag('rect',{x,y,width,height,rx:10,class:'ct-band'}),
      svgTag('text',{x:x+22,y:y+29,class:'ct-band-title'},heading));
  }
  const wires = ctWires.map(([from,to,d,,,,kind]) => {
    const path = svgTag('path',{d,class:`ct-wire ${kind || ''}`}); svg.append(path); return [from,to,path];
  });
  const cells = Object.entries(ctLayout).map(([id,[x,y,line1,line2]]) => {
    const g = svgTag('g',{transform:`translate(${x} ${y})`,class:'ct-node',tabindex:0,role:'button','data-node':id,'aria-label':nameOf(id)});
    g.append(svgTag('title',{},nodeMap.get(id)[2]),svgTag('rect',{width:266,height:72,rx:8}),
      svgTag('text',{x:13,y:23,class:'ct-title'},nameOf(id)),svgTag('text',{x:13,y:44,class:'ct-sub'},line1),
      svgTag('text',{x:13,y:62,class:'ct-sub'},line2));
    const dot = svgTag('text',{x:251,y:23,class:'ct-dot','text-anchor':'end'}); g.append(dot); svg.append(g);
    g.addEventListener('click',() => switchNode(id));
    g.addEventListener('keydown',e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); switchNode(id); } });
    return [id,g,dot];
  });
  for (const [,,,caption,x,y] of ctWires) if (caption) svg.append(svgTag('text',{
    x,y,class:'ct-wire-label','text-anchor':'middle'},caption));
  el('map').append(svg);
  el('node-index').replaceChildren(...ctNodes.map(([id,title]) => button(title,() => switchNode(id))));
  return {cells,wires};
}
const map = buildMap();
function beatRefs(beat) {
  const r = beat.row;
  return [...new Set([r.action, r.unknown, ...(r.produced || []), ...(r.consumed || []),
    ...beat.links.flatMap(link => [link.event, ...link.actions]), r.roles?.anchor_identity,
    r.revision?.observed_episode == null ? null : `episode:${r.revision.observed_episode}`].filter(Boolean))];
}
function focusRef(id) { focusId = id; render(); [...el('links').children].find(b => b.textContent === id)?.focus(); }
function go(i, id = node) { index = i; node = id; render(); }
function render() {
  const trace = datasets[dataset], beat = trace.cycles[index];
  el('dataset').replaceChildren(...datasets.map((d,i) => option(d.mode,i))); el('dataset').value = dataset;
  el('cycle').replaceChildren(...trace.cycles.map((b,i) => option(label(b),i))); el('cycle').value = index;
  el('prev').disabled = index === 0; el('next').disabled = index === trace.cycles.length-1;
  el('source').textContent = `${trace.mode} · 身份 ${trace.body} · 基准边界 ${trace.boundary} · ${trace.sha.slice(0,12)}`;
  const recorded = new Map();
  for (const call of beat.calls) recorded.set(call.node,(recorded.get(call.node) || 0)+1);
  for (const [id,g,dot] of map.cells) {
    const count = recorded.get(id) || 0;
    g.setAttribute('aria-pressed',id===node); g.setAttribute('data-count',count);
    dot.textContent = count ? `● ${count}` : '—';
  }
  for (const [from,to,path] of map.wires) path.classList.toggle('related',from===node || to===node);
  const [,title,ports,code] = nodeMap.get(node);
  el('node-title').textContent = title; el('ports').textContent = ports; el('code').textContent = `scripts/ib_local/${code}`;
  el('node-edges').replaceChildren(...ctEdges.filter(([a,b]) => a===node || b===node).map(([a,b,desc]) => {
    const edge = button(a===node ? `→ ${nameOf(b)}` : `← ${nameOf(a)}`, () => switchNode(a===node ? b : a)); edge.title = desc; return edge;
  }));
  el('edges').replaceChildren(...ctEdges.map(([a,b,desc]) => {
    const tr = tag('tr'); tr.append(tag('td',nameOf(a)),tag('td',nameOf(b)),tag('td',desc)); return tr;
  }));
  el('links').replaceChildren(...beatRefs(beat).map(id => {
    const b = button(id, () => focusRef(id)); b.setAttribute('aria-pressed',id===focusId); return b;
  }));
  const related = focusId ? datasets.flatMap((d,di) => {
    if (di !== dataset && !(dataset < ctDemo.length && di < ctDemo.length && d.sha === trace.sha)) return [];
    return d.cycles.flatMap((b,i) => beatRefs(b).includes(focusId) ? [[b,i,di]] : []);
  }) : [];
  el('hops').replaceChildren(...(focusId ? [tag('small',`${focusId} · ${related.length} 个同身份记录`)] : []),
    ...related.map(([b,i,di]) => button(`${label(b)}${di===dataset ? '' : di===0 ? '（离线复演）' : '（原始历史）'}`, () => {
      dataset = di;
      go(i,b.row.produced?.includes(focusId) || b.row.action === focusId ? 'send' : 'gaze');
    })));
  const calls = beat.calls.filter(c => c.node === node);
  const counts = Object.entries(beat.counts || {}).filter(([k]) => k===node || k.startsWith(node+'/')).reduce((n,[,v]) => n+v,0);
  el('timings').textContent = calls.length ? `保留 ${calls.length}/${counts || calls.length} 次调用；张量 flat_0 为从索引 0 开始的 ${trace.width} 项以内。` : '此拍没有采集该节点的输入输出。可看右下的已记录事件字段。';
  el('calls').replaceChildren(...calls.map((call,i) => {
    const d = tag('details'); d.open = i===0;
    d.append(tag('summary',`${call.unit || title} · 调用 ${call.call}`),tag('small','输入'),tag('pre',JSON.stringify(call.in,null,2)),tag('small','输出'),tag('pre',JSON.stringify(call.out,null,2))); return d;
  }));
  el('row').textContent = JSON.stringify(beat.row,null,2);
}
el('dataset').onchange = e => { dataset = +e.target.value; focusId = null; go(0); };
el('cycle').onchange = e => go(+e.target.value);
el('prev').onclick = () => go(index-1);
el('next').onclick = () => go(index+1);
el('zoom').onchange = e => el('map').style.setProperty('--diagram-width',`${e.target.value}px`);
el('file').onchange = async e => {
  const file = e.target.files[0]; if (!file) return;
  try {
    if (file.size > 32*1024*1024) throw new Error('请选择不超过 32 MiB 的短段轨迹');
    const x = JSON.parse(await file.text());
    if (x.schema !== 'mengli-ct/1' || typeof x.sha !== 'string' || !Array.isArray(x.cycles) || !x.cycles.length ||
        !x.cycles.every((b,i) => Number.isInteger(b.cycle) && (!i || b.cycle === x.cycles[i-1].cycle+1) && Array.isArray(b.calls) && Array.isArray(b.links) && b.row)) throw new Error('需要连续的 mengli-ct/1 轨迹');
    datasets.splice(ctDemo.length, Infinity, x); dataset = ctDemo.length; focusId = null; go(0); el('error').textContent = '';
  } catch (error) { el('error').textContent = `读取失败：${error.message}`; }
  finally { e.target.value = ''; }
};
render();
