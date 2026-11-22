/* ============================================================
   app.js —— 渲染层：把后端（或模拟）数据画成界面
   与后端解耦：优先走 WebSocket，失败则回落到 mock 演示模式
   ============================================================ */

const $ = id => document.getElementById(id);
const SVGNS = 'http://www.w3.org/2000/svg';

/* ------------------------------------------------------------------
   1. 场景（画面 + 骨架 + 标签）
   ------------------------------------------------------------------ */
function el(tag, attrs, parent) {
  const n = document.createElementNS(SVGNS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(n);
  return n;
}

/* ------------------------------------------------------------------
   Halpe-136 索引约定（与后端、与真实模型输出完全一致）
   ------------------------------------------------------------------ */
const KP = {
  NOSE: 0, L_EYE: 1, R_EYE: 2, L_EAR: 3, R_EAR: 4,
  L_SH: 5, R_SH: 6, L_EL: 7, R_EL: 8, L_WR: 9, R_WR: 10,
  L_HIP: 11, R_HIP: 12, L_KN: 13, R_KN: 14, L_ANK: 15, R_ANK: 16,
  LHAND: 17, RHAND: 38, FACE: 59,
};
// 肢体连线（索引对）
const LIMBS = [
  ['L_SH', 'R_SH'], ['L_SH', 'L_EL'], ['L_EL', 'L_WR'], ['R_SH', 'R_EL'], ['R_EL', 'R_WR'],
  ['L_SH', 'L_HIP'], ['R_SH', 'R_HIP'], ['L_HIP', 'R_HIP'],
  ['L_HIP', 'L_KN'], ['L_KN', 'L_ANK'], ['R_HIP', 'R_KN'], ['R_KN', 'R_ANK'],
];
const BODY_PTS = ['L_SH', 'R_SH', 'L_EL', 'R_EL', 'L_WR', 'R_WR', 'L_HIP', 'R_HIP', 'L_KN', 'R_KN'];

function renderScene() {
  const svg = $('sceneSvg');
  svg.innerHTML = '';

  // ---- 教室背景：黑板 / 讲台 / 地面透视线 ----
  const g0 = el('g', {}, svg);
  el('rect', { x: 205, y: 20, width: 550, height: 88, rx: 6,
               fill: 'rgba(255,255,255,.028)', stroke: 'rgba(255,255,255,.09)', 'stroke-width': 1.5 }, g0);
  [[250, 44, 190], [250, 62, 260], [250, 80, 150], [560, 52, 130]].forEach(([x, y, w]) =>
    el('line', { x1: x, y1: y, x2: x + w, y2: y,
                 stroke: 'rgba(255,255,255,.10)', 'stroke-width': 2.4, 'stroke-linecap': 'round' }, g0));
  el('line', { x1: 205, y1: 112, x2: 755, y2: 112, stroke: 'rgba(255,255,255,.13)', 'stroke-width': 2 }, g0);
  el('rect', { x: 150, y: 138, width: 660, height: 6, rx: 3, fill: 'rgba(255,255,255,.07)' }, g0);
  for (let i = 0; i < 4; i++) {
    const y = 300 + i * 66;
    el('line', { x1: 0, y1: y, x2: 960, y2: y, stroke: 'rgba(255,255,255,.03)', 'stroke-width': 1 }, g0);
  }
  const vg = el('radialGradient', { id: 'vig', cx: '50%', cy: '48%', r: '72%' }, g0);
  el('stop', { offset: '55%', 'stop-color': '#000', 'stop-opacity': '0' }, vg);
  el('stop', { offset: '100%', 'stop-color': '#000', 'stop-opacity': '.45' }, vg);
  el('rect', { x: 0, y: 0, width: 960, height: 540, fill: 'url(#vig)' }, g0);

  const g = el('g', {}, svg);
  const people = MOCK.state.people.filter(p => p.present)
    .slice().sort((a, b) => a.kp136[0][1] - b.kp136[0][1]);   // 远的人先画

  people.forEach(p => {
    const kp = p.kp136;
    const gg = el('g', { opacity: 0.96 }, g);
    const g_ = i => kp[i];

    // 躯干与四肢
    LIMBS.forEach(([a, b]) => {
      const A = g_(KP[a]), B = g_(KP[b]);
      el('line', { x1: A[0], y1: A[1], x2: B[0], y2: B[1], class: 'limb' }, gg);
    });

    // 头
    const nose = g_(KP.NOSE);
    el('circle', {
      cx: nose[0], cy: nose[1], r: 11,
      fill: 'rgba(167,139,250,.10)', stroke: 'rgba(196,181,253,.78)', 'stroke-width': 1.6
    }, gg);

    // 手部关键点（绿，取腕与指根）
    [KP.LHAND, KP.LHAND + 5, KP.RHAND, KP.RHAND + 5].forEach(i => {
      const q = g_(i);
      el('circle', { cx: q[0], cy: q[1], r: 3.2, class: 'kp hand' }, gg);
    });
    // 面部关键点（紫）
    [0, 2, 9, 15, 30, 36].forEach(k => {
      const q = g_(KP.FACE + k);
      el('circle', { cx: q[0], cy: q[1], r: 2, class: 'kp face' }, gg);
    });
    // 躯干关键点（蓝）
    BODY_PTS.forEach(k => {
      const q = g_(KP[k]);
      el('circle', { cx: q[0], cy: q[1], r: 3, class: 'kp' }, gg);
    });

    // 课桌（画在人之后，形成前后遮挡）
    const hip = g_(KP.L_HIP), ank = g_(KP.L_ANK);
    const dk = hip[1] + (ank[1] - hip[1]) * 0.46;
    const dw = 46 * (ank[1] - hip[1]) / 74;
    el('rect', { x: hip[0] - dw, y: dk, width: dw * 2, height: 6, rx: 3,
                 fill: 'rgba(255,255,255,.10)' }, gg);

    // 头顶气泡：行为名 + 专注度值合并为一个，避免两个标签互相压叠
    const label = MOCK.BEHAVIORS[p.behavior];
    const isBad = p.behavior === 13 || p.behavior === 14;
    const att = p.attention;
    const attColor = att > 0.7 ? '#34d399' : att > 0.45 ? '#38bdf8'
                  : att > 0.28 ? '#fbbf24' : '#fb7185';

    const labW = label.length * 12 + 10;
    const wpx = labW + 46;
    const bx = nose[0] - wpx / 2;
    const by = nose[1] - 40;

    el('rect', {
      x: bx, y: by, width: wpx, height: 22, rx: 7,
      fill: isBad ? 'rgba(20,16,8,.88)' : 'rgba(14,18,32,.88)',
      stroke: isBad ? 'rgba(251,191,36,.5)' : 'rgba(167,139,250,.45)',
      'stroke-width': 1
    }, gg);

    const t1 = el('text', {
      x: bx + 9, y: by + 15, 'font-size': 11.5, 'font-weight': 600,
      fill: isBad ? '#fcd34d' : '#c4b5fd'
    }, gg);
    t1.textContent = label;

    el('line', { x1: bx + labW + 4, y1: by + 6, x2: bx + labW + 4, y2: by + 16,
                 stroke: 'rgba(255,255,255,.16)', 'stroke-width': 1 }, gg);

    const t2 = el('text', {
      x: bx + labW + 10, y: by + 15, 'font-size': 11.5, 'font-weight': 700,
      fill: attColor, 'font-family': 'var(--mono)'
    }, gg);
    t2.textContent = att.toFixed(2);
  });
}

/* ------------------------------------------------------------------
   2. 专注度仪表
   ------------------------------------------------------------------ */
function renderGauge(avg, pitch, exprId, opId, score100) {
  const lv = avg > 0.72 ? 0 : avg > 0.45 ? 1 : avg > 0.28 ? 2 : 3;
  const meta = MOCK.LEVELS[lv];
  const C = 2 * Math.PI * 52;

  $('gaugeVal').setAttribute('stroke-dashoffset', String(C * (1 - avg)));
  $('gaugeVal').setAttribute('stroke', meta.color);
  $('gaugeNum').textContent = avg.toFixed(2);
  $('gaugeNum').style.color = meta.color;
  $('gaugeLv').textContent = meta.name;
  $('gaugeLv').style.color = meta.color;
  $('gaugeLv').style.background = meta.color + '22';

  $('lvText').innerHTML = `<span class="chip" style="color:${meta.color};border-color:${meta.color}55;background:${meta.color}18">${meta.name}</span>`;
  $('exprText').textContent = MOCK.EXPRS[exprId].name;
  $('pitchText').textContent = pitch.toFixed(1) + '°';
  $('opText').innerHTML = `<span class="chip">${MOCK.OPS[opId]}</span>`;
  $('scoreText').textContent = score100.toFixed(1);
}

/* ------------------------------------------------------------------
   3. 专注度曲线
   ------------------------------------------------------------------ */
function renderChart() {
  const data = MOCK.state.history;
  const wrap = $('chartWrap');
  if (!data.length) { wrap.innerHTML = ''; return; }

  const W = 1000, H = 210, PL = 38, PR = 14, PT = 14, PB = 26;
  const iw = W - PL - PR, ih = H - PT - PB;
  const n = data.length;
  const X = i => PL + (n <= 1 ? iw / 2 : (i / (n - 1)) * iw);
  const Y = v => PT + (1 - v) * ih;

  const svg = document.createElementNS(SVGNS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.style.height = '210px';

  const defs = document.createElementNS(SVGNS, 'defs');
  defs.innerHTML = `
    <linearGradient id="lineGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#a78bfa"/>
    </linearGradient>
    <linearGradient id="areaGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity=".16"/>
      <stop offset="60%" stop-color="#38bdf8" stop-opacity=".05"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>
    </linearGradient>`;
  svg.appendChild(defs);

  // 网格与刻度
  [0, .25, .5, .75, 1].forEach(v => {
    const y = Y(v);
    const l = document.createElementNS(SVGNS, 'line');
    l.setAttribute('x1', PL); l.setAttribute('x2', W - PR);
    l.setAttribute('y1', y); l.setAttribute('y2', y); l.setAttribute('class', 'grid');
    svg.appendChild(l);
    const t = document.createElementNS(SVGNS, 'text');
    t.setAttribute('x', PL - 8); t.setAttribute('y', y + 3.5);
    t.setAttribute('text-anchor', 'end'); t.setAttribute('class', 'lbl');
    t.textContent = v.toFixed(2);
    svg.appendChild(t);
  });

  // 面积 + 折线
  const dLine = data.map((d, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(d.v).toFixed(1)}`).join(' ');
  const area = document.createElementNS(SVGNS, 'path');
  area.setAttribute('d', `${dLine} L${X(n - 1).toFixed(1)},${PT + ih} L${X(0).toFixed(1)},${PT + ih} Z`);
  area.setAttribute('class', 'area');
  svg.appendChild(area);

  const path = document.createElementNS(SVGNS, 'path');
  path.setAttribute('d', dLine); path.setAttribute('class', 'line');
  svg.appendChild(path);

  // 末端点
  const last = data[n - 1];
  const c = document.createElementNS(SVGNS, 'circle');
  c.setAttribute('cx', X(n - 1)); c.setAttribute('cy', Y(last.v)); c.setAttribute('r', 4);
  c.setAttribute('fill', '#a78bfa');
  c.setAttribute('filter', 'drop-shadow(0 0 6px rgba(167,139,250,.9))');
  svg.appendChild(c);

  // X 轴
  const ax = document.createElementNS(SVGNS, 'line');
  ax.setAttribute('x1', PL); ax.setAttribute('x2', W - PR);
  ax.setAttribute('y1', PT + ih); ax.setAttribute('y2', PT + ih); ax.setAttribute('class', 'axis');
  svg.appendChild(ax);
  const xa = document.createElementNS(SVGNS, 'text');
  xa.setAttribute('x', PL); xa.setAttribute('y', H - 6); xa.setAttribute('class', 'lbl');
  xa.textContent = '-120 帧';
  svg.appendChild(xa);
  const xb = document.createElementNS(SVGNS, 'text');
  xb.setAttribute('x', W - PR); xb.setAttribute('y', H - 6);
  xb.setAttribute('text-anchor', 'end'); xb.setAttribute('class', 'lbl');
  xb.textContent = '当前';
  svg.appendChild(xb);

  wrap.innerHTML = '';
  wrap.appendChild(svg);
}

/* ------------------------------------------------------------------
   4. 行为分布条
   ------------------------------------------------------------------ */
const BEH_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#fb7185'];
function renderBars() {
  const cnt = MOCK.state.behCount;
  const total = cnt.reduce((a, b) => a + b, 0) || 1;
  const order = cnt.map((v, i) => ({ v, i })).sort((a, b) => b.v - a.v).slice(0, 8);
  const wrap = $('barsWrap');
  wrap.innerHTML = '';
  order.forEach((o, k) => {
    const pct = o.v / total * 100;
    const row = document.createElement('div');
    row.className = 'bar-row';
    row.innerHTML = `
      <span class="name">${MOCK.BEHAVIORS[o.i]}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${pct.toFixed(1)}%;
        background:linear-gradient(90deg,${BEH_COLORS[k % BEH_COLORS.length]},
        ${BEH_COLORS[(k + 1) % BEH_COLORS.length]})"></span></span>
      <span class="pct">${pct.toFixed(1)}%</span>`;
    wrap.appendChild(row);
  });
}

/* ------------------------------------------------------------------
   5. 事件表
   ------------------------------------------------------------------ */
function renderEvents() {
  const wrap = $('evList');
  const evs = MOCK.state.events;
  $('evCount').textContent = evs.length + ' 条';
  if (!evs.length) {
    wrap.innerHTML = '<div class="empty">当前无注意力分散事件</div>';
    return;
  }
  wrap.innerHTML = evs.map(e => `
    <div class="ev">
      <span class="t">${e.t}</span>
      <span class="who">${e.name}<small>${e.id}</small></span>
      <span class="kind ${e.source}">${e.label}</span>
      <span class="val">${e.value}</span>
    </div>`).join('');
}

/* ------------------------------------------------------------------
   6. 点名
   ------------------------------------------------------------------ */
function renderRoster() {
  const ps = MOCK.state.people;
  const seen = ps.filter(p => p.present).length;
  $('attCount').textContent = seen + ' / ' + ps.length + ' 到场';
  $('presentText').textContent = seen;
  const wrap = $('rosterWrap');
  wrap.innerHTML = ps.map(p => {
    const initial = p.name.slice(0, 1);
    return `<div class="person ${p.present ? '' : 'away'}">
      <span class="ava">${initial}</span>
      <span class="info">
        <div class="nm">${p.name}</div>
        <div class="st">${p.present ? '已识别' : '未出现'}</div>
      </span>
    </div>`;
  }).join('');
}

/* ------------------------------------------------------------------
   7. 主循环
   ------------------------------------------------------------------ */
function avgAttention() {
  const ps = MOCK.state.people.filter(p => p.present);
  if (!ps.length) return 0;
  return ps.reduce((a, p) => a + p.attention, 0) / ps.length;
}
function avgPitch() {
  const ps = MOCK.state.people.filter(p => p.present);
  if (!ps.length) return 0;
  return ps.reduce((a, p) => a + p.pitch, 0) / ps.length;
}

function refresh() {
  const avg = avgAttention();
  const pitch = avgPitch();
  // 主导表情：与专注度等级保持语义一致，避免"等级良却显示困惑"的矛盾
  const exprId = avg > 0.72 ? 1 : avg > 0.50 ? 0 : avg > 0.32 ? 2 : 3;
  renderScene();
  renderGauge(avg, pitch, exprId, 3, avg * 100);
  renderChart();
  renderBars();
  renderEvents();
  renderRoster();
  $('fpsText').textContent = MOCK.state.fps.toFixed(1);
  $('stamp').textContent = '2026-10-27  14:' + String(30 + Math.floor(MOCK.state.frame / 2) % 30).padStart(2, '0') + ':' + String(MOCK.state.frame % 60).padStart(2, '0');
}

let timer = null;
let ws = null;

/* ------------------------------------------------------------------
   8. WebSocket 接入：连上真实后端就用真实数据，连不上就留在演示模式
   ------------------------------------------------------------------ */
function connectWS() {
  // 离线预览版（preview.html）没有后端，直接跳过，避免无谓的连接报错
  if (/preview/i.test(location.pathname)) return;
  try {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onmessage = ev => {
      let d;
      try { d = JSON.parse(ev.data); } catch (e) { return; }
      if (!d || !d.people) return;                  // 后端还没推真实帧
      MOCK.state.people = d.people;
      MOCK.state.history = d.history || [];
      MOCK.state.behCount = d.behCount || MOCK.state.behCount;
      MOCK.state.events = d.events || [];
      MOCK.state.fps = d.fps || MOCK.state.fps;
      MOCK.state.present = d.present || 0;
      $('runState').textContent = '实时接入';
      refresh();
    };
    ws.onerror = () => { ws = null; };
    ws.onclose = () => { ws = null; };
  } catch (e) { ws = null; }
}

function start() {
  MOCK.state.running = true;
  $('runDot').classList.remove('idle');
  $('runState').textContent = '分析中';
  $('pauseBtn').disabled = false;
  $('runBtn').textContent = '⏹ 停止分析';
  if (timer) clearInterval(timer);
  timer = setInterval(() => { MOCK.tick(); refresh(); }, 900);
}
function stop() {
  MOCK.state.running = false;
  $('runDot').classList.add('idle');
  $('runState').textContent = '已停止';
  $('pauseBtn').disabled = true;
  $('runBtn').textContent = '▶ 开始分析';
  if (timer) { clearInterval(timer); timer = null; }
}

document.addEventListener('DOMContentLoaded', () => {
  $('runBtn').addEventListener('click', () => MOCK.state.running ? stop() : start());
  $('pauseBtn').addEventListener('click', stop);
  $('exportBtn').addEventListener('click', () => {
    const rows = MOCK.state.events.map(e =>
      [e.t, e.name, e.id, e.label, e.value].join(',')).join('\n');
    const blob = new Blob(['时刻,姓名,目标ID,事件类型,证据值\n' + rows],
      { type: 'text/csv;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = '慧察_注意力分散事件.csv';
    a.click();
  });
  $('modelSel').addEventListener('change', e => { $('modelName').textContent = e.target.value; });
  $('modelName').textContent = $('modelSel').value;
  $('resText').textContent = '1920×1080';

  for (let i = 0; i < 40; i++) MOCK.tick();   // 预填曲线
  refresh();
  connectWS();          // 尝试接真实后端，失败则留在演示模式
  start();
});
