// Recorded runs of released models. real.js, real-qwen9.js and real-qwen4.js fill REAL; the recording scripts are in src/.
window.REAL_OK = typeof REAL !== 'undefined';
function makeRecorded({t, esc, lang, shade, spec, D, changed}) {
  const $ = i => document.getElementById(i), bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
  let runs = [], M, N, i = -1, row = 0, col = 0, head = 'all';
  const load = () => { M = spec(); N = M.layers.length; runs = (REAL[M.id] || []).map(r => ({...r, T: r.tok.length, ...Object.fromEntries(['attn', 'delta', 'keep', 'write', ...(r.exp ? ['exp', 'ew'] : [])].map(k => [k, bytes(r[k])]))})); i = -1; head = 'all' };
  // how many layers of the same kind come before layer l
  const full = l => l > 0 && M.layers[l - 1].kind === 'attn', nth = l => M.layers.slice(0, l - 1).filter(x => x.kind === M.layers[l - 1].kind).length;
  const experts = l => { const R = runs[i], e = R?.exp && M.layers[l - 1]?.experts; if (!e) return null; const o = ((l - 1) * R.T + col) * e.pick; return Array.from({length: e.pick}, (_, k) => [R.exp[o + k], R.ew[o + k] / 255]) };
  const show = s => { const v = s.replace(/\n/g, '↵').trim(); return v || '␣' };
  const name = l => l ? (lang() ? `第 ${l} 层` : `Layer ${l}`) : t('emb');
  const pct = p => (p * 100).toFixed(1) + '%';
  const bars = (a, part) => `<div class="hb" style="--part:var(--c-${part})">${a.map(([w, p]) => `<div><span>${esc(show(w))}</span><i><em style="width:${Math.min(100, p * 100)}%"></em></i><span>${pct(p)}</span></div>`).join('')}</div>`;
  function reads() { // shares of tokens 0..col for the selected layer
    const R = runs[i], T = R.T; let a = Array(col + 1).fill(0);
    if (full(row)) { const L = nth(row), hs = head === 'all' ? [...Array(16).keys()] : [+head]; for (const h of hs) a = a.map((v, j) => v + R.attn[((L * 16 + h) * T + col) * T + j] / 255 / hs.length) }
    else { const L = nth(row); a = a.map((_, j) => R.delta[(L * T + col) * T + j] / 255) }
    return a;
  }
  function side() {
    const R = runs[i], L = row ? nth(row) : 0, T = R.T, strip = a => `<div class="gate">${Array.from({length: 32}, (_, h) => { const v = a[(L * 32 + h) * T + col] / 255; return `<i style="background:${shade(v, 1, 'g')}" title="${h + 1}: ${v.toFixed(2)}"></i>` }).join('')}</div>`;
    let s = `<h3>${name(row)}${row ? ' · ' + D(M.layers[row - 1].name) : ''}</h3><p>${t('after')} “${esc(R.tok.slice(0, col + 1).join(''))}”</p><h4>${t('r5')}</h4>` + bars(R.lens[row][col], 'o');
    if (!row) s += `<p class="s">${t('rE')}</p>`;
    else {
      s += `<h4>${t('rRead')}</h4><p class="s" style="margin:.2em 0">${t(full(row) ? 'rA' : 'rD')}</p>`;
      if (full(row)) s += `<select id="rh" aria-label="${t('head')}"><option value="all">${t('rAll')}</option>${Array.from({length: 16}, (_, h) => `<option value="${h}"${String(h) === head ? ' selected' : ''}>${t('head')} ${h + 1}</option>`).join('')}</select>`;
      s += bars(reads().map((p, j) => [R.tok[j], p]), 'm');
      if (!full(row)) s += `<h4>${t('rKeep')}</h4>${strip(R.keep)}<h4>${t('rWrite')}</h4>${strip(R.write)}`;
      const ex = experts(row), e = M.layers[row - 1].experts;
      if (ex) { const w = new Map(ex), top = ex[0][1]; s += `<h4>${t('rEx').replace('{k}', e.pick).replace('{n}', e.n)}</h4><p class="s" style="margin:.2em 0 .5em">${t('rExP')}</p><div class="pool" role="img" aria-label="${ex.map(([k, v]) => `${k + 1}: ${pct(v)}`).join(', ')}">${Array.from({length: e.n}, (_, k) => `<i${w.has(k) ? ` class="on" style="background:${shade(w.get(k), top, 'f')}" title="${t('rExN')} ${k + 1}: ${pct(w.get(k))}"` : ''}></i>`).join('')}</div>` + `<p class="eq s">Δ = ${ex.map(([k, v]) => `${v.toFixed(2)}·<b>E${k + 1}</b>`).join(' + ')} + g·<b>${t('rShared')}</b></p>` }
    }
    $('cell').innerHTML = s; const h = $('rh'); if (h) h.onchange = () => { head = h.value; side(); $('rh').focus() };
    document.querySelectorAll('#grid td.on').forEach(e => e.classList.remove('on')); $('grid').querySelector(`[data-r="${row}"][data-c="${col}"]`)?.classList.add('on');
    changed();
  }
  function paint() {
    if (M !== spec()) load(); if (!runs.length) return;
    if (i < 0 || (runs[i].lang === 'zh') !== lang()) { i = runs.findIndex(r => (r.lang === 'zh') === lang()); col = runs[i].T - 1; row = N }
    const R = runs[i];
    $('rex').innerHTML = runs.map((r, k) => (r.lang === 'zh') === lang() ? `<button data-k="${k}" aria-pressed="${k === i}">${esc(r.text)}</button>` : '').join('');
    $('grid').style.setProperty('--gw', 104 + R.T * 58 + 'px'); $('grid').setAttribute('aria-label', t('recH'));
    $('grid').innerHTML = `<table><thead><tr><th></th>${R.tok.map(w => `<th>${esc(show(w))}</th>`).join('')}</tr></thead><tbody>${R.lens.map((r, l) => `<tr><th class="${full(l) ? 'a' : ''}">${name(l)}</th>${r.map((c, j) => `<td data-r="${l}" data-c="${j}" style="background:${shade(c[0][1], 1, 'o')};${c[0][1] > .45 ? 'color:var(--bg)' : ''}">${esc(show(c[0][0]))}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    side();
  }
  $('rex').onclick = e => { const b = e.target.closest('[data-k]'); if (b) { i = +b.dataset.k; col = runs[i].T - 1; row = N; paint() } };
  $('grid').onclick = e => { const b = e.target.closest('td'); if (b) { row = +b.dataset.r; col = +b.dataset.c; side() } };
  $('grid').onkeydown = e => { const d = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}[e.key]; if (!d) return; e.preventDefault(); row = Math.max(0, Math.min(N, row + d[0])); col = Math.max(0, Math.min(runs[i].T - 1, col + d[1])); side() };
  return {paint, key: () => runs.length ? `${M.id},${i},${col}` : '', of: l => runs.length ? experts(l)?.map(e => e[0]) : null, word: () => runs[i].tok[col].trim()};
}
