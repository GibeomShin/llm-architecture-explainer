// The chosen model in 3D, main weight matrices to scale. One unit = the width of its token vector.
function makeTower({t, D, big, lang, still, model, picks}) {
  const $ = i => document.getElementById(i), box = $('view'); let gl;
  try { gl = new THREE.WebGLRenderer({antialias: true, alpha: true}) } catch { return null }
  gl.setPixelRatio(Math.min(2, devicePixelRatio)); box.prepend(gl.domElement);
  const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(32, 1, .1, 800), sun = new THREE.DirectionalLight(0xffffff, 2.1); sun.position.set(-4, 9, 7); scene.add(new THREE.HemisphereLight(0xffffff, 0xb9c4be, 2.1), sun);
  const mats = {}, line = new THREE.LineBasicMaterial({transparent: true, opacity: .35}), GAP = .34, PAD = .9, SHEET = 3.6;
  const ink = m => m[3] === 'emb' ? 'x' : m[3] === 'mlp' ? 'f' : /^W_(q_|q$|index)/.test(m[0]) ? 'q' : /^W_(kv|k|compress)/.test(m[0]) ? 'k' : /^W_v/.test(m[0]) ? 'v' : 'm';
  for (const k of [...'xqkvmf']) mats[k] = new THREE.MeshLambertMaterial();
  const hotMat = new THREE.MeshLambertMaterial(), railMat = new THREE.MeshBasicMaterial(), P3 = (x, z) => new THREE.Vector3(x, 0, z), dummy = new THREE.Object3D(), tint = {off: new THREE.Color(), on: new THREE.Color()}, exMat = new THREE.MeshLambertMaterial();
  let M, U, N, world, plates, pools, span, path, legs, total, midX, midZ, reach, E, sheetN;
  /* four or five rows of layers, read from back to front; the rail joins them */
  let lists = {}; // matrices of each layer, by layer number
  function build() {
    lists = {};
    if (world) { scene.remove(world); world.traverse(o => { o.geometry?.dispose(); if (o.isInstancedMesh) o.dispose() }) }
    M = model(); U = M.hidden; N = M.layers.length; world = new THREE.Group(); scene.add(world); plates = []; pools = []; span = []; path = []; let x = 0, z = 0;
    const longest = Math.max(...M.layers.flatMap(l => l.mats.map(m => m[2]))) / U, pitchZ = Math.max(longest, 3.6) + 2.2;
    const lines = g => new THREE.LineSegments(new THREE.EdgesGeometry(g), line);
    const plate = (layer, m, i) => { const g = new THREE.BoxGeometry(.14, m[1] / U, m[2] / U), o = new THREE.Mesh(g, mats[ink(m)]); o.position.set(x, 0, z); o.add(lines(g)); o.userData = {layer, m, i}; world.add(o); plates.push(o); x += GAP };
    sheetN = Math.ceil(M.vocab / U / SHEET); E = ['E', M.hidden, M.vocab, 'emb', [`One row per vocabulary entry, drawn folded into ${sheetN} sheets`, `词表每个条目一行，折叠成 ${sheetN} 张绘制`]];
    const sheets = () => { const a = x; for (let i = 0; i < sheetN; i++) { const g = new THREE.BoxGeometry(.05, 1, Math.min(SHEET, M.vocab / U - i * SHEET)), o = new THREE.Mesh(g, mats.x); o.position.set(x, 0, z); o.add(lines(g)); o.userData = {layer: 0, m: E, i: 0}; world.add(o); plates.push(o); x += .1 } span.push([a, x, z]); x += PAD };
    // each small plate stands for one expert, height = vector width, length = expert width
    const pool = (layer, e, i, m) => {
      const w = e.w / U, n = e.n / (e.per || 1), deep = Math.ceil(n / M.across), o = new THREE.InstancedMesh(new THREE.BoxGeometry(.045, (e.h || U) / U, w * .86), exMat, n);
      for (let k = 0; k < n; k++) { dummy.position.set(x + Math.floor(k / M.across) * .09, 0, z + (k % M.across - (M.across - 1) / 2) * w); dummy.updateMatrix(); o.setMatrixAt(k, dummy.matrix); o.setColorAt(k, tint.off) }
      o.userData = {layer, m, i, x0: x, x1: x + deep * .09, z}; o.position.set(0, 0, 0); world.add(o); pools.push(o); x += deep * .09 + .2;
    };
    const rail = (a, b) => { const d = b.clone().sub(a), o = new THREE.Mesh(new THREE.BoxGeometry(Math.abs(d.x) + .05, .05, Math.abs(d.z) + .05), railMat); o.position.copy(a).add(b).multiplyScalar(.5); world.add(o) };
    x = -(sheetN * .1 + 1.3); path.push(P3(x - .6, z)); sheets(); x = 0;
    M.layers.forEach((L, n) => {
      const l = n + 1, a = x, list = parts(l); list.forEach((m, i) => m.pool ? pool(l, L.experts, i, m) : plate(l, m, i)); span.push([a, x - GAP, z]); x += PAD;
      if (l % M.row === 0 || l === N) { path.push(P3(x - .3, z)); if (l < N) { z += pitchZ; x = 0; path.push(P3(path.at(-1).x, z - pitchZ / 2), P3(-.8, z - pitchZ / 2), P3(-.8, z)) } }
    });
    span.push([x - .3, x + .2, z]); path.at(-1).x += .4; path.forEach((p, i) => i && rail(path[i - 1], p));
    legs = path.map((p, i) => i ? p.distanceTo(path[i - 1]) : 0); total = legs.reduce((a, b) => a + b); const right = Math.max(...path.map(p => p.x)); midX = (right + path[0].x) / 2; midZ = z / 2; reach = Math.hypot(right - path[0].x, z + 3.6) * 1.12;
  }
  const parts = l => { const L = M.layers[l - 1]; return lists[l] ??= [...L.mats, ...L.ffn, ...(L.experts ? [Object.assign(['Experts', L.experts.h || M.hidden, L.experts.w, 'mlp', L.experts.per ? [`${L.experts.n} experts, ${L.experts.pick} used per token. One plate stands for ${L.experts.per} experts, and each expert holds three matrices of this size`, `${L.experts.n} 个专家，每个词元用 ${L.experts.pick} 个。每片代表 ${L.experts.per} 个专家，每个专家含三个这种尺寸的矩阵`] : [`${L.experts.n} experts, ${L.experts.pick} used per token. One plate per expert, each holds three matrices of this size`, `${L.experts.n} 个专家，每个词元用 ${L.experts.pick} 个。每片代表一个专家，各含三个这种尺寸的矩阵`], 3 * L.experts.n], {pool: true})] : [])] };
  const listOf = l => l === 0 || l === N + 1 ? [E] : parts(l);
  build();
  const along = k => { let d = k * total, i = 1; while (i < path.length - 1 && d > legs[i]) d -= legs[i++]; return path[i - 1].clone().lerp(path[i], Math.min(1, d / legs[i])) };
  const bead = new THREE.Mesh(new THREE.BoxGeometry(.12, 1.25, .12), hotMat); bead.visible = false; scene.add(bead);
  let yaw = .62, pitch = .5, dist = 1, at = 0, zoom = 1, cur = {x: midX, z: midZ, d: 0}, goal = {...cur}, hover = null, run = 0, queued = 0, seen = true;
  const target = () => { const [a, b, c] = span[at]; goal = at ? {x: (a + b) / 2, z: c, d: Math.max(11, (b - a) * 2.6)} : {x: midX, z: midZ, d: fit()} };
  const fit = () => reach / (2 * Math.tan(cam.fov * Math.PI / 360) * Math.min(1.35, cam.aspect));
  function render() {
    queued = 0; const e = still() ? 1 : .14; cur.x += (goal.x - cur.x) * e; cur.z += (goal.z - cur.z) * e; cur.d += (goal.d - cur.d) * e;
    const d = cur.d * zoom, c = Math.cos(pitch), y = yaw; cam.position.set(cur.x + d * Math.sin(y) * c, d * Math.sin(pitch), cur.z + d * Math.cos(y) * c); cam.lookAt(cur.x, at ? 0 : -1, cur.z);
    for (const o of plates) { const u = o.userData, near = run && Math.abs(o.position.x - bead.position.x) < .3 && Math.abs(o.position.z - bead.position.z) < .1, on = near || (hover && hover.layer === u.layer && hover.i === u.i); o.material = on ? hotMat : mats[ink(u.m)] }
    shadePools(); gl.render(scene, cam); place();
    if (Math.abs(goal.x - cur.x) > .01 || Math.abs(goal.z - cur.z) > .01 || Math.abs(goal.d - cur.d) > .01) ask();
  }
  /* experts: lit when the recorded token chose them, or when hovered or passed */
  let lit = '';
  function shadePools() {
    const w = run ? where() : -1, key = [M.name, at, w, hover?.layer, hover?.i, picks?.key(), hotMat.color.getHex()].join(); if (key === lit) return; lit = key;
    for (const o of pools) { const u = o.userData, chosen = picks?.of(u.layer), all = !chosen && u.layer === w || hover && hover.layer === u.layer && hover.i === u.i && !chosen; for (let k = 0; k < o.count; k++) o.setColorAt(k, all || chosen?.includes(k) ? tint.on : tint.off); o.instanceColor.needsUpdate = true }
  }
  const ask = () => { if (!queued && seen) queued = requestAnimationFrame(render) };
  function place() { // label beside the hovered plate, or the travelling token
    const tag = $('tag'), same = p => p.userData.layer === hover.layer && p.userData.i === hover.i, big3 = !run && hover && pools.find(same), o = run ? bead : hover && (plates.find(same) || big3); tag.hidden = !o; if (!o) return;
    const v = new THREE.Vector3(big3 ? (big3.userData.x0 + big3.userData.x1) / 2 : o.position.x, run ? .9 : hover.m[1] / U / 2, big3 ? big3.userData.z : o.position.z).project(cam), w = box.clientWidth, h = box.clientHeight;
    tag.textContent = run ? name(where()) : `${name(hover.layer)} · ${mname(hover.m[0])} · ${big(hover.m[1])} × ${big(hover.m[2])}`;
    tag.style.transform = `translate(${Math.max(0, Math.min(w - tag.offsetWidth, (v.x + 1) / 2 * w - tag.offsetWidth / 2))}px,${Math.max(0, (1 - v.y) / 2 * h - 40)}px)`;
  }
  const where = () => { let k = 0; span.forEach(([a, , c], i) => { if (c < bead.position.z - .1 || (Math.abs(c - bead.position.z) < .1 && bead.position.x >= a - .2)) k = i }); return k };
  const mname = n => n === 'Experts' ? (lang() ? '专家' : n) : n === 'Shared expert' ? (lang() ? '共享专家' : n) : n;
  const name = i => i === N + 1 ? t('out') : !i ? t('emb') : (lang() ? `第 ${i} 层` : `Layer ${i}`);
  function text() {
    const l = Math.min(N + 1, +$('lay3').value), list = listOf(l), inside = l && l <= N, z = lang(), sum = list.reduce((s, m) => s + m[1] * m[2] * (m[5] || 1), 0), num = v => v >= 1e9 ? (z ? `${(v / 1e8).toFixed(1)} 亿` : `${(v / 1e9).toFixed(2)} billion`) : v >= 1e8 && z ? `${(v / 1e8).toFixed(1)} 亿` : z ? `${big(Math.round(v / 1e4))} 万` : `${(v / 1e6).toFixed(1)} million`;
    $('lay3').max = N + 1; $('layL').textContent = name(l); box.setAttribute('aria-label', z ? `${M.name} 全部 ${N} 层的三维图` : `3D view of all ${N} layers of ${M.name}`);
    $('lt').textContent = inside ? `${name(l)} · ${D(M.layers[l - 1].name)}` : name(l);
    $('lp').textContent = l > N && M.tied ? (z ? '输出层直接复用词嵌入表，不另占参数。' : 'The output step reuses the embedding table, so it adds no parameters of its own.') : l > N ? (z ? `输出层有自己的表，尺寸与词嵌入相同：${num(sum)}个参数。` : `The output step has its own table of the same size: ${num(sum)} parameters.`) : z ? `${inside ? '这些矩阵共 ' : ''}${num(sum)}个参数。` : `${num(sum)} parameters${inside ? ' in these matrices' : ''}.`;
    const got = inside && picks?.of(l); if (got) $('lp').textContent += ' ' + t('lit').replace('#', picks.word());
    $('plates').innerHTML = list.map((m, i) => `<button data-i="${i}"><i style="background:var(--c-${ink(m)})"></i><b>${mname(m[0])}</b><span>${big(m[1])} × ${big(m[2])}</span><small>${D(m[4])}</small></button>`).join('');
    ask();
  }
  function paint() {
    const e = document.createElement('i'); box.append(e); const g = v => (e.style.color = `var(--${v})`, new THREE.Color(getComputedStyle(e).color));
    for (const k in mats) mats[k].color.copy(g('c-' + k)); hotMat.color.copy(g('c-hot')); hotMat.emissive.copy(g('c-hot')).multiplyScalar(.35); line.color.copy(g('ink')); railMat.color.copy(g('ink')); tint.off.copy(mats.f.color).multiplyScalar(.62); tint.on.copy(hotMat.color); lit = ''; e.remove(); ask();
  }
  const show = l => { at = l; zoom = 1; $('lay3').value = l; target(); text() };
  $('lay3').oninput = e => { halt(); show(+e.target.value) }; $('all3').onclick = () => { halt(); show(0) };
  $('zin').onclick = () => { zoom = Math.max(.35, zoom / 1.3); ask() }; $('zout').onclick = () => { zoom = Math.min(3, zoom * 1.3); ask() };
  const list = $('plates'), hit = e => { const b = e.target.closest?.('[data-i]'); const l = +$('lay3').value; hover = b && l <= N ? {layer: l, i: +b.dataset.i, m: listOf(l)[+b.dataset.i]} : null; ask() };
  list.addEventListener('pointerover', hit); list.addEventListener('pointerleave', () => { hover = null; ask() }); list.addEventListener('focusin', hit); list.addEventListener('click', hit);
  /* drag to turn, tap a plate to open its layer */
  const ray = new THREE.Raycaster(), under = e => { const b = box.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2((e.clientX - b.left) / b.width * 2 - 1, 1 - (e.clientY - b.top) / b.height * 2), cam); return ray.intersectObjects([...plates, ...pools], false)[0]?.object.userData };
  let drag = null;
  box.addEventListener('pointerdown', e => { drag = {x: e.clientX, y: e.clientY, far: 0}; box.setPointerCapture(e.pointerId) });
  box.addEventListener('pointermove', e => { if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.far += Math.abs(dx) + Math.abs(dy); drag.x = e.clientX; drag.y = e.clientY; yaw -= dx * .006; pitch = Math.max(-.2, Math.min(1.4, pitch + dy * .005)); return ask() } if (e.pointerType === 'mouse' && !run) { hover = under(e) || null; list.querySelectorAll('button').forEach((b, i) => b.classList.toggle('on', !!hover && hover.layer === +$('lay3').value && hover.i === i)); ask() } });
  box.addEventListener('pointerup', e => { const tap = drag && drag.far < 6; drag = null; if (tap) { const u = under(e); if (u) { halt(); show(u.layer) } } }); box.addEventListener('pointercancel', () => drag = null); box.addEventListener('pointerleave', () => { if (!drag) { hover = null; ask() } });
  /* one token's trip through all layers */
  function halt() { cancelAnimationFrame(run); run = 0; bead.visible = false; ask() }
  $('send').onclick = () => {
    if (run) return halt(); hover = null; show(0); bead.visible = true; let last = -1; const t0 = performance.now(), ms = still() ? 1 : 22000;
    const go = now => { const k = Math.min(1, (now - t0) / ms); bead.position.copy(along(k)); const w = where(); if (w !== last) { last = w; $('lay3').value = w; text() } ask(); if (k < 1) run = requestAnimationFrame(go); else halt() }; run = requestAnimationFrame(go);
  };
  const size = new ResizeObserver(() => { const w = box.clientWidth, h = box.clientHeight; if (!w) return; gl.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); const first = !cur.d; target(); if (first) cur = {...goal}; ask() }); size.observe(box);
  const sight = new IntersectionObserver(e => { seen = e[0].isIntersecting; ask() }); sight.observe(box);
  const swap = () => { halt(); hover = null; build(); at = 0; zoom = 1; $('lay3').value = 0; target(); cur = {...goal}; text() };
  paint(); return {text, paint, show, swap, ask, stats: () => ({plates: plates.length, experts: pools.reduce((s, o) => s + o.count, 0), calls: gl.info.render.calls})};
}
