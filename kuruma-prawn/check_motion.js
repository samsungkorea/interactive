// Runs the real viewer animation and measures how close different appendages get while moving.
//   THREE_DIR=<unpacked three@0.147.0 package> node check_motion.js [--shots dir]
// Uses reference/anatomy_samples.json (written by export_rig.py): sample points + radii per node.
const fs = require('fs'), path = require('path'), http = require('http');
const { chromium } = require('playwright');
const HERE = __dirname, THREE = process.env.THREE_DIR;
const shotDir = process.argv.includes('--shots') ? process.argv[process.argv.indexOf('--shots') + 1] : null;

let html = fs.readFileSync(path.join(HERE, 'viewer/index.html'), 'utf8')
  .replace(/\/_blob\/[0-9a-f]+/, 'rig.glb')
  .replace('let last=performance.now(),T=0;',
    'window.__setView=v=>{ctl.enableDamping=false;cam.position.set(...v.p);ctl.target.set(...v.t);ctl.update()};' +
    'window.__T=null;window.__flip=flip;window.__m=()=>model;let last=performance.now(),T=0;')
  .replace('r.render(scene,cam);', 'if(!window.__noR)r.render(scene,cam);')
  .replace('last=now;', 'last=now;if(window.__T!==null){dt=Math.min(window.__T,.04);window.__T-=dt}');
if (!html.includes('window.__T-=dt')) throw new Error('viewer hooks did not apply');

const srv = http.createServer((q, s) => {
  if (q.url === '/') return s.end(html);
  if (q.url === '/rig.glb') return fs.createReadStream(path.join(HERE, 'kuruma_prawn_rig.glb')).pipe(s);
  s.statusCode = 404; s.end();
}).listen(0);

(async () => {
  const port = srv.address().port;
  const b = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 900, height: 600 } });
  const errs = []; p.on('pageerror', e => errs.push(e.message));
  await p.route('https://cdn.jsdelivr.net/npm/three@0.147.0/**', r => r.fulfill({ path: path.join(THREE, r.request().url().split('three@0.147.0/')[1]) }));
  await p.goto(`http://localhost:${port}/`);
  await p.waitForFunction(() => !document.getElementById('load'), null, { timeout: 120000 });
  const samples = JSON.parse(fs.readFileSync(path.join(HERE, 'reference/anatomy_samples.json')));
  await p.evaluate(s => { window.__shots = s }, !!shotDir);
  await p.evaluate(S => {
    window.__noR = !window.__shots;
    document.getElementById('auto').checked = false; document.getElementById('ui').style.display = 'none';
    const m = window.__m();
    window.__cl = S.map(s => ({ o: m.getObjectByName(s.node), node: s.node, app: s.node.split('_').slice(1, 4).join('_'), p: s.p, r: s.r, w: new Float32Array(s.p.length) }));
    window.__measure = () => {
      m.updateMatrixWorld(true);
      const sc = new THREE.Vector3(); m.getObjectByName('Body').getWorldScale(sc);
      const apps = {};
      for (const c of __cl) {
        const e = c.o.matrixWorld.elements, P = c.p, W = c.w;
        for (let i = 0; i < P.length; i += 3) {
          W[i] = e[0] * P[i] + e[4] * P[i + 1] + e[8] * P[i + 2] + e[12];
          W[i + 1] = e[1] * P[i] + e[5] * P[i + 1] + e[9] * P[i + 2] + e[13];
          W[i + 2] = e[2] * P[i] + e[6] * P[i + 1] + e[10] * P[i + 2] + e[14];
        }
        (apps[c.app] = apps[c.app] || []).push(c);
      }
      const box = {};
      for (const k in apps) { const bx = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; let rm = 0;
        for (const c of apps[k]) { for (let i = 0; i < c.w.length; i += 3) for (let a = 0; a < 3; a++) { bx[a] = Math.min(bx[a], c.w[i + a]); bx[3 + a] = Math.max(bx[3 + a], c.w[i + a]) } for (const r of c.r) rm = Math.max(rm, r) }
        box[k] = [bx, rm * sc.x] }
      const keys = Object.keys(apps), out = [];
      for (let x = 0; x < keys.length; x++) for (let y = x + 1; y < keys.length; y++) {
        const [A, ra] = box[keys[x]], [B, rb] = box[keys[y]], g = ra + rb;
        if (A[0] > B[3] + g || B[0] > A[3] + g || A[1] > B[4] + g || B[1] > A[4] + g || A[2] > B[5] + g || B[2] > A[5] + g) continue;
        let best = 1e9, bn = '';
        for (const c of apps[keys[x]]) for (const d of apps[keys[y]]) {
          const P = c.w, Q = d.w;
          for (let i = 0; i < P.length; i += 3) { const ri = c.r[i / 3] * sc.x;
            for (let j = 0; j < Q.length; j += 3) {
              const dx = P[i] - Q[j], dy = P[i + 1] - Q[j + 1], dz = P[i + 2] - Q[j + 2];
              const v = Math.sqrt(dx * dx + dy * dy + dz * dz) - ri - d.r[j / 3] * sc.x; if (v < best) { best = v; bn = c.node.split('_').pop() + '/' + d.node.split('_').pop() } } }
        }
        if (best < 0.02 * sc.x) out.push([keys[x], keys[y], best / sc.x, bn]);
      }
      return out;
    };
  }, samples);
  const worst = {};
  const run = async (label, n, dt, view) => {
    for (let i = 0; i < n; i++) {
      await p.evaluate(dt => { window.__T = dt }, dt);
      await p.waitForFunction(() => window.__T <= 0, null, { timeout: 60000 });
      for (const [a, c, d, bn] of await p.evaluate(() => window.__measure())) {
        const k = a + ' ~ ' + c; if (!worst[k] || d < worst[k].d) worst[k] = { d, when: label, i, bn };
      }
      if (shotDir && view && i % view.every === 0) { await p.evaluate(v => { window.__setView(v); window.__noR = false }, view); await p.waitForTimeout(400); await p.screenshot({ path: path.join(shotDir, `${label}_${view.name}_${i}.png`) }) }
    }
  };
  const rest = await p.evaluate(() => { window.__T = 0; return window.__measure() });
  await run('walk', 90, 0.03, { name: 'front', every: 30, p: [-16, 1.5, 0], t: [-3, -0.5, 0] });
  await p.evaluate(() => window.__flip());
  await run('flip', 70, 0.012, { name: 'side', every: 24, p: [0, 0, 20], t: [0, 0, 0] });
  await run('after', 40, 0.03);
  const rows = Object.entries(worst).sort((a, b) => a[1].d - b[1].d);
  const bad = rows.filter(r => r[1].d < 0);
  const nm = k => k.replace(/W_1(\d)_(-?1)/g, (_, n, s) => `leg${n}${s > 0 ? 'L' : 'R'}`).replace(/(P\d)_2\d_(-?1)/g, (_, n, s) => `swim${n[1]}${s > 0 ? 'L' : 'R'}`);
  console.log('pairs touching at rest pose:', rest.filter(r => r[2] < 0).length);
  console.log('pairs that intersect while moving:', bad.length);
  for (const [k, v] of rows.slice(0, 25)) console.log(' ', nm(k).padEnd(28), (v.d / 0.04).toFixed(2).padStart(7), 'px', v.when, v.i, 'segments', v.bn);
  console.log('page errors', errs);
  await b.close(); srv.close();
  process.exit(bad.length ? 1 : 0);
})();
