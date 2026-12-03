import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Nonogram solver, three stages, all deterministic (work-counted budgets,
// fixed seeds, no clock, no randomness):
//  1. divide-and-concur (RRR): min-cost placement projections per row and
//     column, relaxed until the row and column projections agree.
//  2. guided DFS: exact line solving, branching on the cell the beliefs are
//     most sure about, likeliest value first.
//  3. exact probing DFS as a last resort.
// Cells: 0 unknown, 1 filled, 2 empty.
const U = 0, F = 1, E = 2;
// Scratch reused by every line solve (single-threaded, never re-entered).
const SC = {
  emp: new Int32Array(81), fil: new Int32Array(81),
  fwd: new Uint8Array(81 * 81), bwd: new Uint8Array(81 * 82),
  canE: new Uint8Array(80), mark: new Int32Array(81),
  rB: new Int8Array(80), rO: new Int8Array(80), cB: new Int8Array(80), cO: new Int8Array(80),
};

// Solve one line exactly: write into `out` every cell all arrangements of
// `clue` consistent with `line` agree on. Returns false on contradiction.
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length, { emp, fil, fwd, bwd, canE, mark } = SC;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === E ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === F ? 1 : 0);
  }
  const noE = (a, b) => emp[b] - emp[a] === 0;
  const noF = (a, b) => fil[b] - fil[a] === 0;
  const W1 = L + 1;
  emp[0] = 0; fil[0] = 0;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) { bwd[j * W2 + L] = 0; bwd[j * W2 + L + 1] = 0; }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) canE[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  for (let c = 0; c <= L; c++) mark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

function verify(p, g) {
  const { W, H, rows, cols } = p;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === F) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(g.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) if (!same(clueOf(Array.from({ length: H }, (_, y) => g[y * W + x])), cols[x])) return false;
  return true;
}

// Line solving to a fixed point on grid (in place). Returns 'solved' |
// 'stuck' | 'contradiction'. `work` counts line solves; stops at budget.
function lineSolve(p, g, budget, dR, dC) {
  const { W, H, rows, cols } = p;
  const rD = dR ?? new Uint8Array(H).fill(1);
  const cD = dC ?? new Uint8Array(W).fill(1);
  const { rB, rO, cB, cO } = SC;
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      let un = 0;
      for (let x = 0; x < W; x++) { rB[x] = g[y * W + x]; if (rB[x] === U) un++; }
      if (un === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rB.subarray(0, W), rows[y], rO.subarray(0, W))) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) if (rO[x] !== rB[x]) { g[y * W + x] = rO[x]; cD[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let un = 0;
      for (let y = 0; y < H; y++) { cB[y] = g[y * W + x]; if (cB[y] === U) un++; }
      if (un === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(cB.subarray(0, H), cols[x], cO.subarray(0, H))) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) if (cO[y] !== cB[y]) { g[y * W + x] = cO[y]; rD[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return { status: 'stuck', work };
  return { status: verify(p, g) ? 'solved' : 'contradiction', work };
}

// One trial: set one cell on a copy and line-solve from its row/column.
function trial(p, g, cell, v, budget) {
  const { W, H } = p;
  const c = g.slice();
  c[cell] = v;
  const dR = new Uint8Array(H), dC = new Uint8Array(W);
  dR[(cell / W) | 0] = 1;
  dC[cell % W] = 1;
  const r = lineSolve(p, c, budget, dR, dC);
  return { grid: c, status: r.status, work: r.work };
}

// Probing: line-solve, then try every unknown cell both ways; a value that
// contradicts is ruled out, cells both trials agree on are set.
function probe(p, g, budget) {
  let work = 0;
  let r = lineSolve(p, g, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== U) continue;
      const a = trial(p, g, cell, F, budget - work);
      work += a.work;
      if (a.status === 'solved') { g.set(a.grid); return { status: 'solved', work }; }
      const b = trial(p, g, cell, E, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') { g.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { g.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) { g[i] = a.grid[i]; changed = true; }
        }
        if (changed) {
          r = lineSolve(p, g, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// Branch cell: first unknown cell of the line with fewest unknowns.
function branchCell(p, g) {
  const { W, H } = p;
  let best = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

// Exact depth-first search with probing at every node, within a work budget.
function exactSearch(p, budget) {
  let work = 0, out = false;
  const visit = (g) => {
    if (out) return null;
    const r = probe(p, g, budget - work);
    work += r.work;
    if (work > budget) { out = true; return null; }
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return g;
    const cell = branchCell(p, g);
    for (const v of [F, E]) {
      const c = g.slice();
      c[cell] = v;
      const s = visit(c);
      if (s) return s;
      if (out) return null;
    }
    return null;
  };
  return visit(new Int8Array(p.W * p.H));
}

// Nearest valid placement to values v under clue: DP minimizing
// sum (place[i]-v[i])^2. Returns Uint8Array of 0/1.
function projectLine(v, clue) {
  const L = v.length, k = clue.length;
  const pe = new Float64Array(L + 1), pf = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) { pe[i + 1] = pe[i] + v[i] * v[i]; pf[i + 1] = pf[i] + (1 - v[i]) * (1 - v[i]); }
  const INF = 1e18;
  const dp = new Float64Array((k + 1) * (L + 1)).fill(INF);
  const ch = new Int8Array((k + 1) * (L + 1));
  for (let i = 0; i <= L; i++) dp[i] = pe[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let best = dp[j * (L + 1) + i - 1] + v[i - 1] * v[i - 1];
      let c = 0;
      const s = i - len;
      if (s >= 0) {
        const prev = j === 1 ? dp[s] : (s >= 1 ? dp[(j - 1) * (L + 1) + s - 1] + v[s - 1] * v[s - 1] : INF);
        const cost = prev + (pf[i] - pf[s]);
        if (cost < best) { best = cost; c = 1; }
      }
      dp[j * (L + 1) + i] = best;
      ch[j * (L + 1) + i] = c;
    }
  }
  const out = new Uint8Array(L);
  let j = k, i = L;
  while (j > 0) {
    if (ch[j * (L + 1) + i] === 1) {
      const len = clue[j - 1];
      for (let t = i - len; t < i; t++) out[t] = 1;
      i = i - len - 1;
      j--;
    } else {
      i--;
    }
  }
  return out;
}

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

// Divide-and-concur: beliefs x, column projection y, row projection of
// 2y-x as z, then x += beta*(z-y). Returns the solution grid when the two
// projections agree on a valid grid, else the final beliefs x.
function dnc(p, iters, beta, seed) {
  const { W, H } = p;
  const n = W * H;
  const x = new Float64Array(n);
  let tot = 0;
  for (const r of p.rows) for (const c of r) tot += c;
  const dens = tot / n;
  const rnd = lcg(seed);
  for (let i = 0; i < n; i++) x[i] = dens + (rnd() - 0.5) * 0.2;
  const y = new Float64Array(n), z = new Float64Array(n);
  let bestD = Infinity, lastBest = 0;
  const tmp = new Float64Array(Math.max(W, H));
  for (let it = 0; it < iters; it++) {
    for (let cx = 0; cx < W; cx++) {
      for (let ry = 0; ry < H; ry++) tmp[ry] = x[ry * W + cx];
      const pr = projectLine(tmp.subarray(0, H), p.cols[cx]);
      for (let ry = 0; ry < H; ry++) y[ry * W + cx] = pr[ry];
    }
    for (let ry = 0; ry < H; ry++) {
      for (let cx = 0; cx < W; cx++) tmp[cx] = 2 * y[ry * W + cx] - x[ry * W + cx];
      const pr = projectLine(tmp.subarray(0, W), p.rows[ry]);
      for (let cx = 0; cx < W; cx++) z[ry * W + cx] = pr[cx];
    }
    let disagree = 0;
    for (let i = 0; i < n; i++) {
      if (z[i] !== y[i]) disagree++;
      x[i] += beta * (z[i] - y[i]);
    }
    if (disagree < bestD) { bestD = disagree; lastBest = it; }
    if (it - lastBest > 300) break;
    if (disagree === 0) {
      const g = new Int8Array(n);
      for (let i = 0; i < n; i++) g[i] = z[i];
      if (verify(p, g)) return { grid: g, x };
      return { grid: null, x };
    }
  }
  const g = new Int8Array(n);
  for (let i = 0; i < n; i++) g[i] = x[i] > 0.5 ? 1 : 0;
  if (verify(p, g)) return { grid: g, x };
  for (const src of [y, z]) {
    for (let i = 0; i < n; i++) g[i] = src[i] > 0.5 ? 1 : 0;
    if (verify(p, g)) return { grid: g, x };
  }
  return { grid: null, x };
}

function parse(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const area = p.W * p.H;
  const seed = 12345 + p.W * 131 + p.H * 17;
  let sol = null;
  if (area < 2500) {
    sol = exactSearch(p, 8000 + area * 45);
    if (!sol) {
      const d1 = dnc(p, 600, 0.2, seed);
      if (d1.grid) sol = d1.grid;
    }
  } else {
    const d1 = dnc(p, 1200, 0.2, seed);
    if (d1.grid) sol = d1.grid;
    if (!sol) sol = exactSearch(p, 30000);
  }
  sol = sol ?? new Int8Array(p.W * p.H);
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += sol[y * p.W + x] === F ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
