// An optimal-parse deflate, in the manner of zopfli, written from scratch.
//
// deflateOptimal(raw) returns a zlib stream of `raw` (a Uint8Array) that is
// usually a few percent smaller than zlib's own level-9 stream of the same
// bytes, at the cost of far more CPU: it searches matches with hash chains,
// picks the edit sequence by a shortest-path dynamic program over the exact
// bit costs of the Huffman codes it will write, and rebuilds those codes
// from the parse's frequencies, three iterations over. Deterministic by
// construction: fixed block size, fixed chain limit, fixed tie-breaks, no
// clock or randomness anywhere. A stream it writes always inflates back to
// the input bytes; the caller keeps it only when it is smaller than zlib's.
//
// The win over zlib's lazy matching is the parse: zlib takes the first good
// match it finds, this one takes the cheapest whole sequence. The cost is
// time, so the caller only runs it where the stream is large enough for the
// saving to matter.

/** Filtered bytes per deflate block. */
const BLOCK = 262144;
/** Hash-chain steps per position when searching a match. */
const MAX_CHAIN = 128;
/** The longest distance a match may reach back. */
const MAX_DIST = 32768;
/** The longest match deflate allows. */
const MAX_MATCH = 258;

// ---- DEFLATE tables (RFC 1951) ----
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/** The length symbol (257..285) of a match length. */
function lenSym(len) {
  let lo = 0, hi = 28;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (LEN_BASE[mid] <= len) lo = mid; else hi = mid - 1; }
  return 257 + lo;
}
/** The distance symbol (0..29) of a match distance. */
function distSym(d) {
  let s = 0;
  while (s < 29 && DIST_BASE[s + 1] <= d) s++;
  return s;
}

/** Bits of the length code plus its extra bits, by match length. */
const LEN_BITS = new Int32Array(259);
for (let l = 3; l <= 258; l++) {
  const s = lenSym(l);
  LEN_BITS[l] = (s <= 279 ? 7 : 8) + LEN_EXTRA[s - 257];
}
/** Extra bits of the distance code, by distance. */
const DIST_BITS = new Int32Array(MAX_DIST + 1);
for (let d = 1; d <= MAX_DIST; d++) DIST_BITS[d] = DIST_EXTRA[distSym(d)];
/** Fixed-Huffman literal bit lengths. */
const LIT_BITS = new Int32Array(256);
for (let b = 0; b < 256; b++) LIT_BITS[b] = b < 144 ? 8 : 9;

/** Adler-32 (zlib's checksum) of bytes. */
function adler32(bytes) {
  let a = 1, b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---- Bit writer ----
// Bits pack least-significant first; a Huffman code is written most-
// significant bit first, extra bits least-significant first (RFC 1951).
class BitWriter {
  constructor() { this.bytes = []; this.bitbuf = 0; this.bitcnt = 0; }
  writeBits(value, count) {
    this.bitbuf |= (value & ((1 << count) - 1)) << this.bitcnt;
    this.bitcnt += count;
    while (this.bitcnt >= 8) { this.bytes.push(this.bitbuf & 0xff); this.bitbuf >>>= 8; this.bitcnt -= 8; }
  }
  writeCode(code, count) {
    for (let k = count - 1; k >= 0; k--) this.writeBits((code >> k) & 1, 1);
  }
  finish() {
    if (this.bitcnt > 0) { this.bytes.push(this.bitbuf & 0xff); this.bitbuf = 0; this.bitcnt = 0; }
    return Uint8Array.from(this.bytes);
  }
}

// ---- Longest match at each position (hash chains, per block) ----
function longestMatches(data, start, end) {
  const n = end - start;
  const bestLen = new Int32Array(n);
  const bestDist = new Int32Array(n);
  const head = new Int32Array(65536).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    const pos = start + i;
    let len = 0, dist = 0;
    if (i + 3 <= n) {
      const h = (Math.imul(((data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2]), 2654435761) >>> 16) & 0xffff;
      let cand = head[h];
      let steps = 0;
      const maxLen = Math.min(MAX_MATCH, n - i);
      while (cand !== -1 && steps < MAX_CHAIN) {
        const d = i - cand;
        if (d > MAX_DIST) break;
        // Skip candidates that cannot beat the current best: the byte at
        // the best length must match first.
        if (len < maxLen && data[start + cand + len] === data[pos + len]) {
          let l = 0;
          while (l < maxLen && data[start + cand + l] === data[pos + l]) l++;
          if (l > len) { len = l; dist = d; if (len >= maxLen) break; }
        }
        cand = prev[cand];
        steps++;
      }
      prev[i] = head[h];
      head[h] = i;
    }
    bestLen[i] = len;
    bestDist[i] = dist;
  }
  return { bestLen, bestDist };
}

// ---- Shortest-path parse of one block, driven by cost tables ----
// The dynamic program walks the block once: from each position it prices a
// literal and every length of that position's longest match, and keeps the
// cheapest way to reach each later position. Backtracking gives the tokens.
function parseBlock(data, start, end, matchInfo, litCost, lenCost, distCost) {
  const n = end - start;
  const { bestLen, bestDist } = matchInfo;
  const cost = new Float64Array(n + 1).fill(Infinity);
  const choiceLen = new Int32Array(n + 1); // 1 = literal, else match length
  const choiceDist = new Int32Array(n + 1);
  cost[0] = 0;
  for (let i = 0; i < n; i++) {
    const ci = cost[i];
    if (ci === Infinity) continue;
    const cl = ci + litCost[data[start + i]];
    if (cl < cost[i + 1]) { cost[i + 1] = cl; choiceLen[i + 1] = 1; }
    const ml = bestLen[i];
    if (ml >= 3) {
      const db = distCost[bestDist[i]];
      for (let l = 3; l <= ml; l++) {
        const cm = ci + lenCost[l] + db;
        if (cm < cost[i + l]) { cost[i + l] = cm; choiceLen[i + l] = l; choiceDist[i + l] = bestDist[i]; }
      }
    }
  }
  const tokens = [];
  let j = n;
  while (j > 0) {
    const l = choiceLen[j];
    if (l === 1) { tokens.push({ lit: data[start + j - 1] }); j -= 1; }
    else { tokens.push({ len: l, dist: choiceDist[j] }); j -= l; }
  }
  tokens.reverse();
  return tokens;
}

// ---- Cost tables ----
function fixedCosts() {
  const litCost = new Float64Array(256);
  for (let b = 0; b < 256; b++) litCost[b] = LIT_BITS[b];
  const lenCost = new Float64Array(259);
  for (let l = 3; l <= 258; l++) lenCost[l] = LEN_BITS[l];
  const distCost = new Float64Array(MAX_DIST + 1);
  for (let d = 1; d <= MAX_DIST; d++) distCost[d] = 5 + DIST_BITS[d];
  return { litCost, lenCost, distCost };
}

function costsFromLengths(litLen, distLen) {
  const litCost = new Float64Array(256);
  for (let b = 0; b < 256; b++) litCost[b] = litLen[b];
  const lenCost = new Float64Array(259);
  for (let l = 3; l <= 258; l++) {
    const s = lenSym(l);
    lenCost[l] = litLen[s] + LEN_EXTRA[s - 257];
  }
  const distCost = new Float64Array(MAX_DIST + 1);
  for (let d = 1; d <= MAX_DIST; d++) {
    const s = distSym(d);
    distCost[d] = distLen[s] + DIST_EXTRA[s];
  }
  return { litCost, lenCost, distCost };
}

// ---- Length-limited Huffman code lengths ----
// An optimal (heap-built) tree when it fits in maxBits; otherwise Shannon
// lengths. Either way the result is repaired into a complete prefix code
// (Kraft sum exactly 1), which a decoder requires: an oversubscribed or
// incomplete set of lengths is rejected outright.
function huffmanLengths(freqs, maxBits) {
  const n = freqs.length;
  const lengths = new Array(n).fill(0);
  const used = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) used.push(i);
  if (used.length === 0) return lengths;
  if (used.length === 1) { lengths[used[0]] = 1; return lengths; }
  const heap = used.map((s) => ({ f: freqs[s], sym: s, left: null, right: null }));
  const swap = (a, b) => { const t = heap[a]; heap[a] = heap[b]; heap[b] = t; };
  const down = (i) => {
    for (;;) {
      const l = 2 * i + 1, r = l + 1;
      let m = i;
      if (l < heap.length && heap[l].f < heap[m].f) m = l;
      if (r < heap.length && heap[r].f < heap[m].f) m = r;
      if (m === i) break;
      swap(i, m); i = m;
    }
  };
  for (let i = (heap.length >> 1) - 1; i >= 0; i--) down(i);
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) { heap[0] = last; down(0); }
    return top;
  };
  const push = (node) => {
    heap.push(node);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p].f <= heap[i].f) break;
      swap(i, p); i = p;
    }
  };
  while (heap.length > 1) {
    const a = pop(), b = pop();
    push({ f: a.f + b.f, sym: -1, left: a, right: b });
  }
  const walk = (node, depth) => {
    if (node.sym >= 0) { lengths[node.sym] = depth; return; }
    walk(node.left, depth + 1);
    walk(node.right, depth + 1);
  };
  walk(heap[0], 0);
  let maxLen = 0;
  for (const s of used) if (lengths[s] > maxLen) maxLen = lengths[s];
  if (maxLen > maxBits) {
    let total = 0;
    for (const s of used) total += freqs[s];
    for (const s of used) {
      let l = Math.ceil(Math.log2(total / freqs[s]));
      if (l < 1) l = 1;
      if (l > maxBits) l = maxBits;
      lengths[s] = l;
    }
  }
  // Integer Kraft sum, scaled by 2^maxBits; a complete code sums to the scale.
  const scale = 1 << maxBits;
  const kraftInt = () => {
    let k = 0;
    for (const s of used) k += 1 << (maxBits - lengths[s]);
    return k;
  };
  while (kraftInt() > scale) {
    let worst = -1;
    for (const s of used) if (lengths[s] < maxBits && (worst < 0 || freqs[s] < freqs[worst])) worst = s;
    if (worst < 0) break;
    lengths[worst]++;
  }
  if (used.length >= 2) {
    while (kraftInt() < scale) {
      const d = scale - kraftInt();
      let v = 0;
      while (((d >> v) & 1) === 0) v++;
      const minLen = Math.max(2, maxBits - v);
      let worst = -1;
      for (const s of used) {
        if (lengths[s] >= minLen && (worst < 0 || lengths[s] > lengths[worst] || (lengths[s] === lengths[worst] && freqs[s] < freqs[worst]))) worst = s;
      }
      if (worst < 0) break;
      lengths[worst]--;
    }
  }
  return lengths;
}

// Canonical Huffman codes from lengths: symbol -> [code, bits].
function canonicalCodes(lengths) {
  const maxLen = Math.max(0, ...lengths);
  const blCount = new Array(maxLen + 1).fill(0);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const nextCode = new Array(maxLen + 1).fill(0);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) { code = (code + blCount[b - 1]) << 1; nextCode[b] = code; }
  const out = new Map();
  for (let s = 0; s < lengths.length; s++) {
    const l = lengths[s];
    if (l === 0) continue;
    out.set(s, [nextCode[l], l]);
    nextCode[l]++;
  }
  return out;
}

// A parse's symbol frequencies: literal/length counts (288) and distance counts (32).
function tokenFreqs(tokens) {
  const lit = new Array(288).fill(0);
  const dist = new Array(32).fill(0);
  for (const t of tokens) {
    if (t.lit !== undefined) lit[t.lit]++;
    else { lit[lenSym(t.len)]++; dist[distSym(t.dist)]++; }
  }
  lit[256] = 1; // end of block
  return { lit, dist };
}

// The code-length alphabet's order in the dynamic header.
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// Run-length encode the concatenated literal/length + distance code lengths
// into (symbol, extraBits, extraValue) triples for the dynamic header.
function rleCodeLengths(lengths) {
  const out = [];
  let i = 0;
  while (i < lengths.length) {
    const v = lengths[i];
    let run = 1;
    while (i + run < lengths.length && lengths[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) {
        const take = Math.min(138, left);
        out.push([18, 7, take - 11]);
        left -= take;
      }
      if (left >= 3) { out.push([17, 3, left - 3]); left = 0; }
      while (left > 0) { out.push([0, 0, 0]); left--; }
    } else {
      out.push([v, 0, 0]);
      let left = run - 1;
      while (left >= 3) {
        const take = Math.min(6, left);
        out.push([16, 2, take - 3]);
        left -= take;
      }
      while (left > 0) { out.push([v, 0, 0]); left--; }
    }
    i += run;
  }
  return out;
}

// ---- The encoder ----
// Three parses per block: fixed costs, then dynamic costs rebuilt from the
// previous parse's frequencies, twice. The last parse is written with code
// lengths rebuilt from its own frequencies.
export function deflateOptimal(data) {
  const w = new BitWriter();
  let at = 0;
  while (at < data.length) {
    const end = Math.min(data.length, at + BLOCK);
    const last = end === data.length;
    const matchInfo = longestMatches(data, at, end);
    let costs = fixedCosts();
    let tokens = null;
    for (let iter = 0; iter < 3; iter++) {
      tokens = parseBlock(data, at, end, matchInfo, costs.litCost, costs.lenCost, costs.distCost);
      const { lit, dist } = tokenFreqs(tokens);
      costs = costsFromLengths(huffmanLengths(lit, 15), huffmanLengths(dist, 15));
    }
    const { lit, dist } = tokenFreqs(tokens);
    const litLen = huffmanLengths(lit, 15);
    const distLen = huffmanLengths(dist, 15);
    let hlit = 257;
    for (let i = litLen.length - 1; i >= 257; i--) if (litLen[i] > 0) { hlit = i + 1; break; }
    let hdist = 1;
    for (let i = distLen.length - 1; i >= 1; i--) if (distLen[i] > 0) { hdist = i + 1; break; }
    const allLens = litLen.slice(0, hlit).concat(distLen.slice(0, hdist));
    const rle = rleCodeLengths(allLens);
    const clFreq = new Array(19).fill(0);
    for (const [s] of rle) clFreq[s]++;
    const clLen = huffmanLengths(clFreq, 7);
    // A code-length code of a single symbol is incomplete and a decoder
    // rejects it: give an unused symbol a length of 1 as well.
    if (clLen.filter((x) => x > 0).length < 2) {
      for (let s = 0; s < 19; s++) if (clLen[s] === 0) { clLen[s] = 1; break; }
    }
    let hclen = 4;
    for (let i = 18; i >= 4; i--) if (clLen[CL_ORDER[i]] > 0) { hclen = i + 1; break; }
    const litCodes = canonicalCodes(litLen);
    const distCodes = canonicalCodes(distLen);
    const clCodes = canonicalCodes(clLen);
    w.writeBits(last ? 1 : 0, 1);
    w.writeBits(2, 2); // BTYPE 10 = dynamic Huffman
    w.writeBits(hlit - 257, 5);
    w.writeBits(hdist - 1, 5);
    w.writeBits(hclen - 4, 4);
    for (let i = 0; i < hclen; i++) w.writeBits(clLen[CL_ORDER[i]], 3);
    for (const [s, eb, ev] of rle) {
      const [code, bits] = clCodes.get(s);
      w.writeCode(code, bits);
      if (eb > 0) w.writeBits(ev, eb);
    }
    for (const t of tokens) {
      if (t.lit !== undefined) {
        const [code, bits] = litCodes.get(t.lit);
        w.writeCode(code, bits);
      } else {
        const sym = lenSym(t.len);
        const [code, bits] = litCodes.get(sym);
        w.writeCode(code, bits);
        const extra = LEN_EXTRA[sym - 257];
        if (extra > 0) w.writeBits(t.len - LEN_BASE[sym - 257], extra);
        const ds = distSym(t.dist);
        const [dcode, dbits] = distCodes.get(ds);
        w.writeCode(dcode, dbits);
        const dextra = DIST_EXTRA[ds];
        if (dextra > 0) w.writeBits(t.dist - DIST_BASE[ds], dextra);
      }
    }
    const [ecode, ebits] = litCodes.get(256);
    w.writeCode(ecode, ebits);
    at = end;
  }
  const raw = w.finish();
  const out = new Uint8Array(2 + raw.length + 4);
  out[0] = 0x78; out[1] = 0x9c;
  out.set(raw, 2);
  new DataView(out.buffer).setUint32(2 + raw.length, adler32(data));
  return out;
}
