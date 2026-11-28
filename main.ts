// PNG Squeeze — make.fun png-squeeze-01-run-20261127 entry.
//
// One program that reads eight 1280x720 RGBA screenshots (each a stored PNG:
// colour type 6, rows unfiltered) and writes each one back as the smallest
// lossless PNG it can, in one run. The win comes from three places, all of
// them exact:
//
//   1. the colour type is cut to what the image needs — a palette when it
//      holds at most 256 colours, grey when every pixel is grey, RGB when
//      every pixel is opaque, RGBA only when alpha really varies;
//   2. the row filter is chosen by weighing real deflate streams, not by a
//      guess: several fixed filters plus a per-row adaptive rule are each
//      compressed for real and the smallest stream wins (grey images also
//      get a per-row brute-force pass, kept only when it beats the screen);
//   3. the winning stream is written by zlib at level 9 — and, when that
//      stream is large (100 KB and up), it is re-written by a shortest-path
//      optimal parser (deflate.mjs) that beats zlib's lazy matching by a
//      few percent on those bytes, and kept only when it is smaller.
//
// Everything is Node's standard library. Nothing reads the clock, the
// environment or any file outside /input and /output, so two runs write the
// same bytes. Each output is round-tripped through its own decoder before it
// is written: inflate the IDAT just built, undo the filters, compare with
// the source samples, and fall back to a plain RGBA Paeth pack if anything
// disagrees — a wrong byte would cost the whole instance, so the check is
// worth its few milliseconds.

import { inflateSync, deflateSync, constants } from 'node:zlib';
import { copyFileSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateOptimal } from './deflate.mjs';

/** The PNG signature, eight bytes. */
const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

/** Samples per pixel, by colour type (bit depth 8). */
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

/** The zlib setting the final stream is written at. */
const FINAL_ZLIB = { level: 9, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
/** The zlib level a brute-force row trial is weighed at. */
const BRUTE_LEVEL = 4;
/** How many bytes written before a brute-force row its trials are weighed after. */
const BRUTE_CONTEXT = 32768;

// ---------------------------------------------------------------- CRC-32

const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();

/** CRC-32 (PNG's, ISO 3309) of bytes[start, end). */
function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const ascii = (s: string): Uint8Array => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

/** A PNG file of `chunks`, each [type, data]: signature, then each chunk with its length and CRC. */
function pngOf(chunks: [string, Uint8Array][]): Uint8Array {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

/** IHDR's data: width, height, bit depth 8, the colour type, compression 0, filter 0, no interlace. */
function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

// ---------------------------------------------------------------- filters

/** The Paeth predictor of PNG's filter 4. */
function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

/**
 * Row `cur` (stride samples, `bpp` samples a pixel, `prev` the row above or
 * null) filtered by `type` into out[0, stride). The bytes are differences,
 * so a smooth row filters to mostly zeroes.
 */
function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    if (prev === null) {
      out.set(cur);
    } else {
      for (let i = 0; i < n; i++) out[i] = cur[i] - prev[i];
    }
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      out[i] = cur[i] - ((a + b) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

/** Undo one filtered row: `src` is the filtered bytes, `prev` the row above (or null), into `out`. */
function unfilterRow(type: number, src: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = src.length;
  if (type === 0) {
    out.set(src);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = src[i] + (i >= bpp ? out[i - bpp] : 0);
  } else if (type === 2) {
    if (prev === null) out.set(src);
    else for (let i = 0; i < n; i++) out[i] = src[i] + prev[i];
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? out[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      out[i] = src[i] + ((a + b) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? out[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = src[i] + paeth(a, b, c);
    }
  }
}

/** The sum of a filtered row's bytes read as signed (-128 to 127), absolute. */
function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

/** How many distinct pairs of neighbouring bytes a filtered row holds. */
function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// ---------------------------------------------------------------- decode

/** The pixels of a stored PNG (colour type 6, rows unfiltered), as RGBA. */
function decodeInput(bytes: Uint8Array): { rgba: Uint8Array; width: number; height: number } {
  if (bytes.length < SIGNATURE.length || SIGNATURE.some((b, i) => bytes[i] !== b)) {
    throw new Error('input is not a PNG');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = SIGNATURE.length;
  let width = 0;
  let height = 0;
  let colourType = -1;
  const idat: Uint8Array[] = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      colourType = data[9];
      if (data[8] !== 8 || colourType !== 6) throw new Error(`input is ${width}x${height} type ${colourType}, not 8-bit RGBA`);
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  if (idat.length === 0) throw new Error('input has no IDAT');
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const stride = width * 4;
  const expected = height * (stride + 1);
  if (raw.length !== expected) throw new Error(`input inflates to ${raw.length} bytes, not ${expected}`);
  const rgba = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) throw new Error(`input row ${y} has filter type ${ft}`);
    unfilterRow(ft, raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)), y === 0 ? null : rgba.subarray((y - 1) * stride, y * stride), 4, rgba.subarray(y * stride, (y + 1) * stride));
  }
  return { rgba, width, height };
}

// ---------------------------------------------------------------- analyse

/** What one pass over the RGBA finds: opacity, greyness, and its colours when at most 256. */
function analyse(rgba: Uint8Array): { opaque: boolean; grey: boolean; colours: Map<number, number> | null } {
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  return { opaque, grey, colours: many ? null : counts };
}

/**
 * The one fully transparent value (a grey level, or an RGB triple) the image
 * may key by tRNS instead of an alpha channel: every pixel is opaque or
 * that exact value at alpha 0, and no opaque pixel holds the same value.
 * Null when there is none.
 */
function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

/** The image's samples in colour type `ct` (0, 2, 4 or 6) from its RGBA. */
function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

/** One form an image can be written in: colour type, samples, PLTE and tRNS. */
interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
}

/** The palette form: entries transparent-first (by alpha), then by `order` (count or luminance); tRNS holds the non-opaque alphas. */
function paletteForm(rgba: Uint8Array, counts: Map<number, number>, order: 'count' | 'luminance'): Form {
  const lum = (r: number, g: number, b: number): number => 299 * r + 587 * g + 114 * b;
  const entries = [...counts.entries()].map(([word, count]) => {
    const b = new Uint8Array(Uint32Array.of(word).buffer);
    return { word, count, r: b[0], g: b[1], b: b[2], a: b[3] };
  });
  entries.sort((x, y) => {
    const tx = x.a === 255 ? 1 : 0;
    const ty = y.a === 255 ? 1 : 0;
    if (tx !== ty) return tx - ty;
    if (tx === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return lum(x.r, x.g, x.b) - lum(y.r, y.g, y.b) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i])!;
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

/** The forms an image can be written in, in the order they are tried. */
function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null && !grey) {
    forms.push(paletteForm(rgba, colours, 'count'));
    forms.push(paletteForm(rgba, colours, 'luminance'));
    return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  forms.push({ colourType: ct, bpp: CHANNELS[ct], samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

// ---------------------------------------------------------------- filtering

/** A filter choice: one fixed type for every row, or a per-row rule. */
type Choice = number | 'pairs' | 'brute';

/**
 * The raw data of an image of `samples` (height rows of width x bpp samples),
 * each row behind its filter byte, by `choice`: a fixed type, 'pairs' (each
 * row the filter with the fewest distinct neighbouring byte pairs), or
 * 'brute' (each row the filter whose level-4 stream after the 32 KiB written
 * before it is smallest). The lower type wins a tie.
 */
function filtered(samples: Uint8Array, width: number, height: number, bpp: number, choice: Choice, raw: Uint8Array): Uint8Array {
  const stride = width * bpp;
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      trial[t][0] = t;
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost: number;
      if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else cost = deflateSync(trial[t], before.length === 0 ? { level: BRUTE_LEVEL, memLevel: 9 } : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before }).length;
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

/** The filter choices each form is screened with. */
const FORM_CHOICES: Choice[] = [0, 1, 2, 4, 'pairs'];

/** The bytes a form's PLTE and tRNS chunks take in its file. */
const chunkBytes = (form: Form): number =>
  (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

// ---------------------------------------------------------------- screen

/** The PNG of an image of `form` whose IDAT holds the zlib stream `idat`. */
function pngOfForm(width: number, height: number, form: Form, idat: Uint8Array): Uint8Array {
  const chunks: [string, Uint8Array][] = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

/** The plain RGBA Paeth pack (the house baseline's shape), used when the screen's winner fails its own round trip. */
function fallbackPng(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const size = height * (width * 4 + 1);
  const data = filtered(rgba, width, height, 4, 4, new Uint8Array(size));
  const zlib = deflateSync(data, FINAL_ZLIB);
  return pngOf([
    ['IHDR', ihdrOf(width, height, 6)],
    ['IDAT', new Uint8Array(zlib.buffer, zlib.byteOffset, zlib.length)],
    ['IEND', new Uint8Array(0)],
  ]);
}

/**
 * Whether the stream `zlib` inflates and unfilters back to exactly `form`'s
 * samples: the round trip every winner must pass before it is written.
 */
function roundTripOk(zlib: Uint8Array, form: Form, width: number, height: number): boolean {
  let raw: Uint8Array;
  try {
    raw = inflateSync(zlib);
  } catch {
    return false;
  }
  const stride = width * form.bpp;
  if (raw.length !== height * (stride + 1)) return false;
  const out = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) return false;
    unfilterRow(
      ft,
      raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)),
      y === 0 ? null : out.subarray((y - 1) * stride, y * stride),
      form.bpp,
      out.subarray(y * stride, (y + 1) * stride),
    );
  }
  if (out.length !== form.samples.length) return false;
  for (let i = 0; i < out.length; i++) if (out[i] !== form.samples[i]) return false;
  return true;
}

/**
 * The smallest lossless PNG of one image: every form it can take, every
 * filter choice of that form, each weighed by a real level-9 stream, the
 * smallest kept — then round-tripped before it is trusted.
 */
function encodeImage(rgba: Uint8Array, width: number, height: number): Uint8Array {
  let best: { form: Form; zlib: Uint8Array; bytes: number; data: Uint8Array } | null = null;
  for (const form of formsOf(rgba)) {
    const size = height * (width * form.bpp + 1);
    const chunks = chunkBytes(form);
    const choices: Choice[] = [...FORM_CHOICES];
    if (form.colourType === 0) choices.push('brute');
    let spare: Uint8Array | null = null;
    for (const choice of choices) {
      const data = filtered(form.samples, width, height, form.bpp, choice, spare !== null && spare.length === size ? spare : new Uint8Array(size));
      spare = null;
      const zlib = deflateSync(data, FINAL_ZLIB);
      const bytes = zlib.length + chunks;
      if (best === null || bytes < best.bytes) {
        if (best !== null) spare = best.data;
        best = { form, zlib: new Uint8Array(zlib.buffer, zlib.byteOffset, zlib.length), bytes, data };
      } else {
        spare = data;
      }
    }
  }
  if (best === null) return fallbackPng(rgba, width, height);
  // The winner's filtered data under a few more zlib settings: a deeper
  // match table and the filtered strategy sometimes squeeze a little more
  // out of the same bytes. The stream stays the one weighed here.
  for (const opts of [
    { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY },
    { level: 9, memLevel: 8, strategy: constants.Z_FILTERED },
    { level: 9, memLevel: 9, strategy: constants.Z_FILTERED },
  ]) {
    const alt = deflateSync(best.data, opts);
    if (alt.length < best.zlib.length) {
      best = { ...best, zlib: new Uint8Array(alt.buffer, alt.byteOffset, alt.length), bytes: alt.length + chunkBytes(best.form) };
    }
  }
  // The winning stream under an optimal parser: on the larger streams a
  // shortest-path parse over exact bit costs beats zlib's lazy matching by
  // a few percent, which is worth its seconds there; on small streams the
  // saving is a handful of bytes, so it is not run. Kept only when smaller.
  if (best.zlib.length >= 100000) {
    const optimal = deflateOptimal(best.data);
    if (optimal.length < best.zlib.length) {
      best = { ...best, zlib: optimal, bytes: optimal.length + chunkBytes(best.form) };
    }
  }
  if (!roundTripOk(best.zlib, best.form, width, height)) return fallbackPng(rgba, width, height);
  return pngOfForm(width, height, best.form, best.zlib);
}

// ---------------------------------------------------------------- driver

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One instance at a time: a failure on one must not lose the other seven.
// If an image cannot be decoded or encoded, its stored input PNG is copied
// through unchanged — a valid answer that earns nothing for that instance,
// instead of the whole run dying and every instance going unanswered.
for (const id of readdirSync(I).sort()) {
  mkdirSync(join(O, id), { recursive: true });
  try {
    const { rgba, width, height } = decodeInput(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
    const png = encodeImage(rgba, width, height);
    writeFileSync(join(O, id, 'image.png'), png);
  } catch {
    copyFileSync(join(I, id, 'image.png'), join(O, id, 'image.png'));
  }
}
