// Deterministic PWA icon generator — pure Node (zlib only), no dependencies.
// Regenerates public/icon-{180,192,512}.png so the repo stays text-only and
// every build (local, CI, Vercel) produces identical icons.
//
// Design: monochrome mark — dark-gray rounded square with the white Hindsight
// script "H". The glyph is rasterized at build time from public/logo.svg (the
// same vector artwork the Console UI uses as its logo mask), so the icon and
// the interface always show the identical mark.

import { deflateSync } from "node:zlib";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

// ---------- PNG encoding (RGBA, 8-bit, filter 0) ----------

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([len, body, crc]);
}

function encodePng(width, height, rgba) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type: RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  const raw = Buffer.alloc(height * (width * 4 + 1));
  for (let y = 0; y < height; y++) {
    const row = y * (width * 4 + 1);
    raw[row] = 0; // filter: none
    rgba.copy(raw, row + 1, y * width * 4, (y + 1) * width * 4);
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr),
    chunk("IDAT", deflateSync(raw, { level: 9 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

// ---------- SVG artwork ----------

const svg = readFileSync(join(ROOT, "public", "logo.svg"), "utf8");
const vb = svg.match(/viewBox="([\d.\s]+)"/)[1].trim().split(/\s+/).map(Number);
const VB_W = vb[2];
const VB_H = vb[3];
const dAttr = svg.match(/ d="([^"]+)"/)[1];

// Parse the compact "Mx,y Lx,y ... Z" syntax emitted by the vectorizer.
function parsePathSegments(d) {
  const segs = [];
  let cx = 0, cy = 0, sx = 0, sy = 0;
  for (const m of d.matchAll(/([MLZ])([^MLZ]*)/g)) {
    const cmd = m[1];
    const nums = m[2].trim() ? m[2].trim().split(/[\s,]+/).map(Number) : [];
    if (cmd === "M") {
      cx = nums[0]; cy = nums[1]; sx = cx; sy = cy;
    } else if (cmd === "L") {
      for (let i = 0; i + 1 < nums.length; i += 2) {
        segs.push([cx, cy, nums[i], nums[i + 1]]);
        cx = nums[i]; cy = nums[i + 1];
      }
    } else if (cmd === "Z") {
      if (cx !== sx || cy !== sy) segs.push([cx, cy, sx, sy]);
      cx = sx; cy = sy;
    }
  }
  return segs;
}

const SEGS = parsePathSegments(dAttr);

// ---------- monochrome icon canvas ----------

function makeSquareRgba(size) {
  const rgba = Buffer.alloc(size * size * 4);
  const SS = 3; // 3x3 supersampling for smooth rounded corners
  const half = size / 2;
  const rad = size * 0.22;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let sy = 0; sy < SS; sy++) {
        for (let sx = 0; sx < SS; sx++) {
          const px = x + (sx + 0.5) / SS;
          const py = y + (sy + 0.5) / SS;
          const dx = Math.max(Math.abs(px - half) - (half - rad), 0);
          const dy = Math.max(Math.abs(py - half) - (half - rad), 0);
          // Dark-gray rounded square (#262626) — the only canvas the white H sits on.
          if (dx * dx + dy * dy <= rad * rad) {
            r += 38; g += 38; b += 38; a += 255;
          }
        }
      }
      const n = SS * SS;
      const o = (y * size + x) * 4;
      if (a > 0) {
        rgba[o] = Math.round(r / a * 255);
        rgba[o + 1] = Math.round(g / a * 255);
        rgba[o + 2] = Math.round(b / a * 255);
      }
      rgba[o + 3] = Math.round(a / (n * 255) * 255); // a sums raw 255 per covered sample
    }
  }
  return rgba;
}

// Render the H glyph into a lw x lh coverage buffer (0..1 per pixel) with an
// even-odd scanline fill. Logo-box pixel (x, y) covers [x, x+1) x [y, y+1);
// each of 3 subpixel rows contributes the exact inside-span width per pixel.
function renderCoverage(lw, lh) {
  const cov = new Float32Array(lw * lh);
  const sx = lw / VB_W;
  const sy = lh / VB_H;
  const t = SEGS.map(([x0, y0, x1, y1]) => [x0 * sx, y0 * sy, x1 * sx, y1 * sy]);
  const S = 3;
  for (let y = 0; y < lh; y++) {
    const rowBase = y * lw;
    for (let k = 0; k < S; k++) {
      const yc = y + (k + 0.5) / S;
      const xs = [];
      for (const [x0, y0, x1, y1] of t) {
        if ((y0 <= yc && yc < y1) || (y1 <= yc && yc < y0)) {
          xs.push(x0 + ((yc - y0) / (y1 - y0)) * (x1 - x0));
        }
      }
      if (!xs.length) continue;
      xs.sort((a, b) => a - b);
      for (let i = 0; i + 1 < xs.length; i += 2) {
        const xa = Math.max(0, xs[i]);
        const xb = Math.min(lw, xs[i + 1]);
        if (xb <= xa) continue;
        const a = Math.floor(xa);
        const b = Math.min(lw - 1, Math.ceil(xb) - 1);
        for (let x = a; x <= b; x++) {
          const lo = Math.max(xa, x);
          const hi = Math.min(xb, x + 1);
          if (hi > lo) cov[rowBase + x] += (hi - lo) / S;
        }
      }
    }
  }
  return cov;
}

// Alpha-over paste of a solid white glyph (coverage as alpha) onto the canvas.
function pasteGlyph(rgba, size, cov, lw, lh, ox, oy) {
  for (let y = 0; y < lh; y++) {
    for (let x = 0; x < lw; x++) {
      const al = cov[y * lw + x];
      if (al <= 0) continue;
      const o = ((oy + y) * size + (ox + x)) * 4;
      const da = rgba[o + 3] / 255;
      const outA = al + da * (1 - al);
      if (outA <= 0) continue;
      rgba[o] = Math.round((255 * al + rgba[o] * da * (1 - al)) / outA);
      rgba[o + 1] = Math.round((255 * al + rgba[o + 1] * da * (1 - al)) / outA);
      rgba[o + 2] = Math.round((255 * al + rgba[o + 2] * da * (1 - al)) / outA);
      rgba[o + 3] = Math.round(outA * 255);
    }
  }
}

// ---------- build ----------

const outDir = join(ROOT, "public");
mkdirSync(outDir, { recursive: true });
for (const size of [180, 192, 512]) {
  const rgba = makeSquareRgba(size);
  const lw = Math.round(size * 0.58);
  const lh = Math.round((lw * VB_H) / VB_W);
  const cov = renderCoverage(lw, lh);
  pasteGlyph(rgba, size, cov, lw, lh, Math.round((size - lw) / 2), Math.round((size - lh) / 2));
  const buf = encodePng(size, size, rgba);
  const path = join(outDir, `icon-${size}.png`);
  writeFileSync(path, buf);
  console.log(`wrote ${path} (${buf.length} bytes)`);
}
