// Deterministic PWA icon generator — pure Node (zlib only), no dependencies.
// Regenerates public/icon-{180,192,512}.png so the repo stays text-only and
// every build (local, CI, Vercel) produces identical icons.
//
// Design: dark rounded square, subtle water band, three wake arcs, copper boat.

import { deflateSync } from "node:zlib";
import { mkdirSync, writeFileSync } from "node:fs";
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
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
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

// ---------- tiny paint helpers (colors as [r,g,b,a], a = 0..255) ----------

function blend(dst, color) {
  const a = color[3] / 255;
  if (a <= 0) return;
  const da = dst[3] / 255;
  const outA = a + da * (1 - a);
  if (outA <= 0) {
    dst[0] = dst[1] = dst[2] = dst[3] = 0;
    return;
  }
  dst[0] = Math.round((color[0] * a + dst[0] * da * (1 - a)) / outA);
  dst[1] = Math.round((color[1] * a + dst[1] * da * (1 - a)) / outA);
  dst[2] = Math.round((color[2] * a + dst[2] * da * (1 - a)) / outA);
  dst[3] = Math.round(outA * 255);
}

function paint(px) {
  // px: { x, y, size } in icon coordinates; returns [r,g,b,a]
  const { x, y, size } = px;
  const c = [0, 0, 0, 0];

  // 1) rounded dark square (radius 22% of size)
  const half = size / 2;
  const rad = size * 0.22;
  const dx = Math.max(Math.abs(x - half) - (half - rad), 0);
  const dy = Math.max(Math.abs(y - half) - (half - rad), 0);
  if (dx * dx + dy * dy > rad * rad) return c;
  c[0] = 36; c[1] = 35; c[2] = 32; c[3] = 255;

  // 2) subtle water band in the bottom 30%
  const depth = size - 1 - y; // 0 at the bottom row
  const band = size * 0.3;
  if (depth >= 0 && depth < band && x > size * 0.11 && x < size * 0.89) {
    const alpha = 28 * (1 - depth / band);
    blend(c, [40, 90, 110, alpha]);
  }

  // 3) three wake arcs above the boat (angles 200..320 degrees, PIL convention)
  const cx = size * 0.52;
  const cy = size * 0.46;
  const arcWidth = Math.max(2, size * 0.02);
  const radii = [0.34, 0.26, 0.19];
  for (let i = 0; i < radii.length; i++) {
    const rx = size * radii[i];
    const ry = rx * 0.7;
    const u = (x - cx) / rx;
    const v = (y - cy) / ry;
    const rn = Math.sqrt(u * u + v * v);
    if (Math.abs(rn - 1) * Math.min(rx, ry) > arcWidth / 2) continue;
    let th = (Math.atan2(v, u) * 180) / Math.PI; // clockwise from 3 o'clock (y down)
    if (th < 0) th += 360;
    if (th >= 200 && th <= 320) blend(c, [236, 231, 220, 70 - i * 18]);
  }

  // 4) copper boat with dark rim
  const br = size * 0.115;
  const d = Math.sqrt((x - cx) ** 2 + (y - cy) ** 2);
  const ow = Math.max(2, size * 0.015) / 2;
  if (Math.abs(d - br) <= ow) {
    c[0] = 26; c[1] = 24; c[2] = 22; c[3] = 255;
  } else if (d < br) {
    c[0] = 217; c[1] = 119; c[2] = 87; c[3] = 255;
    // 5) highlight dot, upper-left of the boat
    const hx = cx - br * 0.35;
    const hy = cy - br * 0.4;
    const hr = br * 0.32;
    if ((x - hx) ** 2 + (y - hy) ** 2 <= hr * hr) {
      c[0] = 240; c[1] = 200; c[2] = 175;
    }
  }
  return c;
}

function makeIcon(size) {
  const rgba = Buffer.alloc(size * size * 4);
  const SS = 3; // 3x3 supersampling for smooth edges
  const px = { x: 0, y: 0, size };
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let sy = 0; sy < SS; sy++) {
        for (let sx = 0; sx < SS; sx++) {
          px.x = x + (sx + 0.5) / SS;
          px.y = y + (sy + 0.5) / SS;
          const col = paint(px);
          const pa = col[3] / 255;
          r += col[0] * pa; g += col[1] * pa; b += col[2] * pa; a += pa;
        }
      }
      const n = SS * SS;
      const o = (y * size + x) * 4;
      if (a > 0) {
        rgba[o] = Math.round(r / a);
        rgba[o + 1] = Math.round(g / a);
        rgba[o + 2] = Math.round(b / a);
      }
      rgba[o + 3] = Math.round((a / n) * 255);
    }
  }
  return encodePng(size, size, rgba);
}

const outDir = join(ROOT, "public");
mkdirSync(outDir, { recursive: true });
for (const size of [180, 192, 512]) {
  const buf = makeIcon(size);
  const path = join(outDir, `icon-${size}.png`);
  writeFileSync(path, buf);
  console.log(`wrote ${path} (${buf.length} bytes)`);
}
