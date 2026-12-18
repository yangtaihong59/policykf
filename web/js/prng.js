/**
 * Reproducible pseudo-random number generator (PRNG) and synchronous SHA-256 digest.
 *
 * Uses SplitMix64 (BigInt-based, called once when initializing a substream) to seed an independent
 * 128-bit state, and xoshiro128** (pure 32-bit bitwise ops, fast with strong statistical quality)
 * in the main loop, providing:
 *   - random()          53-bit precision uniform on [0, 1)
 *   - uniform(a, b)     uniform on [a, b)
 *   - randn()           standard normal N(0, 1) (Marsaglia polar method)
 *   - gamma(shape, sc)  Gamma(shape, scale) (Marsaglia-Tsang 2000, with shape < 1 boost)
 */

const MASK64 = (1n << 64n) - 1n;

function splitmix64Next(stateObj) {
  stateObj.s = (stateObj.s + 0x9e3779b97f4a7c15n) & MASK64;
  let z = stateObj.s;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
  return (z ^ (z >> 31n)) & MASK64;
}

function rotl32(x, k) {
  return ((x << k) | (x >>> (32 - k))) >>> 0;
}

/**
 * Create an independent PRNG substream from a sequence of integer/BigInt seed parts.
 * Bit-for-bit reproducible across any browser or Node environment for the same seed sequence.
 */
export function createRng(seedParts) {
  const st = { s: 0x243f6a8885a308d3n };
  for (const part of seedParts) {
    const v = typeof part === 'bigint' ? (part & MASK64) : (BigInt(Math.trunc(part)) & MASK64);
    st.s = (st.s ^ v) & MASK64;
    splitmix64Next(st);
  }
  const w0 = splitmix64Next(st);
  const w1 = splitmix64Next(st);
  let s0 = Number(w0 & 0xffffffffn) >>> 0;
  let s1 = Number((w0 >> 32n) & 0xffffffffn) >>> 0;
  let s2 = Number(w1 & 0xffffffffn) >>> 0;
  let s3 = Number((w1 >> 32n) & 0xffffffffn) >>> 0;
  if ((s0 | s1 | s2 | s3) === 0) s0 = 1;

  let hasSpare = false;
  let spare = 0.0;

  function nextU32() {
    const result = Math.imul(rotl32(Math.imul(s1, 5) >>> 0, 7), 9) >>> 0;
    const t = (s1 << 9) >>> 0;
    s2 = (s2 ^ s0) >>> 0;
    s3 = (s3 ^ s1) >>> 0;
    s1 = (s1 ^ s2) >>> 0;
    s0 = (s0 ^ s3) >>> 0;
    s2 = (s2 ^ t) >>> 0;
    s3 = rotl32(s3, 11);
    return result;
  }

  /** 53-bit precision uniform random number on [0, 1) */
  function random() {
    const a = nextU32() >>> 5; // 27 bits
    const b = nextU32() >>> 6; // 26 bits
    return (a * 67108864 + b) / 9007199254740992;
  }

  function uniform(lo = 0, hi = 1) {
    return lo + (hi - lo) * random();
  }

  /** Standard normal N(0, 1) (Marsaglia polar method) */
  function randn() {
    if (hasSpare) {
      hasSpare = false;
      return spare;
    }
    let u, v, s;
    do {
      u = 2.0 * random() - 1.0;
      v = 2.0 * random() - 1.0;
      s = u * u + v * v;
    } while (s >= 1.0 || s === 0.0);
    const mul = Math.sqrt(-2.0 * Math.log(s) / s);
    spare = v * mul;
    hasSpare = true;
    return u * mul;
  }

  /** Gamma(shape, scale) sampler (Marsaglia-Tsang 2000) */
  function gamma(shape, scale = 1.0) {
    if (shape < 1.0) {
      // Ahrens-Dieter boost: G(a) = G(a+1) * U^(1/a)
      let u = random();
      while (u === 0.0) u = random();
      return gamma(shape + 1.0, scale) * Math.pow(u, 1.0 / shape);
    }
    const d = shape - 1.0 / 3.0;
    const c = 1.0 / Math.sqrt(9.0 * d);
    for (;;) {
      let x, v;
      do {
        x = randn();
        v = 1.0 + c * x;
      } while (v <= 0.0);
      v = v * v * v;
      const u = random();
      if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return d * v * scale;
      if (Math.log(u) < 0.5 * x * x + d * (1.0 - v + Math.log(v))) return d * v * scale;
    }
  }

  return { nextU32, random, uniform, randn, gamma };
}

/* ---------------- Synchronous SHA-256 (for scenario digests and weight checks) ---------------- */

const K256 = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/** Compute standard SHA-256 over one or more Uint8Array chunks, returning a 64-char lowercase hex string. */
export function sha256Hex(chunks) {
  let total = 0;
  for (const c of chunks) total += c.byteLength;
  const paddedLen = ((total + 9 + 63) >> 6) << 6;
  const buf = new Uint8Array(paddedLen);
  let pos = 0;
  for (const c of chunks) {
    buf.set(c, pos);
    pos += c.byteLength;
  }
  buf[total] = 0x80;
  const dv = new DataView(buf.buffer);
  const bitLenHi = Math.floor(total / 0x20000000);
  const bitLenLo = (total << 3) >>> 0;
  dv.setUint32(paddedLen - 8, bitLenHi, false);
  dv.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
  let h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
  const W = new Uint32Array(64);

  for (let off = 0; off < paddedLen; off += 64) {
    for (let i = 0; i < 16; i++) W[i] = dv.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const w15 = W[i - 15], w2 = W[i - 2];
      const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
      const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + K256[i] + W[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
  }
  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((v) => v.toString(16).padStart(8, '0'))
    .join('');
}

/** Hash one or more Float64Arrays as little-endian bytes with SHA-256, returning the first 16 hex chars (matching demo/scenario.py digest). */
export function digestFloat64Arrays(...arrays) {
  const chunks = arrays.map((a) => {
    const f = a instanceof Float64Array ? a : Float64Array.from(a);
    const bytes = new Uint8Array(f.length * 8);
    const dv = new DataView(bytes.buffer);
    for (let i = 0; i < f.length; i++) dv.setFloat64(i * 8, f[i], true);
    return bytes;
  });
  return sha256Hex(chunks).slice(0, 16);
}
