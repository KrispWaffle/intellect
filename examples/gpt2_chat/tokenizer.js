// GPT-2's byte-level BPE, ported from examples/gpt2.hpp so the page splits
// text exactly as the C++ example does: it works on UTF-8 bytes and counts
// every non-ASCII byte as a letter.

const CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].map((c) => new TextEncoder().encode(c));
const isSpace = (c) => c === 32 || (c >= 9 && c <= 13);
const isDigit = (c) => c >= 48 && c <= 57;
const isLetter = (c) => (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c >= 0x80;
const isOther = (c) => !isSpace(c) && !isLetter(c) && !isDigit(c);

export class Tokenizer {
  constructor(vocab, merges) {
    // Each byte maps to one printable character: printable Latin-1 bytes to
    // themselves, the rest to 256, 257, ... in byte order.
    this.byteSymbol = [];
    this.symbolByte = new Map();
    for (let b = 0, next = 256; b < 256; b++) {
      const printable = (b >= 33 && b <= 126) || (b >= 0xa1 && b <= 0xac) || b >= 0xae;
      const symbol = String.fromCodePoint(printable ? b : next++);
      this.byteSymbol.push(symbol);
      this.symbolByte.set(symbol, b);
    }
    this.encoder = new Map(Object.entries(vocab));
    this.decoder = [];
    for (const [symbol, id] of this.encoder) this.decoder[id] = symbol;
    this.ranks = new Map();
    let rank = 0;
    for (const line of merges.split('\n')) {
      const pair = line.replace(/\r$/, '');
      if (pair && !pair.startsWith('#version')) this.ranks.set(pair, rank++);
    }
    this.cache = new Map();
  }

  // GPT-2's split pattern, matched by hand:
  // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
  static pretokenize(s) {
    const pieces = [];
    const run = (j, inClass) => { while (j < s.length && inClass(s[j])) j++; return j; };
    for (let i = 0; i < s.length;) {
      let end = 0;
      for (const c of CONTRACTIONS)
        if (c.every((byte, k) => s[i + k] === byte)) { end = i + c.length; break; }
      if (!end) {
        const j = i + (s[i] === 32 && i + 1 < s.length ? 1 : 0);
        const c = s[j];
        if (isLetter(c)) end = run(j, isLetter);
        else if (isDigit(c)) end = run(j, isDigit);
        else if (!isSpace(c)) end = run(j, isOther);
        else {
          // Whitespace: leave the last character of a run for the next word.
          end = run(i, isSpace);
          if (end < s.length && end - i > 1) end--;
        }
      }
      pieces.push(s.subarray(i, end));
      i = end;
    }
    return pieces;
  }

  bpe(piece) {
    const key = Array.from(piece, (b) => this.byteSymbol[b]).join('');
    const cached = this.cache.get(key);
    if (cached) return cached;
    let parts = Array.from(piece, (b) => this.byteSymbol[b]);
    while (parts.length > 1) {
      let best = Infinity, at = 0;
      for (let i = 0; i + 1 < parts.length; i++) {
        const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]);
        if (r !== undefined && r < best) { best = r; at = i; }
      }
      if (best === Infinity) break;
      // Merge every occurrence of the best pair, left to right.
      const [first, second] = [parts[at], parts[at + 1]];
      const merged = [];
      for (let i = 0; i < parts.length; i++) {
        if (i + 1 < parts.length && parts[i] === first && parts[i + 1] === second) merged.push(first + second), i++;
        else merged.push(parts[i]);
      }
      parts = merged;
    }
    const ids = parts.map((p) => this.encoder.get(p));
    this.cache.set(key, ids);
    return ids;
  }

  encode(text) {
    return Tokenizer.pretokenize(new TextEncoder().encode(text)).flatMap((piece) => this.bpe(piece));
  }

  // The bytes of one token; a character can span tokens, so decode the bytes
  // with a streaming TextDecoder.
  bytes(id) {
    return Uint8Array.from(Array.from(this.decoder[id], (symbol) => this.symbolByte.get(symbol)));
  }

  id(symbol) { return this.encoder.get(symbol); }
}
