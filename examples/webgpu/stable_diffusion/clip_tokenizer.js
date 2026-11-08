// CLIP's byte-level BPE, ported from ClipTokenizer in stable_diffusion.cpp so
// the page tokenizes exactly as the C++ example does: lowercased UTF-8 bytes,
// every non-ASCII byte counted as a letter, and "</w>" ending each word.

const START = 49406, END = 49407, LENGTH = 77;
const CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].map((c) => new TextEncoder().encode(c));
const isSpace = (c) => c === 32 || (c >= 9 && c <= 13);
const isDigit = (c) => c >= 48 && c <= 57;
const isLetterOrNonAscii = (c) => (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c >= 0x80;

export class ClipTokenizer {
  constructor(vocab, merges) {
    this.byteSymbol = [];
    for (let b = 0, next = 256; b < 256; b++) {
      const printable = (b >= 33 && b <= 126) || (b >= 0xa1 && b <= 0xac) || b >= 0xae;
      this.byteSymbol.push(String.fromCodePoint(printable ? b : next++));
    }
    this.encoder = new Map(Object.entries(vocab));
    this.ranks = new Map();
    let rank = 0;
    for (const line of merges.split('\n')) {
      const pair = line.replace(/\r$/, '');
      if (pair && !pair.startsWith('#version')) this.ranks.set(pair, rank++);
    }
  }

  // CLIP's pattern after lowercasing: 's|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+
  static words(text) {
    const s = new TextEncoder().encode(text.replace(/[A-Z]/g, (c) => c.toLowerCase()));
    const words = [];
    for (let i = 0; i < s.length;) {
      const c = s[i];
      let j = i + 1;
      const contraction = CONTRACTIONS.find((w) => w.every((byte, k) => s[i + k] === byte));
      if (contraction) {
        j = i + contraction.length;
      } else if (isSpace(c)) {
        i++;
        continue;
      } else if (isLetterOrNonAscii(c)) {
        while (j < s.length && isLetterOrNonAscii(s[j])) j++;
      } else if (!isDigit(c)) {
        while (j < s.length && !isSpace(s[j]) && !isLetterOrNonAscii(s[j]) && !isDigit(s[j])) j++;
      }
      words.push(s.subarray(i, j));
      i = j;
    }
    return words;
  }

  bpe(word) {
    let parts = Array.from(word, (b) => this.byteSymbol[b]);
    parts[parts.length - 1] += '</w>';
    while (parts.length > 1) {
      let best = Infinity, at = 0;
      for (let i = 0; i + 1 < parts.length; i++) {
        const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]);
        if (r !== undefined && r < best) { best = r; at = i; }
      }
      if (best === Infinity) break;
      const [first, second] = [parts[at], parts[at + 1]];
      const merged = [];
      for (let i = 0; i < parts.length; i++) {
        if (i + 1 < parts.length && parts[i] === first && parts[i + 1] === second) merged.push(first + second), i++;
        else merged.push(parts[i]);
      }
      parts = merged;
    }
    return parts.map((p) => this.encoder.get(p));
  }

  // START, the prompt's tokens (at most 75), END, then END as padding.
  encode(text) {
    const ids = new Float32Array(LENGTH).fill(END);
    ids[0] = START;
    let n = 1;
    for (const word of ClipTokenizer.words(text))
      for (const id of this.bpe(word))
        if (n < LENGTH - 1) ids[n++] = id;
    return ids;
  }
}
