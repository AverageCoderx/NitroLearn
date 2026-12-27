// The page's script travels packed (app.py, _packed): the window takes a page of limited size. This unpacks it
// (raw deflate, RFC 1951) and runs it at once, before the page is painted. Browsers' own unpacker answers later.
function unpackScript(text, size) {
  const raw = atob(text), src = new Uint8Array(raw.length), out = new Uint8Array(size);
  for (let i = 0; i < raw.length; i++) src[i] = raw.charCodeAt(i);
  let at = 0, hold = 0, held = 0, to = 0;
  const need = n => { while (held < n) { hold |= (src[at++] || 0) << held; held += 8; } };
  const bits = n => { if (!n) return 0; need(n); const v = hold & ((1 << n) - 1); hold >>>= n; held -= n; return v; };
  // A code's table: the next `top` bits, as they come, give symbol * 16 + length.
  const table = lengths => {
    const top = Math.max(...lengths, 1), codes = new Uint16Array(1 << top), count = new Uint16Array(17), next = new Uint16Array(17);
    for (const n of lengths) if (n) count[n]++;
    for (let n = 1; n < 16; n++) next[n + 1] = (next[n] + count[n]) << 1;
    lengths.forEach((n, symbol) => {
      if (!n) return;
      let code = next[n]++, back = 0;
      for (let i = 0; i < n; i++) { back = (back << 1) | (code & 1); code >>= 1; }
      for (; back < codes.length; back += 1 << n) codes[back] = symbol * 16 + n;
    });
    return { top, codes };
  };
  const read = t => { need(t.top); const v = t.codes[hold & ((1 << t.top) - 1)], n = v & 15; hold >>>= n; held -= n; return v >> 4; };
  const ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
  const LONG = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
  for (let last = 0; !last;) {
    last = bits(1);
    const kind = bits(2);
    if (kind === 0) {
      at -= held >> 3; hold = held = 0;
      const n = src[at] | (src[at + 1] << 8);
      out.set(src.subarray(at + 4, at + 4 + n), to); to += n; at += 4 + n;
      continue;
    }
    let symbols, distances;
    if (kind === 1) {
      symbols = table(Array.from({ length: 288 }, (_, i) => i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8));
      distances = table(Array(30).fill(5));
    } else {
      const many = bits(5) + 257, far = bits(5) + 1, orders = bits(4) + 4, first = Array(19).fill(0), lengths = [];
      for (let i = 0; i < orders; i++) first[ORDER[i]] = bits(3);
      const firsts = table(first);
      while (lengths.length < many + far) {
        const s = read(firsts);
        if (s < 16) lengths.push(s);
        else for (let v = s === 16 ? lengths[lengths.length - 1] : 0, n = s === 16 ? 3 + bits(2) : s === 17 ? 3 + bits(3) : 11 + bits(7); n--;) lengths.push(v);
      }
      symbols = table(lengths.slice(0, many)); distances = table(lengths.slice(many));
    }
    for (let s; (s = read(symbols)) !== 256;) {
      if (s < 256) { out[to++] = s; continue; }
      const n = LONG[s - 257] + bits(s < 265 || s === 285 ? 0 : (s - 261) >> 2), d = read(distances);
      const extra = d < 4 ? 0 : (d >> 1) - 1, back = (d < 4 ? d + 1 : ((2 + (d & 1)) << extra) + 1) + bits(extra);
      for (let i = 0; i < n; i++, to++) out[to] = out[to - back];
    }
  }
  const script = document.createElement("script");
  script.textContent = new TextDecoder().decode(out);
  document.currentScript.after(script);
}
