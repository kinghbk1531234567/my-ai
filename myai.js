// myai.js - runs your AI in the browser (also works in Node for testing).

// ---------------------------------------------------------------- tokenizer (byte-level BPE)
function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  }
  const enc = {}, dec = {};
  bs.forEach((b, i) => { enc[b] = String.fromCodePoint(cs[i]); dec[String.fromCodePoint(cs[i])] = b; });
  return { enc, dec };
}

export function makeTokenizer(json) {
  const vocab = json.model.vocab;
  const idToTok = [];
  for (const [t, id] of Object.entries(vocab)) idToTok[id] = t;
  const special = new Set();
  for (const a of json.added_tokens || []) { idToTok[a.id] = a.content; if (a.special) special.add(a.id); }
  const ranks = new Map();
  json.model.merges.forEach((m, i) => {
    const [a, b] = Array.isArray(m) ? m : m.split(" ");
    ranks.set(a + " " + b, i);
  });
  const { enc, dec } = bytesToUnicode();
  const pat = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
  const utf8 = new TextEncoder();
  const cache = new Map();

  function bpe(word) {
    if (cache.has(word)) return cache.get(word);
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = ranks.get(parts[i] + " " + parts[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1];
      const out = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { out.push(a + b); i++; }
        else out.push(parts[i]);
      }
      parts = out;
    }
    const ids = parts.map(p => vocab[p]).filter(x => x !== undefined);
    if (cache.size < 50000) cache.set(word, ids);
    return ids;
  }

  function encode(text) {
    const ids = [];
    for (const m of text.matchAll(pat)) {
      const word = Array.from(utf8.encode(m[0])).map(b => enc[b]).join("");
      ids.push(...bpe(word));
    }
    return ids;
  }

  function decode(ids) {
    const s = ids.filter(i => !special.has(i)).map(i => idToTok[i] || "").join("");
    const bytes = new Uint8Array(Array.from(s).map(c => dec[c] ?? 32));
    return new TextDecoder().decode(bytes);
  }

  return { encode, decode };
}

// ---------------------------------------------------------------- generation
export function makeChat(ort, session, meta, tok) {
  const { n_layer: L, n_head: H, head_dim: D, ctx } = meta;
  const S = meta.special;

  async function step(ids, pk, pv) {
    const out = await session.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),
      past_k: pk, past_v: pv,
    });
    return [out.logits.data, out.present_k, out.present_v];
  }

  function pick(logits, recent, { temp = 0.7, topK = 40, rep = 1.3 }) {
    const lg = Float32Array.from(logits);
    for (const t of recent) lg[t] = lg[t] > 0 ? lg[t] / rep : lg[t] * rep;
    // top-k
    const top = [];
    for (let i = 0; i < lg.length; i++) {
      if (top.length < topK) { top.push(i); if (top.length === topK) top.sort((a, b) => lg[b] - lg[a]); }
      else if (lg[i] > lg[top[topK - 1]]) {
        let j = topK - 1;
        while (j > 0 && lg[i] > lg[top[j - 1]]) { top[j] = top[j - 1]; j--; }
        top[j] = i;
      }
    }
    const mx = lg[top[0]];
    const w = top.map(i => Math.exp((lg[i] - mx) / temp));
    let r = Math.random() * w.reduce((a, b) => a + b, 0);
    for (let k = 0; k < top.length; k++) { r -= w[k]; if (r <= 0) return top[k]; }
    return top[0];
  }

  // messages: [{role:"user"|"assistant", content}], onToken(textSoFar) called while generating
  async function reply(messages, onToken = () => {}, opts = {}) {
    const maxNew = Math.min(opts.maxNew ?? 250, Math.floor(ctx / 2));
    const memory = opts.memoryTurns ?? 3;
    const msgs = messages.filter(m => m.content && (m.role === "user" || m.role === "assistant"))
      .slice(-(2 * memory - 1));
    let ids = [S.bos];
    for (const m of msgs) ids.push(m.role === "user" ? S.user : S.assistant, ...tok.encode(String(m.content).slice(0, 2000)), S.end);
    ids.push(S.assistant);
    ids = ids.slice(-(ctx - maxNew));
    let pk = new ort.Tensor("float32", new Float32Array(0), [L, 1, H, 0, D]);
    let pv = new ort.Tensor("float32", new Float32Array(0), [L, 1, H, 0, D]);
    let [logits, k, v] = await step(ids, pk, pv);
    const out = [];
    let pos = ids.length;
    for (let n = 0; n < maxNew; n++) {
      if (n < (opts.minNew ?? 0)) logits[S.end] = -1e9;
      const t = pick(logits, new Set(out.slice(-60)), opts);
      if (t === S.end || pos >= ctx - 1) break;
      out.push(t);
      onToken(tok.decode(out));
      [logits, k, v] = await step([t], k, v);
      pos++;
    }
    return tok.decode(out).trim();
  }

  return { reply };
}

// ---------------------------------------------------------------- loading (browser)
export async function loadModelBytes(base, meta, onProgress = () => {}) {
  const cache = (typeof caches !== "undefined") ? await caches.open("myai-" + meta.bytes) : null;
  const buf = new Uint8Array(meta.bytes);
  let off = 0;
  for (const name of meta.parts) {
    const url = base + name;
    let res = cache && await cache.match(url);
    if (!res) {
      const net = await fetch(url);
      if (!net.ok) throw new Error("Could not download " + name + " (" + net.status + ")");
      const reader = net.body.getReader();
      const chunks = [];
      let got = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value); got += value.length;
        onProgress((off + got) / meta.bytes, false);
      }
      const blob = new Blob(chunks);
      if (cache) { try { await cache.put(url, new Response(blob)); } catch (e) { /* storage full: skip cache */ } }
      res = new Response(blob);
    }
    const part = new Uint8Array(await res.arrayBuffer());
    buf.set(part, off);
    off += part.length;
    onProgress(off / meta.bytes, true);
  }
  return buf;
}
