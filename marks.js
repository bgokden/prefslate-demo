// The same steps as src/prefslate/marks.py and evidence.py. tests/web.mjs checks that they agree.

const SIDES = ["none", "support", "oppose"];
const KINDS = ["current", "history", "behavior", "single"];
const WEIGHTS = { current: 0.95, behavior: 0.85, history: 0.6, single: 0.4 };
const OUTPUTS = 8; // 3 sides, 4 kinds, 1 start

const softmax = (x) => {
  const top = Math.max(...x);
  const e = x.map((v) => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
};

// How many bytes of the text a token stands for. Granite 97M spells each byte as one letter. Granite
// 311M writes spaces as "\u2581" and rare characters as bytes such as <0xF0>.
function size(token, bytes, at, spelled) {
  if (spelled) return [...token].length;
  const rare = /^<0x([0-9A-F]{2})>$/.exec(token);
  if (rare && bytes[at] === parseInt(rare[1], 16)) return 1;
  let end = at;
  for (const c of token)
    end += c === "\u2581" && bytes[end] === 32 ? 1 : new TextEncoder().encode(c).length;
  return end - at;
}

// The tokenizer gives no positions, so count bytes. ``added`` is how many tokens it puts before and
// after every text.
export function offsets(tokens, text, { spelled, added }) {
  const starts = []; // For each byte, where its character starts and ends in the text.
  const ends = [];
  let at = 0;
  for (const c of text) {
    for (let i = new TextEncoder().encode(c).length; i > 0; i--) {
      starts.push(at);
      ends.push(at + c.length);
    }
    at += c.length;
  }
  const bytes = new TextEncoder().encode(text);
  let byte = 0;
  const out = tokens.map((token, i) => {
    if (i < added[0] || i >= tokens.length - added[1]) return [0, 0];
    const from = byte;
    byte += size(token, bytes, byte, spelled);
    return [starts[from], ends[byte - 1]];
  });
  if (byte !== starts.length) throw new Error("the tokens do not add up to the text");
  return out;
}

export function findMarks(output, spans, count, { threshold = 0.5, gap = 2 } = {}) {
  const at = (t, d) => (t * count + d) * OUTPUTS;
  const marks = [];
  for (let d = 0; d < count; d++) {
    const sides = spans.map((_, t) => softmax([...output.subarray(at(t, d), at(t, d) + 3)]));
    if (!sides.some((s) => Math.max(s[1], s[2]) > threshold)) continue;
    const begins = (t) => output[at(t, d) + 7] > 0;
    const pieces = [];
    spans.forEach(([a, b], t) => {
      const side = sides[t][2] > sides[t][1] ? 2 : 1;
      if (b <= a || sides[t][side] <= threshold) return;
      const last = pieces.at(-1);
      if (last) {
        const startsNew = begins(t) && last.rows.length >= 2;
        if (side === last.side && t - last.rows.at(-1) <= gap + 1 && !startsNew) {
          last.rows.push(t);
          return;
        }
      }
      pieces.push({ side, rows: [t] });
    });
    for (const { side, rows } of pieces) {
      if (rows.length < 2 && !begins(rows[0])) continue; // One stray token is noise.
      const kinds = [0, 0, 0, 0];
      for (const t of rows)
        softmax([...output.subarray(at(t, d) + 3, at(t, d) + 7)]).forEach((v, k) => (kinds[k] += v));
      marks.push({
        dimension: d,
        side: SIDES[side],
        kind: KINDS[kinds.indexOf(Math.max(...kinds))],
        start: spans[rows[0]][0],
        end: spans[rows.at(-1)][1],
        score: rows.reduce((sum, t) => sum + sides[t][side], 0) / rows.length,
      });
    }
  }
  return marks;
}

export function trim(mark, text) {
  const words = text.slice(mark.start, mark.end);
  const start = mark.start + words.length - words.trimStart().length;
  return { ...mark, start, end: start + words.trim().length };
}

const sure = (marks) => 1 - marks.reduce((p, m) => p * (1 - WEIGHTS[m.kind] * m.score), 1);

function confidence(marks) {
  const present = new Set(marks.filter((m) => m.kind !== "history").map((m) => m.side));
  if (present.size) marks = marks.filter((m) => m.kind !== "history" || present.has(m.side));
  const total = { oppose: 0, support: 0 };
  for (const m of marks) total[m.side] += WEIGHTS[m.kind] * m.score;
  const said = [...new Set(marks.filter((m) => m.kind === "current").map((m) => m.side))];
  const side =
    said.length === 1 ? said[0] : total.support > total.oppose ? "support" : "oppose";
  const mine = marks.filter((m) => m.side === side);
  return [side, (sure(mine) * total[side]) / (total.support + total.oppose)];
}

// One answer per preference, surest first. Those under the cutoff are maybes.
export function combine(marks, cutoff = 0.5) {
  const groups = new Map();
  for (const m of marks) groups.set(m.dimension, [...(groups.get(m.dimension) ?? []), m]);
  const out = [];
  for (const [dimension, group] of groups) {
    const [side, value] = confidence(group);
    const mine = group.filter((m) => m.side === side);
    const maybe = value < cutoff;
    let used = maybe ? mine : mine.filter((m) => m.kind === "current");
    if (!used.length) {
      const acts = mine.filter((m) => m.kind === "behavior" || m.kind === "single");
      const past = mine.filter((m) => m.kind === "history");
      used = sure(acts) >= cutoff ? acts : past.length ? past : mine;
    }
    const split = maybe && new Set(group.map((m) => m.side)).size > 1;
    if (!split) out.push({ dimension, side, confidence: value, maybe, marks: used });
  }
  return out.sort((a, b) => b.confidence - a.confidence);
}
