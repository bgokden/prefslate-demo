// Loads the model and reads texts, away from the page so it stays responsive. Texts stay here.
import * as ort from "./vendor/ort.wasm.min.mjs";
import { Tokenizer } from "./vendor/tokenizers.min.mjs";
import { combine, findMarks, offsets, trim } from "./marks.js?v=3b1fae32";

const LIMIT = 2000; // Tokens. Memory grows with the square of the length.
ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.wasm.numThreads = 1; // More threads need headers that GitHub Pages does not send.

let ready;

function joined(parts) {
  const all = new Uint8Array(parts.reduce((sum, x) => sum + x.length, 0));
  let at = 0;
  for (const part of parts.splice(0)) {
    all.set(part, at);
    at += part.length;
  }
  return all;
}

async function download(url, report) {
  const cache = await globalThis.caches?.open("prefslate").catch(() => null); // Not on every page.
  let answer = await cache?.match(url);
  if (!answer) {
    answer = await fetch(url);
    if (!answer.ok) throw new Error(`the model file did not load (${answer.status})`);
    const parts = [];
    let got = 0;
    for (const reader = answer.body.getReader(); ; ) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      report((got += value.length));
    }
    const all = joined(parts); // Not a Blob, which Safari fails to read at this size.
    await cache?.put(url, new Response(all)).catch(() => {}); // Full storage is fine.
    return all;
  }
  return new Uint8Array(await answer.arrayBuffer());
}

// Addresses name an exact version of a model. Older versions that the browser kept are removed.
async function forget(base) {
  const [repository, version] = base.split("/resolve/");
  if (!version) return;
  const cache = await globalThis.caches?.open("prefslate");
  for (const { url } of (await cache?.keys()) ?? [])
    if (url.startsWith(`${repository}/resolve/`) && !url.startsWith(base)) await cache.delete(url);
}

// Hugging Face counts a download when config.json is fetched. Nothing waits for it.
function counted(base) {
  const [repository, version] = base.split("/resolve/");
  if (version) fetch(`${repository}/resolve/main/config.json`, { cache: "no-store" }).catch(() => {});
}

async function load(base, pieces) {
  const file = (name) => new URL(name, base).href;
  await forget(base).catch(() => {});
  const about = await (await fetch(file("prefslate.json"))).json();
  const got = {};
  const [words, ...rest] = await Promise.all(
    ["tokenizer.json", ...pieces].map((name) =>
      download(file(name), (size) => {
        got[name] = size;
        postMessage({ type: "progress", got: Object.values(got).reduce((a, b) => a + b) });
      }),
    ),
  );
  if (pieces.some((name) => got[name])) counted(base); // Not when the browser had kept the model.
  const bytes = rest.length > 1 ? joined(rest) : rest[0];
  postMessage({ type: "starting" });
  const tokenizer = new Tokenizer(JSON.parse(new TextDecoder().decode(words)), {});
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  return { about, tokenizer, session };
}

async function read(text) {
  const { about, tokenizer, session } = await ready;
  const { ids, tokens } = tokenizer.encode(text);
  if (ids.length > LIMIT)
    throw new Error("the text is too long. This page reads up to about 1,500 words at a time.");
  const shape = [1, ids.length];
  const started = performance.now();
  const { marks } = await session.run({
    input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
    attention_mask: new ort.Tensor("int64", new BigInt64Array(ids.length).fill(1n), shape),
  });
  const found = findMarks(marks.data, offsets(tokens, text, about), about.preferences, {
    threshold: about.word_cutoff,
  });
  return { found: combine(found.map((m) => trim(m, text))), ms: performance.now() - started };
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      ready = load(data.base, data.pieces);
      await ready;
      postMessage({ type: "ready" });
    } else postMessage({ type: "found", id: data.id, ...(await read(data.text)) });
  } catch (error) {
    postMessage({ type: "error", id: data.id, message: error.message });
  }
};
