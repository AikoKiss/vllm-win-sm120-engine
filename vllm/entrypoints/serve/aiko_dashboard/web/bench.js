"use strict";
/* Bench: four cold, non-greedy streaming SSE fixtures run from the browser against the loaded model,
   measuring true TTFT, decode tok/s, prefill tok/s, latency/step, and MTP acceptance using /api/bench/metrics.
   Auto-refreshes /status and /v1/models when opened so Model/GPU never get stuck at "-". */

const BENCH_ORDER = ["conv", "struct", "prose", "prefill"];
const BENCH_PROMPTS = {
  conv: "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 400 words.",
  struct: 'Output ONLY a valid JSON array of 16 objects, no prose, no markdown fence. Keys: "id" (1..16), "name" ("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), "tags" (["t1","t2"]). Start with [ and end with ].',
  prose: "Write a clear, detailed essay on the engineering trade-offs of deep-sea fiber optic cables.",
};
const BENCH_PARAMS = { conv: [256, 1.0], struct: [384, 1.0], prose: [256, 1.0] };
const BENCH_FILLER_CHARS = 32700;   // ~12-16k tokens depending on tokenizer
const BENCH_SAMPLING = { temperature: 1.0, top_p: 1.0, min_p: 0.005 };

function benchNonce() {
  const r = Math.random().toString(36).slice(2, 10);
  return `[COLD-${Date.now()}-${r}]`;
}

const benchPayload = (id, model, nonce) => ({
  model,
  messages: [{ role: "user", content: `${nonce || benchNonce()} ${BENCH_PROMPTS[id]}` }],
  max_tokens: BENCH_PARAMS[id][0],
  ...BENCH_SAMPLING,
  stream: true,
  stream_options: { include_usage: true },
  chat_template_kwargs: { enable_thinking: false },
});

/* Seeded prefill filler (unique header nonce ensures 0% prefix-cache hit). */
function benchFiller(chars = BENCH_FILLER_CHARS) {
  let a = (20260910 ^ (Date.now() & 0xffff)) | 0;
  const rnd = () => {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
  const pick = l => l[Math.floor(rnd() * l.length)];
  const syl = ["ba", "ko", "ne", "tri", "su", "mx", "dh", "ra", "qu", "li", "vo", "ze", "pro", "net", "sync", "dat", "mon", "gw", "ssl", "rpc", "ftp", "smt", "ldap", "ntp", "x11"];
  const words = ["service", "gateway", "remote", "control", "protocol", "server", "agent", "daemon", "transfer", "session", "monitor", "relay", "name", "mail", "port", "bridge", "access", "message", "registry", "channel"];
  let out = "";
  while (out.length < chars) {
    let name = "";
    for (let i = 0, n = 3 + Math.floor(rnd() * 3); i < n; i++) name += pick(syl);
    const port = 1 + Math.floor(rnd() * 65535), proto = rnd() < .5 ? "tcp" : "udp";
    out += `${name}\t\t${port}/${proto}\t\t# ${pick(words)}${rnd() < .5 ? " " + pick(words) : ""}\n`;
  }
  return out.slice(0, chars);
}

const benchPrefillPayload = (model, nonce) => ({
  model,
  messages: [{
    role: "user",
    content: `${nonce || benchNonce()} Archive:\n` + benchFiller() + "\n\nIn one sentence, what is this document?",
  }],
  max_tokens: 16,
  ...BENCH_SAMPLING,
  stream: true,
  stream_options: { include_usage: true },
  chat_template_kwargs: { enable_thinking: false },
});

const benchBody = (id, model, nonce) => id === "prefill" ? benchPrefillPayload(model, nonce) : benchPayload(id, model, nonce);

function benchSpec(n, draftN, accepted) {
  if (!(draftN > 0) || !(n > accepted)) return null;
  return { acc: 100 * accepted / draftN, len: n / (n - accepted) };
}

function benchTimings(resp, wallMs) {
  const t = (resp && resp.timings) || {}, u = (resp && resp.usage) || {};
  const ok = v => typeof v === "number" && Number.isFinite(v) && v > 0, s = wallMs / 1000;
  let est = false;
  const take = (v, fb) => { if (ok(v)) return v; est = true; return fb; };
  const n = ok(t.predicted_n) ? t.predicted_n : ok(u.completion_tokens) ? u.completion_tokens : 0;
  const promptN = ok(t.prompt_n) ? t.prompt_n : ok(u.prompt_tokens) ? u.prompt_tokens : 0;
  if (!n && !promptN) return null;
  const tps = take(t.predicted_per_second, n && s > 0 ? n / s : 0);
  const promptTps = take(t.prompt_per_second, promptN && s > 0 ? promptN / s : 0);
  const dn = ok(t.draft_n) ? t.draft_n : 0;
  const da = typeof t.draft_n_accepted === "number" ? t.draft_n_accepted : 0;
  return { n, tps, promptN, promptTps, draftN: dn, accepted: da, spec: benchSpec(n, dn, da), est: est || !resp.timings };
}

const benchRow = (id, T) => id === "prefill"
  ? { tps: T.promptTps, n: T.promptN, ttft_ms: T.ttftMs ?? null, step_ms: null, est: T.est, pc_hits: T.pcHits ?? 0 }
  : {
      tps: T.tps,
      n: T.n,
      ttft_ms: T.ttftMs ?? null,
      step_ms: T.stepMs ?? null,
      acc: T.spec ? T.spec.acc : null,
      len: T.spec ? T.spec.len : null,
      avg_k: T.avgK ?? null,
      est: T.est,
      pc_hits: T.pcHits ?? 0,
    };

if (typeof module !== "undefined") {
  module.exports = { BENCH_ORDER, BENCH_PROMPTS, BENCH_PARAMS, benchPayload, benchFiller, benchPrefillPayload, benchBody, benchSpec, benchTimings, benchRow };
}

const BTBench = (typeof document === "undefined") ? null : (function () {
  const t = (k, p) => BTI18N.t(k, p);
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const KEY = "basalt.bench.v2";
  const ICON_CLOSE = `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>`;
  let host = null, getRig = null, run = null, returnTo = null, tick = 0, lastRigSig = "", refreshing = false;

  const origin = () => (typeof window !== "undefined" && window.BT_API_ORIGIN) || "";
  const key = () => {
    if (typeof BTLock !== "undefined" && BTLock) return BTLock.key() || "";
    try { return sessionStorage.getItem("basalt.key") || ""; } catch (_) { return ""; }
  };
  const saved = () => { try { return JSON.parse(sessionStorage.getItem(KEY) || "null"); } catch (_) { return null; } };
  const save = r => { try { sessionStorage.setItem(KEY, JSON.stringify(r)); } catch (_) { /* ignore */ } };
  const fmt = (v, d = 0) => v == null ? "-" : v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

  function curRig() {
    const r = getRig ? getRig() : { model: "", ready: false, busy: false, gpu: "", cpu: "", build: "" };
    return r || { model: "", ready: false, busy: false, gpu: "", cpu: "", build: "" };
  }
  function rigSig(r) {
    return `${r.ready}|${r.model}|${r.gpu}|${r.busy}`;
  }

  async function ensureRigFresh() {
    if (refreshing || typeof BTBar === "undefined" || !BTBar.refreshRig) return;
    refreshing = true;
    try {
      await BTBar.refreshRig();
      if (host && (!run || !run.active)) {
        const sig = rigSig(curRig());
        if (sig !== lastRigSig) draw();
      }
    } finally {
      refreshing = false;
    }
  }

  async function fetchBenchMetrics() {
    try {
      const k = key();
      const r = await fetch(origin() + "/api/bench/metrics", {
        cache: "no-store",
        headers: k ? { Authorization: `Bearer ${k}` } : {},
      });
      if (!r.ok) return null;
      return await r.json();
    } catch (_) {
      return null;
    }
  }

  function rowHtml(id) {
    const s = run ? run.rows[id] : { state: "pending" };
    let out;
    if (s.state === "running") {
      out = `<span class="bv">${((performance.now() - s.t0) / 1000).toFixed(1)} s</span>`;
    } else if (s.state === "done" && s.r) {
      const extras = [];
      if (s.r.ttft_ms != null) extras.push(`TTFT ${fmt(s.r.ttft_ms, 0)} ms`);
      if (id !== "prefill" && s.r.step_ms != null) extras.push(`${fmt(s.r.step_ms, 2)} ms/step`);
      if (id !== "prefill" && s.r.acc != null) extras.push(`acc ${fmt(s.r.acc, 0)}%`);
      const extraStr = extras.length ? ` <span class="bu">(${extras.join(" · ")})</span>` : "";
      out = `<span class="bv">${fmt(s.r.tps, id === "prefill" ? 0 : 1)}</span><span class="bu">tok/s</span>${extraStr}`;
    } else {
      out = `<span class="bw">${esc(t("bench." + (s.state === "done" ? "done" : s.state)))}</span>`;
    }
    return `<div class="br" data-id="${id}" data-s="${s.state}"><span class="bl">${esc(t("bench." + id))}</span><span class="bo">${out}</span></div>`;
  }

  function panel() {
    const rig = curRig(), r = rig.ready;
    lastRigSig = rigSig(rig);
    const phase = run && run.active ? t("bench.measuring") : "";
    const act = run && run.active
      ? `<button type="button" class="btn q" id="bn-cancel">${esc(t("bench.cancel"))}</button>`
      : `<button type="button" class="btn" id="bn-run"${r ? "" : ' aria-disabled="true"'}>${esc(t("bench.run"))}</button>`;
    const msg = run && run.msg ? t(run.msg.key, run.msg.params) : !r ? t("bench.noModel") : run && run.active ? phase : "";
    return `<div class="bnp" role="dialog" aria-modal="true" aria-label="${esc(t("topbar.bench"))}" tabindex="-1">`
      + `<div class="bh"><h2>${esc(t("bench.title"))}</h2><button type="button" class="xb" id="bn-close" aria-label="${esc(t("topbar.close"))}">${ICON_CLOSE}</button></div>`
      + `<dl class="bm"><dt>${esc(t("bench.model"))}</dt><dd>${esc(rig.model || "-")}</dd><dt>${esc(t("bench.gpu"))}</dt><dd>${esc(rig.gpu || "-")}</dd></dl>`
      + `<p class="bi">${esc(t("bench.intro"))}</p><div class="bt">${BENCH_ORDER.map(rowHtml).join("")}</div>`
      + `<div class="bf"><p class="bs" id="bn-msg" role="status">${esc(msg)}</p>${act}</div></div>`;
  }

  function draw() {
    if (!host) return;
    const f = document.activeElement, id = f && host.contains(f) ? f.id : "";
    host.innerHTML = panel();
    host.querySelector("#bn-close").onclick = close;
    const go = host.querySelector("#bn-run"), no = host.querySelector("#bn-cancel");
    if (go) go.onclick = start;
    if (no) no.onclick = cancel;
    const el = id && host.querySelector("#" + id);
    if (el) el.focus();
    else if (!f || !host.contains(f)) host.querySelector(".bnp").focus();
  }

  function tickRows() {
    if (!host || !run) {
      if (host && (!curRig().ready || !curRig().gpu)) {
        const sig = rigSig(curRig());
        if (sig !== lastRigSig) draw();
        else ensureRigFresh();
      }
      return;
    }
    for (const id of BENCH_ORDER) {
      const s = run.rows[id];
      if (s.state === "running") {
        const e = host.querySelector(`.br[data-id="${id}"] .bv`);
        if (e) e.textContent = `${((performance.now() - s.t0) / 1000).toFixed(1)} s`;
      }
    }
  }

  function close() {
    if (!host) return;
    cancel(true);
    clearInterval(tick); host.remove(); host = null;
    document.removeEventListener("keydown", onKey, true);
    if (returnTo && document.contains(returnTo)) returnTo.focus();
  }

  function onKey(e) { if (e.key === "Escape" && host) { e.stopPropagation(); close(); } }

  function cancel(quiet) {
    if (!run || !run.active) return;
    run.active = false; run.ctl.abort();
    for (const id of BENCH_ORDER) run.rows[id] = { state: "pending" };
    run.msg = quiet === true ? null : { key: "bench.cancelled" };
    if (quiet !== true) draw();
  }

  async function postStream(id, model, nonce, ctl, allowFallbackNoKwargs = true) {
    const k = key();
    const payload = benchBody(id, model, nonce);
    if (!allowFallbackNoKwargs) delete payload.chat_template_kwargs;

    const mBefore = await fetchBenchMetrics();
    const t0 = performance.now();
    const r = await fetch(origin() + "/v1/chat/completions", {
      method: "POST",
      signal: ctl.signal,
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        ...(k ? { Authorization: `Bearer ${k}` } : {}),
      },
      body: JSON.stringify(payload),
    });

    if (!r.ok) {
      const errJson = await r.json().catch(() => null);
      const errMsg = (errJson && errJson.error && errJson.error.message) || `HTTP ${r.status}`;
      if (r.status === 400 && allowFallbackNoKwargs && /chat_template|unknown|extra/i.test(errMsg)) {
        return postStream(id, model, nonce, ctl, false);
      }
      throw new Error(errMsg);
    }

    let firstTok = null;
    let promptN = 0;
    let compN = 0;
    let chunkFallback = 0;

    if (r.body && r.body.getReader) {
      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) !== -1) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") continue;
          let obj;
          try { obj = JSON.parse(data); } catch (_) { continue; }
          if (obj.usage) {
            if (typeof obj.usage.prompt_tokens === "number") promptN = obj.usage.prompt_tokens;
            if (typeof obj.usage.completion_tokens === "number") compN = obj.usage.completion_tokens;
          }
          const ch = obj.choices && obj.choices[0];
          if (ch && ch.delta) {
            if (ch.delta.content || ch.delta.reasoning_content || ch.delta.reasoning) {
              if (firstTok === null) firstTok = performance.now();
              chunkFallback += 1;
            }
          }
        }
      }
    } else {
      const j = await r.json();
      const end = performance.now();
      const T = benchTimings(j, end - t0);
      if (!T) throw new Error("empty response");
      return benchRow(id, T);
    }

    const tEnd = performance.now();
    const mAfter = await fetchBenchMetrics();
    if (!compN) compN = chunkFallback;
    if (!compN && !promptN) throw new Error("empty response");

    const ttftMs = firstTok !== null ? Math.max(0.1, firstTok - t0) : Math.max(0.1, tEnd - t0);
    const decMs = firstTok !== null ? Math.max(0.1, tEnd - firstTok) : Math.max(0.1, tEnd - t0);
    const promptTps = promptN > 0 ? promptN / (ttftMs / 1000) : 0;
    const decTps = compN > 1 ? (compN - 1) / (decMs / 1000) : compN / (decMs / 1000);

    let avgK = null, acc = null, len = null, stepMs = null, pcHits = 0;
    if (mBefore && mAfter) {
      const dDrafts = Math.max(0, (mAfter.spec_drafts || 0) - (mBefore.spec_drafts || 0));
      const dDraftTok = Math.max(0, (mAfter.spec_draft_tokens || 0) - (mBefore.spec_draft_tokens || 0));
      const dAccTok = Math.max(0, (mAfter.spec_accepted_tokens || 0) - (mBefore.spec_accepted_tokens || 0));
      pcHits = Math.max(0, (mAfter.prefix_cache_hits || 0) - (mBefore.prefix_cache_hits || 0));
      if (dDrafts > 0 && dDraftTok > 0) {
        avgK = dDraftTok / dDrafts;
        acc = (100 * dAccTok) / dDraftTok;
        len = 1 + dAccTok / dDrafts;
        stepMs = decMs / dDrafts;
      } else if (compN > 1) {
        stepMs = decMs / (compN - 1);
      }
    } else if (compN > 1) {
      stepMs = decMs / (compN - 1);
    }

    return benchRow(id, {
      n: compN,
      tps: decTps,
      promptN,
      promptTps,
      ttftMs,
      stepMs,
      avgK,
      spec: acc != null ? { acc, len } : null,
      est: !(mBefore && mAfter),
      pcHits,
    });
  }

  async function start() {
    let rig = curRig();
    if (!rig.ready) {
      await ensureRigFresh();
      rig = curRig();
    }
    if (!rig.ready) return;
    if (rig.busy) {
      run = { active: false, rows: Object.fromEntries(BENCH_ORDER.map(i => [i, { state: "pending" }])), msg: { key: "bench.waitIdle" } };
      draw();
      return;
    }
    const me = run = { active: true, ctl: new AbortController(), msg: "", rows: {} };
    const results = {};
    try {
      for (const id of BENCH_ORDER) me.rows[id] = { state: "pending" };
      for (const id of BENCH_ORDER) {
        me.rows[id] = { state: "running", t0: performance.now() };
        draw();
        const r = await postStream(id, rig.model, benchNonce(), me.ctl);
        me.rows[id] = { state: "done", r };
        results[id] = r;
        draw();
      }
    } catch (e) {
      if (run !== me || !me.active) return;
      me.active = false;
      for (const id of BENCH_ORDER) me.rows[id] = { state: "pending" };
      me.msg = { key: "bench.failed", params: { msg: e.message } };
      draw();
      return;
    }
    me.active = false;
    const result = { model: rig.model, gpu: rig.gpu, cpu: rig.cpu, build: rig.build, rows: results, at: Date.now() };
    save(result);
    show(result);
  }

  function show(result) {
    clearInterval(tick); host && host.remove(); host = null;
    document.removeEventListener("keydown", onKey, true);
    BTShare.open({ bench: result, model: result.model, gpu: result.gpu, cpu: result.cpu, build: result.build, again: () => open(getRig, true) });
  }

  function open(rigFn, fresh) {
    close();
    getRig = rigFn;
    const prev = saved();
    if (prev && !fresh) { show(prev); return; }
    returnTo = document.activeElement;
    run = null;
    host = document.createElement("div");
    host.className = "scrim";
    document.body.append(host);
    host.addEventListener("mousedown", e => { if (e.target === host) close(); });
    document.addEventListener("keydown", onKey, true);
    draw();
    if (!curRig().ready || !curRig().gpu) ensureRigFresh();
    tick = setInterval(tickRows, 250);
  }

  BTI18N.onChange(() => draw());
  return { open, close };
})();
