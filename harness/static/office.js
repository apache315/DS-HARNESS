// L'ufficio (C.4, O.2): anima la scena di harness/office.py. Qui non si decide niente:
// posti, azioni e fumetti arrivano da /run/<id>/scene.json. Il testo del run entra nella pagina
// solo come testo (textContent o fillText), mai come HTML. Piano: docs/PIANO_UFFICIO.md.
"use strict";

(() => {
  const main = document.querySelector("main");
  const RUN = main.dataset.run;
  const TOKEN = main.dataset.token;
  const W = 320, H = 180, S = 3;
  const POLL_MS = 1000;
  const SPEED = 70; // pixel logici al secondo
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const canvas = document.getElementById("office");
  canvas.width = W * S;
  canvas.height = H * S;
  const g = canvas.getContext("2d");
  g.imageSmoothingEnabled = false;
  g.scale(S, S);

  const C = {
    wall: "#cfd9dc", wallLine: "#9aa7ad", floor: "#e9e2d2", tile: "#e0d8c5", wood: "#9a6434",
    woodDark: "#6e4422", metal: "#9aa1a8", metalLight: "#bcc3c9", screen: "#2b2b33",
    screenOn: "#58c79a", glass: "#cfeaf3", glassLine: "#7fb3c2", paper: "#fbfaf6", ink: "#2a2a2a",
    muted: "#6b6b6b", ok: "#2f8a52", ko: "#c0392b", run: "#d68a14", skin: "#f1c27d",
    shoe: "#3a3a48",
  };
  const LOOK = {
    planner: { body: "#7f77dd", hair: "#3b2a1a" },
    data_engineer: { body: "#1d9e75", hair: "#8a4b2a" },
    modeler: { body: "#d85a30", hair: "#222222" },
    evaluator: { body: "#888780", hair: "#c9a14a" },
    reporter: { body: "#d4537e", hair: "#5a3a7a" },
    manager: { body: "#3d4a5c", hair: "#9a9a9a" },
  };
  const ORDER = ["planner", "data_engineer", "modeler", "evaluator", "reporter"];
  const DESK = {};
  ORDER.forEach((id, i) => { DESK[id] = { x: 6 + i * 48, y: 140 }; });
  const MANAGER_DESK = { x: 252, y: 140 };
  const BOARD = { x: 6, y: 6, w: 104, h: 46 };
  const SANDBOX = { x: 122, y: 4, w: 82, h: 52 };
  const CABINET = { x: 216, y: 14, w: 30, h: 42 };
  const COFFEE = { x: 298, y: 62 };
  const COFFEE_SPOTS = [[282, 72], [266, 82], [284, 94], [262, 100], [278, 110]];
  const READ_TOOLS = ["read_file", "query_duckdb", "list_files"];

  const seat = (id) => ({ x: DESK[id].x + 16, y: DESK[id].y - 11 }); // dietro la scrivania
  const actors = {};
  ORDER.forEach((id, i) => {
    const [x, y] = COFFEE_SPOTS[i];
    actors[id] = { id, x, y, tx: x, ty: y, errand: null, reading: 0 };
  });
  const manager = { x: MANAGER_DESK.x + 16, y: MANAGER_DESK.y - 11, stampUntil: 0, last: "" };

  let scene = null;
  let lastSeq = null;
  let selected = null; // "agent:<id>" | "files" | null
  let filesShown = [];

  // ---------- disegno ----------
  const R = (x, y, w, h, col) => { g.fillStyle = col; g.fillRect(Math.round(x), Math.round(y), w, h); };
  const T = (s, x, y, col, size = 5, align = "left") => {
    g.fillStyle = col;
    g.font = `${size}px ui-monospace, Menlo, monospace`;
    g.textAlign = align;
    g.fillText(s, Math.round(x), Math.round(y));
  };
  const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

  function person(x, y, look, pose, t) {
    const bob = pose === "cheer" && !still ? (Math.floor(t * 4) % 2) * -2 : 0;
    y += bob;
    R(x + 2, y, 4, 2, look.hair);
    R(x + 2, y + 2, 4, 3, C.skin);
    R(x + 3, y + 3, 1, 1, C.ink);
    R(x + 5, y + 3, 1, 1, C.ink);
    R(x + 1, y + 5, 6, 5, look.body);
    const f = still ? 0 : Math.floor(t * 8) % 2;
    if (pose === "type") {
      R(x, y + 6 + f, 1, 2, C.skin);
      R(x + 7, y + 7 - f, 1, 2, C.skin);
    } else if (pose === "cheer") {
      R(x, y + 1, 1, 4, C.skin);
      R(x + 7, y + 1, 1, 4, C.skin);
    } else if (pose === "cup") {
      R(x, y + 6, 1, 3, C.skin);
      R(x + 7, y + 6, 2, 2, C.paper);
      if (!still) R(x + 8, y + 4 - (Math.floor(t * 3) % 3), 1, 1, "#d9d9d9");
    } else if (pose === "read") {
      R(x - 1, y + 6, 3, 3, C.paper);
      R(x + 6, y + 6, 3, 3, C.paper);
    } else {
      R(x, y + 6, 1, 3, C.skin);
      R(x + 7, y + 6, 1, 3, C.skin);
    }
    const step = pose === "walk" && !still ? Math.floor(t * 8) % 2 : 0;
    R(x + 2, y + 10, 1, 3 - step, C.shoe);
    R(x + 5, y + 10, 1, 2 + step, C.shoe);
  }

  function desk(x, y, on, t) {
    R(x + 2, y - 10, 12, 8, C.screen);
    R(x + 3, y - 9, 10, 6, on ? (Math.floor(t * 2) % 2 ? C.screenOn : "#4fb88d") : "#3a3a44");
    R(x + 7, y - 2, 3, 2, C.screen);
    R(x, y, 30, 3, C.wood);
    R(x + 1, y + 3, 2, 8, C.woodDark);
    R(x + 27, y + 3, 2, 8, C.woodDark);
  }

  function bubble(x, y, text, col = C.ink) {
    const s = clip(text, 34);
    g.font = "5px ui-monospace, Menlo, monospace";
    const w = Math.ceil(g.measureText(s).width) + 6;
    const bx = Math.max(2, Math.min(W - w - 2, x - w / 2));
    const by = Math.max(2, y - 10);
    R(bx, by, w, 8, C.paper);
    R(bx, by + 8, w, 1, "#c9c4b8");
    R(Math.max(bx + 2, Math.min(bx + w - 4, x)), by + 8, 2, 2, C.paper);
    T(s, bx + 3, by + 6, col);
  }

  function room(t) {
    R(0, 0, W, 58, C.wall);
    R(0, 56, W, 2, C.wallLine);
    R(0, 58, W, H - 58, C.floor);
    for (let i = 0; i < W; i += 16) {
      for (let j = 58; j < H; j += 16) R(i + (((j - 58) / 16) % 2 ? 8 : 0), j, 8, 8, C.tile);
    }
    // lavagna
    R(BOARD.x - 1, BOARD.y - 1, BOARD.w + 2, BOARD.h + 2, C.metal);
    R(BOARD.x, BOARD.y, BOARD.w, BOARD.h, C.paper);
    // sandbox: la stanza a vetri dove girano gli script
    R(SANDBOX.x, SANDBOX.y, SANDBOX.w, SANDBOX.h, C.glass);
    R(SANDBOX.x, SANDBOX.y, SANDBOX.w, 2, C.glassLine);
    R(SANDBOX.x, SANDBOX.y, 2, SANDBOX.h, C.glassLine);
    R(SANDBOX.x + SANDBOX.w - 2, SANDBOX.y, 2, SANDBOX.h, C.glassLine);
    T("sandbox", SANDBOX.x + 4, SANDBOX.y + 8, "#2d5d6a");
    // schedario
    R(CABINET.x, CABINET.y, CABINET.w, CABINET.h, C.metal);
    for (let k = 0; k < 4; k++) {
      R(CABINET.x + 2, CABINET.y + 2 + k * 10, CABINET.w - 4, 8, C.metalLight);
      R(CABINET.x + 12, CABINET.y + 5 + k * 10, 6, 2, "#6b7177");
    }
    T("schedario", CABINET.x + CABINET.w / 2, CABINET.y - 3, C.muted, 5, "center");
    // macchinetta del caffè
    R(COFFEE.x, COFFEE.y, 16, 28, "#4a4a52");
    R(COFFEE.x + 3, COFFEE.y + 4, 10, 6, "#b33a3a");
    R(COFFEE.x + 6, COFFEE.y + 15, 4, 4, "#222");
    if (!still) R(COFFEE.x + 7, COFFEE.y + 12 - (Math.floor(t * 2) % 2), 1, 2, "#dcdcdc");
    T("caffè", COFFEE.x + 8, COFFEE.y + 35, C.muted, 5, "center");
  }

  function board(s) {
    const phases = s.board.phases;
    const mark = { done: "✓", running: "▶", failed: "✗", skipped: "↷", waiting: "·" };
    const tone = { done: C.ok, running: C.run, failed: C.ko, skipped: C.muted, waiting: C.muted };
    phases.forEach((p, i) => {
      const x = BOARD.x + 4 + (i % 2) * 52;
      const y = BOARD.y + 9 + Math.floor(i / 2) * 9;
      const secs = p.seconds && p.status !== "waiting" ? ` ${p.seconds}s` : "";
      T(`${mark[p.status] || "?"} ${p.label}${secs}`, x, y, tone[p.status] || C.muted);
    });
    const y = BOARD.y + BOARD.h - 4;
    if (s.status === "running") {
      T("in corso", BOARD.x + 4, y, C.run);
    } else {
      const col = s.status === "approved" ? C.ok : (s.status === "failed" ? C.ko : C.run);
      const r = s.board.result;
      const line = r ? `${r.model} · ${r.metric} ${fmt(r.value, 3)}` : s.outcome;
      T(clip(line, 30), BOARD.x + 4, y, col);
    }
  }

  function sandbox(s, t) {
    const sb = s.sandbox;
    const mx = SANDBOX.x + 30, my = SANDBOX.y + 12;
    R(mx, my, 24, 16, C.screen);
    R(mx + 1, my + 1, 22, 14, sb.light === "running" ? "#173b2c" : "#26262e");
    if (sb.light === "running") {
      T(`${sb.seconds}${sb.max ? "/" + sb.max : ""}s`, mx + 12, my + 10, "#8ff0b8", 5, "center");
    }
    R(mx + 10, my + 16, 4, 4, C.screen);
    const light = { running: C.run, ok: C.ok, failed: C.ko }[sb.light] || "#9aa";
    const blink = sb.light === "running" && !still && Math.floor(t * 2) % 2;
    R(SANDBOX.x + SANDBOX.w - 10, SANDBOX.y + 5, 5, 5, blink ? "#f5c06a" : light);
  }

  function files(s, t) {
    const n = Math.min(s.files.length, 12);
    for (let k = 0; k < n; k++) {
      R(CABINET.x + 32, CABINET.y + CABINET.h - 2 - k * 2.5, 9, 2, C.paper);
    }
    if (n) T(String(s.files.length), CABINET.x + 36, CABINET.y + CABINET.h - 6 - n * 2.5, C.muted);
  }

  function managerDesk(s, t, now) {
    const m = s.manager;
    person(manager.x, manager.y, LOOK.manager, now < manager.stampUntil ? "type" : "idle", t);
    desk(MANAGER_DESK.x, MANAGER_DESK.y, true, t); // la scrivania copre le gambe di chi è seduto
    T("responsabile", MANAGER_DESK.x + 15, MANAGER_DESK.y + 18, C.muted, 5, "center");
    if (m.sent_back_to) {
      const who = (s.agents.find((a) => a.id === m.sent_back_to) || {}).name || m.sent_back_to;
      bubble(manager.x + 4, manager.y - 2, `rimandato a ${who}`, C.ko);
    } else if (m.stamp && now < manager.stampUntil) {
      bubble(manager.x + 4, manager.y - 2, `${m.stage} ${m.checks}`, m.stamp === "ok" ? C.ok : C.ko);
    }
    if (m.stamp) {
      T(m.stamp === "ok" ? "✓" : "✗", MANAGER_DESK.x + 26, MANAGER_DESK.y - 3,
        m.stamp === "ok" ? C.ok : C.ko, 7);
    }
  }

  function confetti(t) {
    const cols = ["#7f77dd", "#1d9e75", "#d85a30", "#d4537e", "#f2c14e"];
    for (let k = 0; k < 40; k++) {
      const x = (k * 37 + Math.sin(t + k) * 6) % W;
      const y = ((k * 23 + t * (18 + (k % 5) * 4)) % (H - 20)) + 2;
      R(x, y, 2, 1 + (k % 2), cols[k % cols.length]);
    }
  }

  // ---------- movimento ----------
  function targetOf(a, view) {
    if (a.errand) return a.errand.leg === 0 ? { x: CABINET.x + 8, y: 60 } : seat(a.id);
    if (view.place === "desk") return seat(a.id);
    if (view.place === "sandbox") return { x: SANDBOX.x + 38, y: SANDBOX.y + 34 };
    const i = ORDER.indexOf(a.id);
    const [x, y] = COFFEE_SPOTS[i];
    return { x, y };
  }

  function move(a, dt) {
    const dx = a.tx - a.x, dy = a.ty - a.y;
    const d = Math.hypot(dx, dy);
    if (still || d <= SPEED * dt) { a.x = a.tx; a.y = a.ty; return false; }
    a.x += (dx / d) * SPEED * dt;
    a.y += (dy / d) * SPEED * dt;
    return true;
  }

  function onScene(s, now) {
    const tool = s.last_tool;
    if (lastSeq === null) lastSeq = tool ? tool.seq : 0; // all'apertura non si rivede il passato
    if (tool && tool.seq > lastSeq && tool.agent && actors[tool.agent]) {
      const a = actors[tool.agent];
      const view = s.agents.find((v) => v.id === tool.agent);
      if (tool.tool === "write_file" && view && view.place === "desk" && !a.errand) {
        a.errand = { leg: 0, wait: 0 };
      } else if (READ_TOOLS.includes(tool.tool)) {
        a.reading = now + 1500;
      }
      lastSeq = tool.seq;
    }
    const stampKey = `${s.manager.stage}|${s.manager.checks}`;
    if (s.manager.stamp && stampKey !== manager.last) {
      if (manager.last !== "") manager.stampUntil = now + 2500;
      manager.last = stampKey;
    }
  }

  // ---------- ciclo ----------
  let before = performance.now();
  function frame(now) {
    const dt = Math.min((now - before) / 1000, 0.1);
    before = now;
    const t = now / 1000;
    room(t);
    if (scene) {
      board(scene);
      sandbox(scene, t);
      files(scene, t);
      const views = Object.fromEntries(scene.agents.map((v) => [v.id, v]));
      ORDER.forEach((id) => {
        const d = DESK[id];
        const view = views[id];
        const a = actors[id];
        const on = view && ["think", "script"].includes(view.action) && view.place === "desk";
        T(view ? view.name : id, d.x + 15, d.y + 18, C.muted, 5, "center");
        if (!view || view.place === "off") {
          desk(d.x, d.y, false, t);
          R(d.x + 15, d.y - 9, 15, 8, C.paper);
          T("spento", d.x + 22, d.y - 3, C.ko, 5, "center");
          return;
        }
        const goal = targetOf(a, view);
        a.tx = goal.x; a.ty = goal.y;
        const walking = move(a, dt);
        if (a.errand && !walking) {
          if (a.errand.leg === 0) {
            a.errand.wait += dt;
            if (a.errand.wait > 0.6) a.errand.leg = 1;
          } else {
            a.errand = null;
          }
        }
        let pose = "idle";
        if (walking) pose = "walk";
        else if (view.action === "cheer") pose = "cheer";
        else if (view.place === "coffee") pose = "cup";
        else if (now < a.reading) pose = "read";
        else if (view.action === "think" || view.action === "script") pose = "type";
        const seated = !walking && a.x === seat(id).x && a.y === seat(id).y;
        if (seated) {
          person(a.x, a.y, LOOK[id], pose, t);
          desk(d.x, d.y, on, t);
        } else {
          desk(d.x, d.y, on, t);
          person(a.x, a.y, LOOK[id], pose, t);
        }
        if (a.errand && a.errand.leg === 0) R(a.x + 7, a.y + 6, 3, 4, C.paper);
        if (!walking && view.bubble) bubble(a.x + 4, a.y - 2, view.bubble);
        if (view.action === "done" && !walking) T("✓", a.x + 9, a.y + 2, C.ok, 6);
        if (view.action === "failed" && !walking) T("!", a.x + 9, a.y + 2, C.ko, 7);
        if (selected === `agent:${id}`) R(a.x - 1, a.y + 14, 10, 1, C.run);
      });
      managerDesk(scene, t, now);
      if (scene.status === "approved" && !still) confetti(t);
    } else {
      T("in attesa del run…", W / 2, H / 2, C.muted, 6, "center");
    }
    requestAnimationFrame(frame);
  }

  // ---------- testo e pannelli ----------
  const $ = (id) => document.getElementById(id);
  const fmt = (n, digits) => Number(n).toLocaleString("it-IT", {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
  });
  const clock = (sec) => {
    const m = Math.floor(sec / 60), s = sec % 60;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  };
  function el(tag, text, cls) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  }

  function header(s) {
    $("title").textContent = s.title;
    const cost = s.cost_usd === null ? "costo n/d" : `${fmt(s.cost_usd, 2)} $`;
    $("meta").textContent = `${clock(s.seconds)} · ${fmt(s.tokens, 0)} token · ${cost}`;
    const working = s.agents.find((a) => a.action === "think" || a.action === "script");
    let line;
    if (s.status !== "running") {
      const r = s.board.result;
      const ci = r && r.ci && r.ci[0] !== null ? ` [${fmt(r.ci[0], 3)}-${fmt(r.ci[1], 3)}]` : "";
      line = `Esito: ${s.outcome}` + (r ? ` · ${r.model} · ${r.metric} ${fmt(r.value, 3)}${ci}` : "");
    } else if (working) {
      const cap = working.max_steps ? ` di ${working.max_steps}` : "";
      line = `${working.name} · step ${working.step}${cap} · ${working.bubble}`;
    } else {
      line = "in avvio";
    }
    $("status").textContent = line;
    const report = $("report");
    report.hidden = !s.report;
  }

  function detail(s) {
    const box = $("detail");
    box.replaceChildren();
    if (selected === "files") {
      box.append(el("h2", "Schedario"));
      filesShown = s.files.slice(-30);
      if (!filesShown.length) box.append(el("p", "Ancora nessun file.", "small"));
      const list = el("div", undefined, "files");
      filesShown.forEach((f) => {
        const b = el("button", `${f.path} · ${size(f.size)}`, "secondary");
        b.type = "button";
        b.addEventListener("click", () => preview(f.path));
        list.append(b);
      });
      box.append(list, el("pre", "", "preview"));
      box.querySelector(".preview").hidden = true;
      return;
    }
    const id = selected && selected.startsWith("agent:") ? selected.slice(6) : null;
    const view = id ? s.agents.find((a) => a.id === id) : s.agents.find(
      (a) => a.action === "think" || a.action === "script");
    if (!view) {
      box.append(el("p", "Clicca su un omino per vedere cosa fa, o sullo schedario per i file.",
        "small"));
      return;
    }
    const words = { idle: "in pausa caffè", think: "pensa", script: "esegue uno script",
      done: "ha finito", failed: "si è fermato", cheer: "festeggia", wait: "aspetta" };
    box.append(el("h2", view.name), el("p", words[view.action] || view.action, "small"));
    const mine = view.action === "think" || view.action === "script";
    if (mine && s.tools.length) {
      const ul = el("ul", undefined, "tools");
      s.tools.slice().reverse().forEach((tool) => {
        const li = el("li");
        li.append(el("b", tool.ok ? "✓ " : "✗ ", tool.ok ? "ok" : "ko"),
          el("span", `${tool.tool} ${tool.target}`), el("small", ` ${fmt(tool.seconds, 1)} s`));
        ul.append(li);
      });
      box.append(ul);
    }
  }

  const size = (n) => (n < 1024 ? `${n} B` : n < 1048576 ? `${fmt(n / 1024, 1)} KB`
    : `${fmt(n / 1048576, 1)} MB`);

  async function preview(path) {
    const url = `/run/${encodeURIComponent(RUN)}/file.json?t=${encodeURIComponent(TOKEN)}` +
      `&path=${encodeURIComponent(path)}`;
    const pre = document.querySelector("#detail .preview");
    try {
      const r = await fetch(url, { cache: "no-store" });
      const data = r.ok ? await r.json() : { preview: "file non disponibile" };
      pre.textContent = `${path}\n\n${data.preview}`;
    } catch (e) {
      pre.textContent = "file non disponibile";
    }
    pre.hidden = false;
  }

  canvas.addEventListener("click", (ev) => {
    if (!scene) return;
    const box = canvas.getBoundingClientRect();
    const x = ((ev.clientX - box.left) / box.width) * W;
    const y = ((ev.clientY - box.top) / box.height) * H;
    const hit = ORDER.find((id) => {
      const a = actors[id];
      return x >= a.x - 3 && x <= a.x + 11 && y >= a.y - 3 && y <= a.y + 15;
    });
    if (hit) selected = `agent:${hit}`;
    else if (x >= CABINET.x && x <= CABINET.x + 44 && y >= CABINET.y - 8 && y <= CABINET.y + CABINET.h) selected = "files";
    else selected = null;
    detail(scene);
  });

  // ---------- aggiornamento ----------
  let timer = null;
  async function poll() {
    timer = null;
    if (document.hidden) return;
    try {
      const r = await fetch(`/run/${encodeURIComponent(RUN)}/scene.json?t=${encodeURIComponent(TOKEN)}`,
        { cache: "no-store" });
      if (r.ok) {
        const s = await r.json();
        const changed = !scene || s.seq !== scene.seq || s.status !== scene.status;
        onScene(s, performance.now());
        scene = s;
        header(s);
        if (changed && selected !== "files") detail(s);
        if (selected === "files" && changed && filesShown.length !== s.files.slice(-30).length) {
          detail(s);
        }
      }
    } catch (e) {
      $("status").textContent = "il server della pagina non risponde";
    }
    if (!scene || scene.status === "running") timer = setTimeout(poll, POLL_MS);
  }
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && timer === null && (!scene || scene.status === "running")) poll();
  });
  $("report").href = `/run/${encodeURIComponent(RUN)}/report?t=${encodeURIComponent(TOKEN)}`;
  poll();
  requestAnimationFrame(frame);
})();
