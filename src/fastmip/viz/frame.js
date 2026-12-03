// Page script of a project figure: resolves colour tokens per theme, draws the view chosen by the controls, exports it.
(function () {
  "use strict";
  const spec = JSON.parse(document.getElementById("spec").textContent);
  const W = spec.base.width, H = spec.base.height;
  const root = document.documentElement, plot = document.getElementById("plot");
  const state = {};
  spec.controls.forEach(c => { state[c.id] = c.default; });
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let mode = "dark";
  try { mode = localStorage.getItem("fastmip-theme") || "dark"; } catch (e) { /* storage may be blocked */ }
  // page state in the link, for screenshots and sharing: #light&noise=observation
  // `embed`: shown in a frame of the project map, which has its own navigation; only the page's own hash is read,
  // since frames over file:// cannot reach each other's DOM
  let embed = false;
  location.hash.slice(1).split("&").forEach(part => {
    const kv = part.split("=");
    if (part === "light" || part === "dark") mode = part;
    else if (part === "embed") embed = true;
    else if (kv.length === 2) spec.controls.forEach(c => { if (c.id === kv[0] && c.options.some(o => o[0] === kv[1])) state[c.id] = kv[1]; });
  });
  if (embed) {
    root.classList.add("embed");
    ["back", "to-map", "recent"].forEach(id => { const e = document.getElementById(id); if (e) e.hidden = true; });
  }

  function rgba(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return "rgba(" + (n >> 16) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")";
  }
  // '@name' or '@name/opacity' -> colour of the active theme
  function resolve(x) {
    if (typeof x === "string") {
      const m = /^@([a-z0-9]+)(?:\/([0-9.]+))?$/.exec(x);
      if (!m) return x;
      const hex = spec.theme[mode][m[1]];
      return m[2] ? rgba(hex, +m[2]) : hex;
    }
    if (Array.isArray(x)) return x.map(resolve);
    if (x && typeof x === "object") { const o = {}; for (const k in x) o[k] = resolve(x[k]); return o; }
    return x;
  }
  function merge(a, b) {
    const o = Object.assign({}, a);
    for (const k in b) {
      o[k] = (b[k] && typeof b[k] === "object" && !Array.isArray(b[k]) && a[k] && typeof a[k] === "object" && !Array.isArray(a[k])) ? merge(a[k], b[k]) : b[k];
    }
    return o;
  }
  function viewKey() { return spec.controls.map(c => state[c.id]).join("|"); }

  // chips in a strip at the top of the stage (from 8 px, about 23 px high), left-aligned with the title;
  // positions need the drawn plot area, so they are placed after the first draw
  const TAG = { top: 8, size: 12, pad: 3, gap: 8, room: 26 };
  let ruler = null;
  function tagNotes(tags) {
    const s = plot._fullLayout._size, t = plot._fullLayout.title;
    let x = t.xref === "container" ? t.x * W : s.l + t.x * s.w;
    ruler = ruler || document.createElement("canvas").getContext("2d");
    ruler.font = TAG.size + "px " + spec.base.font.family;
    return tags.map(text => {
      const note = { text: text, showarrow: false, xref: "paper", yref: "paper", xanchor: "left", yanchor: "top",
        x: (x - s.l) / s.w, y: 1 + (s.t - TAG.top) / s.h, borderpad: TAG.pad, borderwidth: 1,
        font: { family: spec.base.font.family, size: TAG.size, color: resolve("@ink2") },
        bgcolor: resolve("@panel"), bordercolor: resolve("@axis") };
      x += ruler.measureText(text).width + 2 * TAG.pad + 2 + TAG.gap;
      return note;
    });
  }

  function draw(animate) {
    const v = spec.views[viewKey()];
    let layout = merge(spec.base, v.layout);
    // extra axes (xaxis2, ...) take the base axis style
    for (const k in layout) if (/^[xy]axis\d+$/.test(k)) layout[k] = merge(spec.base[k[0] + "axis"], layout[k]);
    layout = merge(layout, { title: { text: v.title, subtitle: { text: v.message } } });
    // the chips take a strip at the top of the stage; title and subtitle move down by its height
    if (v.tags && v.tags.length) layout.title.y -= TAG.room / H;
    layout.transition = { duration: animate && !still ? 350 : 0, easing: "cubic-in-out" };
    const drawn = Plotly.react(plot, resolve(v.traces), resolve(layout), { displayModeBar: false, responsive: false });
    // tags go into the layout, not the page, so that the PNG and SVG exports carry them
    if (v.tags && v.tags.length) drawn.then(() => Plotly.relayout(plot, { annotations: (plot.layout.annotations || []).concat(tagNotes(v.tags)) }));
    // keep the chosen view in the link, so that Back from another page returns to this view; `embed` survives a reload
    const tokens = (embed ? ["embed"] : []).concat(spec.controls.map(c => c.id + "=" + state[c.id]));
    try { history.replaceState(null, "", "#" + tokens.join("&")); } catch (e) { /* ignore */ }
  }

  function fit() {
    const box = document.getElementById("fit").getBoundingClientRect();
    const s = Math.max(0.2, Math.min((box.width - 32) / W, box.height / H));
    plot.style.transform = "scale(" + s + ")";
    const stage = document.getElementById("stage");
    stage.style.width = W * s + "px"; stage.style.height = H * s + "px";
  }

  function setTheme(m) {
    mode = m; root.setAttribute("data-theme", m);
    document.getElementById("theme").textContent = m === "dark" ? "Light theme" : "Dark theme";
    try { localStorage.setItem("fastmip-theme", m); } catch (e) { /* ignore */ }
    draw(false);
  }

  function buildControls() {
    const host = document.getElementById("controls");
    spec.controls.forEach(c => {
      const wrap = document.createElement("div"); wrap.className = "control";
      const name = document.createElement("span"); name.textContent = c.label; wrap.appendChild(name);
      if (c.options.length <= 4) {
        const seg = document.createElement("div"); seg.className = "seg"; seg.setAttribute("role", "group"); seg.setAttribute("aria-label", c.label);
        c.options.forEach(([value, label]) => {
          const b = document.createElement("button"); b.type = "button"; b.textContent = label;
          b.setAttribute("aria-pressed", String(value === state[c.id]));
          b.addEventListener("click", () => {
            state[c.id] = value;
            seg.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
            draw(true);
          });
          seg.appendChild(b);
        });
        wrap.appendChild(seg);
      } else {
        const sel = document.createElement("select"); sel.id = "control-" + c.id;
        c.options.forEach(([value, label]) => { const o = document.createElement("option"); o.value = value; o.textContent = label; sel.appendChild(o); });
        sel.value = state[c.id];
        sel.addEventListener("change", () => { state[c.id] = sel.value; draw(true); });
        wrap.appendChild(sel);
      }
      host.appendChild(wrap);
    });
  }

  function save(format) {
    const name = [spec.slug].concat(spec.controls.map(c => state[c.id]), [mode]).join("__").replace(/[^A-Za-z0-9_.-]+/g, "-");
    Plotly.downloadImage(plot, { format: format, width: W, height: H, scale: spec.scale, filename: name });
  }

  // last five figures viewed, (browser storage is shared only when pages come from one address)
  function recent() {
    const here = location.pathname.split("/").pop();
    let list = [];
    try { list = JSON.parse(localStorage.getItem("fastmip-recent") || "[]"); } catch (e) { /* ignore */ }
    list = [{ href: here, title: document.title }].concat(list.filter(r => r && r.href !== here)).slice(0, 5);
    try { localStorage.setItem("fastmip-recent", JSON.stringify(list)); } catch (e) { /* ignore */ }
    const sel = document.getElementById("recent"), others = list.slice(1);
    if (embed || !sel || !others.length) return;
    const head = document.createElement("option"); head.textContent = "Recently viewed"; head.value = ""; sel.appendChild(head);
    others.forEach(r => { const o = document.createElement("option"); o.value = r.href; o.textContent = r.title.length > 64 ? r.title.slice(0, 62) + "\u2026" : r.title; sel.appendChild(o); });
    sel.hidden = false;
    sel.addEventListener("change", () => { if (sel.value) location.href = sel.value; });
  }

  buildControls();
  recent();
  document.getElementById("theme").addEventListener("click", () => setTheme(mode === "dark" ? "light" : "dark"));
  // Back: the previous page as it was left; the figure list if this page was opened directly.
  // Not in embed mode: history.back() inside a frame would move the map page's history.
  if (!embed) document.getElementById("back").addEventListener("click", () => {
    if (history.length > 1) history.back(); else location.href = "index.html";
  });
  // keys that the map's lightbox handles; a message, not DOM access, so that it also works over file://
  if (embed && window.parent !== window) document.addEventListener("keydown", e => {
    const tag = e.target && e.target.tagName;
    if (e.altKey || e.ctrlKey || e.metaKey || tag === "SELECT" || tag === "INPUT" || tag === "TEXTAREA") return;
    if (e.key === "Escape" || e.key === "ArrowLeft" || e.key === "ArrowRight") window.parent.postMessage({ type: "fastmip-key", key: e.key }, "*");
  });
  document.getElementById("png").addEventListener("click", () => save("png"));
  document.getElementById("svg").addEventListener("click", () => save("svg"));
  window.addEventListener("resize", fit);
  setTheme(mode); fit();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => draw(false));
})();
