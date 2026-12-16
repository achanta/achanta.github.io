/* Interference explorer for "Associative Memory in Machines".
 *
 * A store holds M memories with random unit keys in d_k dimensions. We query
 * it with one stored key. Every other memory i contributes its value with
 * weight g(s_i) relative to the target's weight g(1) = 1, where s_i is the
 * cosine between its key and the query. The interference-to-signal ratio is
 * the RMS over random values, sqrt(sum_i g(s_i)^2).
 */
(function () {
  "use strict";
  var root = document.currentScript && document.currentScript.previousElementSibling;
  if (!root) return;

  var RED = "#d62728", GREY = "#8c8c8c", BLUE = "#1f77b4", GREEN = "#2ca02c";
  var MAX_LOG2 = 21;
  var RULES = [
    { id: "linear", label: "linear", note: "outer product" },
    { id: "relu", label: "ReLU", note: "MLP" },
    { id: "relu2", label: "ReLU\u00b2", note: "GLU MLP" },
    { id: "relu3", label: "ReLU\u00b3", note: "" },
    { id: "softmax", label: "softmax", note: "attention" }
  ];
  var state = { rule: "linear", log2M: 5, d: 64, beta: 8, seed: 1 };

  function weightFn() {
    var b = state.beta;
    switch (state.rule) {
      case "linear": return function (s) { return s; };
      case "relu": return function (s) { return s > 0 ? s : 0; };
      case "relu2": return function (s) { return s > 0 ? s * s : 0; };
      case "relu3": return function (s) { return s > 0 ? s * s * s : 0; };
      default: return function (s) { return Math.exp(b * (s - 1)); };
    }
  }

  // ---------------------------------------------------------------- random
  function mulberry32(a) {
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function normalFrom(rnd) {
    var spare = null;
    return function () {
      if (spare !== null) { var s = spare; spare = null; return s; }
      var u = 1 - rnd(), v = rnd(), r = Math.sqrt(-2 * Math.log(u));
      spare = r * Math.sin(2 * Math.PI * v);
      return r * Math.cos(2 * Math.PI * v);
    };
  }
  function gammaSample(a, rnd, nrm) { // Marsaglia-Tsang, a >= 1
    var d = a - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) {
      var x, v;
      do { x = nrm(); v = 1 + c * x; } while (v <= 0);
      v = v * v * v;
      var u = rnd();
      if (u < 1 - 0.0331 * x * x * x * x) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }

  // Cosines between the query and random unit keys: s = 2 Beta(a, a) - 1, a = (d - 1) / 2.
  var simPools = {}, anglePool = null;
  function makePool(seed) {
    var rnd = mulberry32(seed);
    return { rnd: rnd, nrm: normalFrom(rnd), n: 0, a: new Float32Array(0) };
  }
  function grow(pool, n, width) {
    if (pool.a.length >= n * width) return;
    var cap = 1024;
    while (cap < n) cap *= 2;
    var a = new Float32Array(cap * width);
    a.set(pool.a.subarray(0, pool.n * width));
    pool.a = a;
  }
  function sims(n) {
    var key = state.d + ":" + state.seed;
    var p = simPools[key] || (simPools[key] = makePool(state.seed * 7919 + state.d));
    if (p.n < n) {
      grow(p, n, 1);
      var a = (state.d - 1) / 2;
      for (var i = p.n; i < n; i++) {
        var x = gammaSample(a, p.rnd, p.nrm), y = gammaSample(a, p.rnd, p.nrm);
        p.a[i] = 2 * x / (x + y) - 1;
      }
      p.n = n;
    }
    return p.a;
  }
  function angles(n) {
    if (!anglePool || anglePool.seed !== state.seed) {
      anglePool = makePool(state.seed * 104729 + 3);
      anglePool.seed = state.seed;
    }
    var p = anglePool;
    if (p.n < n) {
      grow(p, n, 2);
      for (var i = p.n; i < n; i++) {
        var t = 2 * Math.PI * p.rnd();
        p.a[2 * i] = Math.cos(t);
        p.a[2 * i + 1] = Math.sin(t);
      }
      p.n = n;
    }
    return p.a;
  }

  // M at which the RMS interference equals the signal: 1 + 1 / E[g(s)^2].
  var capCache = {};
  function capacity() {
    var key = state.rule + ":" + state.d + ":" + state.beta;
    if (capCache[key]) return capCache[key];
    var g = weightFn(), N = 40001, num = 0, den = 0, e = (state.d - 3) / 2;
    for (var i = 1; i < N - 1; i++) {
      var s = -1 + 2 * i / (N - 1), w = Math.exp(e * Math.log(1 - s * s)), v = g(s);
      num += w * v * v;
      den += w;
    }
    return (capCache[key] = 1 + den / num);
  }

  // ------------------------------------------------------------------- UI
  if (!document.getElementById("mw-style")) {
    var st = document.createElement("style");
    st.id = "mw-style";
    st.textContent =
      ".mw{border:1px solid #ddd;border-radius:6px;padding:12px 14px;background:#fcfcfc;font-size:0.9em;line-height:1.4}" +
      ".mw-row{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center;margin-bottom:10px}" +
      ".mw-seg button{border:1px solid #bbb;background:#fff;padding:3px 9px;margin:0 -1px 0 0;cursor:pointer;font:inherit}" +
      ".mw-seg button:first-child{border-radius:4px 0 0 4px}.mw-seg button:last-child{border-radius:0 4px 4px 0}" +
      ".mw-seg button.on{background:" + BLUE + ";border-color:" + BLUE + ";color:#fff}" +
      ".mw label{white-space:nowrap}.mw input[type=range]{vertical-align:middle;width:170px}" +
      ".mw-plots{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start}" +
      ".mw-bars{flex:1 1 340px;min-width:280px}.mw-walk{flex:0 0 230px}" +
      ".mw canvas{display:block;width:100%;background:#fff;border:1px solid #eee;border-radius:4px}" +
      ".mw-cap{font-size:0.85em;color:#666;margin:3px 0 0}" +
      ".mw-out{margin-top:10px}.mw-ok{color:" + GREEN + ";font-weight:bold}.mw-fail{color:" + RED + ";font-weight:bold}" +
      ".mw-meter{position:relative;height:12px;background:#f1f1f1;border-radius:3px;margin-top:5px;overflow:hidden}" +
      ".mw-meter div{position:absolute;top:0;height:12px}";
    document.head.appendChild(st);
  }

  root.className = "mw";
  root.innerHTML =
    '<div class="mw-row"><span>read rule</span><span class="mw-seg"></span>' +
    '<button type="button" class="mw-new" style="font:inherit;padding:3px 9px;cursor:pointer">new random draw</button></div>' +
    '<div class="mw-row">' +
    '<label>stored memories <i>M</i> = <b class="mw-mval"></b> <input class="mw-m" type="range" min="0" max="' +
    MAX_LOG2 + '" step="0.05"></label>' +
    '<label>key dimension <i>d<sub>k</sub></i> <select class="mw-d"><option>16</option><option selected>64</option>' +
    '<option>256</option></select></label>' +
    '<label class="mw-blab">sharpness <i>\u03b2</i> = <b class="mw-bval"></b> <input class="mw-b" type="range" min="0.5" ' +
    'max="16" step="0.5"></label></div>' +
    '<div class="mw-plots"><div class="mw-bars"><canvas class="mw-c1" data-h="190"></canvas>' +
    '<p class="mw-cap">Each bar is one stored memory\u2019s weight in this recall, relative to the target (red, weight 1).</p></div>' +
    '<div class="mw-walk"><canvas class="mw-c2" data-h="230"></canvas>' +
    '<p class="mw-cap">The recall in 2-D: target value (red), the other weighted values head to tail (grey), result (blue).</p></div></div>' +
    '<div class="mw-out"><span class="mw-txt"></span><div class="mw-meter"><div class="mw-sig"></div><div class="mw-int"></div></div></div>';

  var q = function (c) { return root.querySelector(c); };
  var seg = q(".mw-seg"), mIn = q(".mw-m"), dIn = q(".mw-d"), bIn = q(".mw-b");
  RULES.forEach(function (r) {
    var b = document.createElement("button");
    b.type = "button";
    b.textContent = r.label;
    b.title = r.note;
    b.dataset.id = r.id;
    b.addEventListener("click", function () { state.rule = r.id; schedule(); });
    seg.appendChild(b);
  });
  mIn.value = state.log2M;
  bIn.value = state.beta;
  mIn.addEventListener("input", function () { state.log2M = +mIn.value; schedule(); });
  dIn.addEventListener("change", function () { state.d = +dIn.value; schedule(); });
  bIn.addEventListener("input", function () { state.beta = +bIn.value; schedule(); });
  q(".mw-new").addEventListener("click", function () { state.seed += 1; schedule(); });
  window.addEventListener("resize", schedule);

  function currentM() { return Math.max(1, Math.round(Math.pow(2, state.log2M))); }

  function setupCanvas(cv) {
    // The backing-store size is rescaled below, so the CSS height must come from data-h, not cv.height.
    var dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = +cv.dataset.h;
    cv.style.height = h + "px";
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    var ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx: ctx, w: w, h: h };
  }

  function drawBars(w) {
    var c = setupCanvas(q(".mw-c1")), ctx = c.ctx;
    var L = 34, R = 8, T = 10, B = 20, pw = c.w - L - R, ph = c.h - T - B, lo = -0.45, hi = 1.05;
    var Y = function (v) { return T + (hi - Math.max(lo, Math.min(hi, v))) / (hi - lo) * ph; };
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#666";
    ctx.strokeStyle = "#e4e4e4";
    ctx.lineWidth = 1;
    [1, 0.5, 0, -0.25].forEach(function (v) {
      ctx.beginPath(); ctx.moveTo(L, Y(v) + 0.5); ctx.lineTo(L + pw, Y(v) + 0.5); ctx.stroke();
      ctx.fillText(String(v), 4, Y(v) + 4);
    });
    var n = w.length + 1;
    ctx.fillText("memory 1 \u2026 " + n.toLocaleString(), L, c.h - 5);
    var val = function (i) { return i === 0 ? 1 : w[i - 1]; };
    if (n <= pw / 3) {
      var bw = pw / n;
      for (var i = 0; i < n; i++) {
        var v = val(i), y0 = Y(0), y1 = Y(v);
        ctx.fillStyle = i === 0 ? RED : GREY;
        ctx.fillRect(L + i * bw + 0.1 * bw, Math.min(y0, y1), Math.max(1, 0.8 * bw), Math.max(1, Math.abs(y1 - y0)));
      }
    } else {
      var cols = Math.floor(pw / 2);
      ctx.fillStyle = GREY;
      for (var col = 0; col < cols; col++) {
        var a = Math.max(1, Math.floor(col * n / cols)), b = Math.floor((col + 1) * n / cols);
        var mn = 0, mx = 0;
        for (var j = a; j < b; j++) { var x = w[j - 1]; if (x < mn) mn = x; if (x > mx) mx = x; }
        ctx.fillRect(L + 2 * col, Y(mx), 1.6, Math.max(1, Y(mn) - Y(mx)));
      }
      ctx.fillStyle = RED;
      ctx.fillRect(L, Y(1), 3, Y(0) - Y(1));
    }
  }

  function drawWalk(w) {
    var c = setupCanvas(q(".mw-c2")), ctx = c.ctx, n = w.length, A = angles(n);
    var step = Math.max(1, Math.ceil(n / 4000)), px = [0, 1], py = [0, 0], x = 1, y = 0;
    for (var i = 0; i < n; i++) {
      x += w[i] * A[2 * i];
      y += w[i] * A[2 * i + 1];
      if ((i + 1) % step === 0 || i === n - 1) { px.push(x); py.push(y); }
    }
    var x0 = Math.min.apply(null, px), x1 = Math.max.apply(null, px);
    var y0 = Math.min.apply(null, py), y1 = Math.max.apply(null, py);
    var span = Math.max(x1 - x0, y1 - y0, 1.2), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    var S = Math.min(c.w, c.h), k = (S - 24) / span;
    var X = function (u) { return c.w / 2 + (u - cx) * k; }, Yp = function (v) { return c.h / 2 - (v - cy) * k; };
    ctx.strokeStyle = "rgba(140,140,140,0.75)";
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    ctx.moveTo(X(px[1]), Yp(py[1]));
    for (var j = 2; j < px.length; j++) ctx.lineTo(X(px[j]), Yp(py[j]));
    ctx.stroke();
    arrow(ctx, X(0), Yp(0), X(1), Yp(0), RED, 3);
    arrow(ctx, X(0), Yp(0), X(x), Yp(y), BLUE, 2);
  }

  function arrow(ctx, xa, ya, xb, yb, col, lw) {
    var ang = Math.atan2(yb - ya, xb - xa), h = 4 + 2 * lw;
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = lw;
    ctx.beginPath(); ctx.moveTo(xa, ya); ctx.lineTo(xb, yb); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(xb, yb);
    ctx.lineTo(xb - h * Math.cos(ang - 0.45), yb - h * Math.sin(ang - 0.45));
    ctx.lineTo(xb - h * Math.cos(ang + 0.45), yb - h * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();
  }

  function render() {
    pending = false;
    var M = currentM(), n = M - 1, s = sims(n), g = weightFn(), w = new Float32Array(n), sum2 = 0;
    for (var i = 0; i < n; i++) { var v = g(s[i]); w[i] = v; sum2 += v * v; }
    var isr = Math.sqrt(sum2), cap = capacity();
    seg.querySelectorAll("button").forEach(function (b) { b.classList.toggle("on", b.dataset.id === state.rule); });
    q(".mw-mval").textContent = M.toLocaleString();
    q(".mw-bval").textContent = state.beta;
    bIn.disabled = state.rule !== "softmax";
    q(".mw-blab").style.opacity = state.rule === "softmax" ? 1 : 0.4;
    drawBars(w);
    drawWalk(w);
    var ok = isr < 1;
    q(".mw-txt").innerHTML = "interference / signal = <b>" + isr.toFixed(isr < 0.1 ? 3 : 2) + "</b> \u2192 " +
      '<span class="' + (ok ? "mw-ok" : "mw-fail") + '">' + (ok ? "recall works" : "recall fails") + "</span>" +
      ' &nbsp;<span style="color:#666">(this rule reaches 1 at about <i>M</i> = ' +
      (cap > 1e7 ? cap.toExponential(1) : Math.round(cap).toLocaleString()) + ")</span>";
    var full = q(".mw-meter").clientWidth, unit = full / 3;
    var sig = q(".mw-sig"), itf = q(".mw-int");
    sig.style.cssText = "left:0;width:" + unit + "px;background:" + RED;
    itf.style.cssText = "left:" + unit + "px;width:" + Math.min(full - unit, isr * unit) + "px;background:" + GREY;
  }

  var pending = false;
  function schedule() {
    if (!pending) { pending = true; window.requestAnimationFrame(render); }
  }
  schedule();
})();
