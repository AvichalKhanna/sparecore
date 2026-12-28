/* SpareCore site motion: hero sphere, scroll story, speed replay, tilt, magnetic buttons, reveals. */
(function () {
  "use strict";
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches || /[?&]still\b/.test(location.search);
  if (/[?&]still\b/.test(location.search)) document.documentElement.classList.add("still");
  var COLORS = ["#0f5c8c", "#1f7a52", "#5cc493"];   // graphics card, RAM, SSD
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var clamp = function (v, a, b) { return Math.max(a, Math.min(b, v)); };

  /* ---------------- nav + progress ---------------- */
  var nav = $("#nav"), bar = $("#progress");
  function onScroll() {
    var y = window.scrollY, h = document.documentElement.scrollHeight - innerHeight;
    nav.classList.toggle("scrolled", y > 10);
    bar.style.transform = "scaleX(" + (h > 0 ? y / h : 0) + ")";
    words();
  }
  addEventListener("scroll", onScroll, { passive: true });

  /* ---------------- reveal on scroll (staggered) ---------------- */
  var groups = new Map();
  $$(".reveal").forEach(function (el) {
    var p = el.parentElement, i = groups.get(p) || 0;
    groups.set(p, i + 1);
    el.style.setProperty("--d", Math.min(i, 6) * 0.08 + "s");
  });
  if ("IntersectionObserver" in window && !reduce) {
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.08 });
    $$(".reveal").forEach(function (el) { io.observe(el); });
  } else {
    $$(".reveal").forEach(function (el) { el.classList.add("in"); });
  }

  /* ---------------- statement: words light up as you scroll ---------------- */
  var bigText = $(".reveal-words"), wordEls = [];
  if (bigText) {
    (function split(node) {
      Array.prototype.slice.call(node.childNodes).forEach(function (n) {
        if (n.nodeType === 3) {
          var frag = document.createDocumentFragment();
          n.textContent.split(/(\s+)/).forEach(function (t) {
            if (!t) return;
            if (/^\s+$/.test(t)) { frag.appendChild(document.createTextNode(t)); return; }
            var s = document.createElement("span"); s.className = "w"; s.textContent = t; frag.appendChild(s); wordEls.push(s);
          });
          node.replaceChild(frag, n);
        } else if (n.nodeType === 1) split(n);
      });
    })(bigText);
  }
  function words() {
    if (!wordEls.length) return;
    var r = bigText.getBoundingClientRect();
    var p = clamp((innerHeight * 0.85 - r.top) / (r.height + innerHeight * 0.35), 0, 1);
    var n = Math.round(p * wordEls.length);
    for (var i = 0; i < wordEls.length; i++) wordEls[i].classList.toggle("on", i < n);
  }

  /* ---------------- hero sphere ---------------- */
  (function sphere() {
    var cv = $("#sphere");
    if (!cv) return;
    var ctx = cv.getContext("2d");
    var W = 0, H = 0, dpr = 1, pts = [], pulses = [];
    var rotX = -0.35, rotY = 0, velY = reduce ? 0 : 0.0018, velX = 0;
    var tiltX = 0, tiltY = 0, tgtTiltX = 0, tgtTiltY = 0;
    var mouse = { x: -9999, y: -9999, down: false, lx: 0, ly: 0 };
    var running = true, visible = true;

    function build() {
      var n = innerWidth < 700 ? 520 : 980;
      pts = [];
      var ga = Math.PI * (3 - Math.sqrt(5));
      for (var i = 0; i < n; i++) {
        var y = 1 - (i / (n - 1)) * 2, r = Math.sqrt(1 - y * y), th = ga * i;
        var x = Math.cos(th) * r, z = Math.sin(th) * r;
        // where this piece is kept, by longitude: shares of a 12.6 GB model on the tested laptop
        var lon = (Math.atan2(z, x) + Math.PI) / (2 * Math.PI);
        var seg = lon < 0.19 ? 0 : lon < 0.33 ? 1 : 2;
        pts.push({ x: x, y: y, z: z, seg: seg, tw: Math.random() * Math.PI * 2 });
      }
    }
    function resize() {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      W = cv.clientWidth; H = cv.clientHeight;
      cv.width = W * dpr; cv.height = H * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    function geom() {
      var wide = W > 900;
      return { cx: wide ? W * 0.72 : W * 0.5, cy: wide ? H * 0.52 : H * 0.66, R: wide ? Math.min(W * 0.22, H * 0.37) : Math.min(W * 0.46, H * 0.3), alpha: wide ? 1 : 0.4 };
    }
    function rot(p, cx, sx, cy, sy) {
      // rotate around Y then X
      var x = p.x * cy + p.z * sy, z = -p.x * sy + p.z * cy;
      var y = p.y * cx - z * sx; z = p.y * sx + z * cx;
      return { x: x, y: y, z: z };
    }
    function addPulse() {
      var a = pts[(Math.random() * pts.length) | 0], b = pts[(Math.random() * pts.length) | 0];
      if (a.seg !== 2 || b.seg === 2) return;
      pulses.push({ a: a, b: b, t: 0, sp: 0.006 + Math.random() * 0.006, c: COLORS[a.seg] });
    }
    function slerp(a, b, t) {
      var d = clamp(a.x * b.x + a.y * b.y + a.z * b.z, -1, 1), om = Math.acos(d), so = Math.sin(om);
      if (so < 1e-4) return { x: a.x, y: a.y, z: a.z };
      var k1 = Math.sin((1 - t) * om) / so, k2 = Math.sin(t * om) / so, lift = 1 + Math.sin(Math.PI * t) * 0.18;
      return { x: (a.x * k1 + b.x * k2) * lift, y: (a.y * k1 + b.y * k2) * lift, z: (a.z * k1 + b.z * k2) * lift };
    }
    var t0 = performance.now();
    function frame(now) {
      if (!running) return;
      var dt = Math.min(48, now - t0); t0 = now;
      var g = geom();
      // motion: drag spins, hover tilts, inertia settles back to a slow drift
      if (!mouse.down) { velY += ((reduce ? 0 : 0.0018) - velY) * 0.02; velX *= 0.95; }
      rotY += velY * dt * 0.06 * 16 / 16; rotX += velX;
      rotX = clamp(rotX, -1.1, 1.1);
      tiltX += (tgtTiltX - tiltX) * 0.06; tiltY += (tgtTiltY - tiltY) * 0.06;
      var ax = rotX + tiltX, ay = rotY + tiltY;
      var cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay);
      ctx.clearRect(0, 0, W, H);
      var proj = [];
      for (var i = 0; i < pts.length; i++) {
        var p = pts[i], r = rot(p, cx, sx, cy, sy), persp = 2.6 / (2.6 - r.z);
        proj.push({ sx: g.cx + r.x * g.R * persp, sy: g.cy + r.y * g.R * persp, z: r.z, seg: p.seg, tw: p.tw });
      }
      proj.sort(function (a, b) { return a.z - b.z; });
      var time = now * 0.001;
      for (var j = 0; j < proj.length; j++) {
        var q = proj[j], depth = (q.z + 1) / 2;
        var dx = q.sx - mouse.x, dy = q.sy - mouse.y, near = Math.max(0, 1 - Math.sqrt(dx * dx + dy * dy) / 130);
        var size = (0.7 + depth * 2.0) * (1 + near * 1.6) * (1 + 0.12 * Math.sin(time * 1.6 + q.tw));
        ctx.globalAlpha = g.alpha * (0.12 + depth * 0.78 + near * 0.3);
        ctx.fillStyle = COLORS[q.seg];
        ctx.beginPath(); ctx.arc(q.sx, q.sy, size, 0, Math.PI * 2); ctx.fill();
      }
      // pulses: pieces read from the SSD into RAM and the graphics card
      if (!reduce && Math.random() < 0.2 && pulses.length < 14) addPulse();
      for (var k = pulses.length - 1; k >= 0; k--) {
        var pu = pulses[k]; pu.t += pu.sp * dt / 16;
        if (pu.t >= 1) { pulses.splice(k, 1); continue; }
        ctx.strokeStyle = pu.c; ctx.lineWidth = 1.6; ctx.lineCap = "round";
        ctx.beginPath();
        for (var s = 0; s <= 12; s++) {
          var tt = Math.max(0, pu.t - 0.22 + s * 0.22 / 12), m = slerp(pu.a, pu.b, tt), rr = rot(m, cx, sx, cy, sy), pp = 2.6 / (2.6 - rr.z);
          var X = g.cx + rr.x * g.R * pp, Y = g.cy + rr.y * g.R * pp;
          ctx.globalAlpha = g.alpha * (s / 12) * 0.9 * ((rr.z + 1.2) / 2.2);
          if (s === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y);
        }
        ctx.stroke();
        var head = slerp(pu.a, pu.b, pu.t), hr = rot(head, cx, sx, cy, sy), hp = 2.6 / (2.6 - hr.z);
        ctx.globalAlpha = g.alpha * ((hr.z + 1.2) / 2.2);
        ctx.fillStyle = pu.c;
        ctx.beginPath(); ctx.arc(g.cx + hr.x * g.R * hp, g.cy + hr.y * g.R * hp, 2.6, 0, Math.PI * 2); ctx.fill();
      }
      ctx.globalAlpha = 1;
      if (!reduce && visible) requestAnimationFrame(frame);
    }
    function start() { if (!running) { running = true; t0 = performance.now(); requestAnimationFrame(frame); } }
    build(); resize();
    addEventListener("resize", function () { resize(); if (reduce) frame(performance.now()); });
    var hero = cv.parentElement;
    hero.addEventListener("pointermove", function (e) {
      var r = cv.getBoundingClientRect();
      mouse.x = e.clientX - r.left; mouse.y = e.clientY - r.top;
      tgtTiltY = (mouse.x / W - 0.5) * 0.7; tgtTiltX = (mouse.y / H - 0.5) * -0.5;
      if (mouse.down) { velY = (e.clientX - mouse.lx) * 0.0009; velX = (e.clientY - mouse.ly) * 0.004; mouse.lx = e.clientX; mouse.ly = e.clientY; }
    });
    hero.addEventListener("pointerleave", function () { mouse.x = mouse.y = -9999; tgtTiltX = tgtTiltY = 0; mouse.down = false; });
    cv.addEventListener("pointerdown", function (e) { mouse.down = true; mouse.lx = e.clientX; mouse.ly = e.clientY; });
    addEventListener("pointerup", function () { mouse.down = false; });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) {
        visible = es[0].isIntersecting;
        if (visible && !reduce) { running = false; start(); }
      }).observe(hero);
    }
    document.addEventListener("visibilitychange", function () { if (document.hidden) running = false; else start(); });
    running = false; start();
    if (reduce) frame(performance.now());
  })();

  /* ---------------- story: sticky scenes ---------------- */
  (function story() {
    var steps = $$(".step"), scenes = $$(".scene");
    if (!steps.length) return;
    var blocks = $(".v-model-blocks");
    for (var i = 0; i < 48; i++) { var b = document.createElement("i"); b.style.transitionDelay = (i * 0.018) + "s"; blocks.appendChild(b); }
    var sbar = $("#story-bar"), share = [9, 6, 33], cols = [COLORS[0], COLORS[1], COLORS[2]];
    for (var j = 0; j < 48; j++) { var c = document.createElement("i"); sbar.appendChild(c); }
    var timers = [];
    function clearTimers() { timers.forEach(clearTimeout); timers = []; }
    function type(el, text, speed, done) {
      el.textContent = "";
      if (reduce) { el.textContent = text; if (done) done(); return; }
      var k = 0;
      (function tick() {
        el.textContent = text.slice(0, ++k);
        if (k < text.length) timers.push(setTimeout(tick, speed + Math.random() * speed * 0.6)); else if (done) done();
      })();
    }
    var current = -1;
    function show(n) {
      if (n === current) return;
      current = n; clearTimers();
      steps.forEach(function (s, i) { s.classList.toggle("active", i === n); });
      scenes.forEach(function (s, i) { s.classList.toggle("on", i === n); });
      var cells = $$("i", sbar);
      cells.forEach(function (c) { c.style.background = ""; });
      if (n === 1) {
        var idx = 0;
        share.forEach(function (cnt, li) {
          for (var q = 0; q < cnt; q++, idx++) {
            (function (cell, col, d) { timers.push(setTimeout(function () { cell.style.background = col; }, reduce ? 0 : d)); })(cells[idx], cols[li], 200 + idx * 22);
          }
        });
      }
      if (n === 3) {
        type($("#chat-out"), "Attention lets every new word look back at all earlier ones and weigh which matter most. The keys and values it computes along the way are kept, so the model rereads its notes instead of the whole text.", 18);
      }
    }
    function pick() {
      var mid = innerHeight * 0.5, best = 0, bestD = Infinity;
      steps.forEach(function (s, i) {
        var r = s.getBoundingClientRect(), d = Math.abs(r.top + r.height / 2 - mid);
        if (d < bestD) { bestD = d; best = i; }
      });
      show(best);
    }
    addEventListener("scroll", pick, { passive: true });
    pick();
  })();

  /* ---------------- speed replay: three engines at their measured speeds ---------------- */
  (function race() {
    var lanes = $$(".lane"), again = $("#race-again"), N = 128, raf = 0, played = false;
    if (!lanes.length) return;
    var text = ("A lighthouse keeper once told me that the sea never repeats itself. Every night he climbed the stairs, trimmed the lamp and wrote one line in a book: the wind, the height of the waves, the ships that passed. " +
      "After forty years the book had grown into a shelf of books, and no two lines were the same. When the lamp was finally replaced by a machine, he kept climbing the stairs. " +
      "The machine could turn the light, he said, but it could not notice anything. So he went on noticing, one line a night, until the shelf was full. Then he built another shelf, a little higher than the first, and sharpened his pencil. " +
      "The next morning a boy from the village knocked on the door and asked to read them all").split(" ").slice(0, N);
    function draw(el, n, secs) {
      var done = n >= N;
      $(".out span", el).textContent = text.slice(0, n).join(" ");
      $(".track i", el).style.transform = "scaleX(" + n / N + ")";
      $(".count", el).textContent = done ? "Done in " + (N / +el.dataset.rate).toFixed(0) + " seconds" : n + " of " + N + " tokens · " + secs.toFixed(0) + " s";
      el.classList.toggle("done", done);
    }
    function play() {
      cancelAnimationFrame(raf); played = true;
      if (reduce) { lanes.forEach(function (el) { draw(el, N, 0); }); return; }
      var t0 = performance.now();
      (function tick() {
        var secs = (performance.now() - t0) / 1000, busy = false;
        lanes.forEach(function (el) { var n = Math.min(N, Math.floor(secs * el.dataset.rate)); draw(el, n, secs); if (n < N) busy = true; });
        if (busy) raf = requestAnimationFrame(tick);
      })();
    }
    lanes.forEach(function (el) { draw(el, 0, 0); });
    again.addEventListener("click", play);
    if (reduce || !("IntersectionObserver" in window)) { play(); again.hidden = reduce; return; }
    new IntersectionObserver(function (es) { if (es[0].isIntersecting && !played) play(); }, { threshold: 0.35 }).observe($("#lanes"));
  })();

  /* ---------------- copy buttons ---------------- */
  $$(".copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var code = $("code", b.parentElement);
      function say(t) { b.textContent = t; setTimeout(function () { b.textContent = "Copy"; }, 2000); }
      function pick() { getSelection().selectAllChildren(code); say("Ctrl+C"); }
      if (navigator.clipboard) navigator.clipboard.writeText(code.textContent).then(function () { say("Copied"); }, pick); else pick();
    });
  });

  /* ---------------- tilt cards ---------------- */
  if (!reduce && matchMedia("(hover: hover)").matches) {
    $$(".tilt").forEach(function (el) {
      el.addEventListener("pointermove", function (e) {
        var r = el.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
        el.style.transform = "rotateX(" + ((0.5 - y) * 7) + "deg) rotateY(" + ((x - 0.5) * 9) + "deg) translateZ(0)";
        el.style.setProperty("--mx", x * 100 + "%"); el.style.setProperty("--my", y * 100 + "%");
      });
      el.addEventListener("pointerleave", function () { el.style.transform = ""; });
    });

    /* magnetic buttons */
    $$(".magnetic").forEach(function (el) {
      var inner = el.firstElementChild;
      el.addEventListener("pointermove", function (e) {
        var r = el.getBoundingClientRect(), x = e.clientX - r.left - r.width / 2, y = e.clientY - r.top - r.height / 2;
        el.style.transform = "translate(" + x * 0.18 + "px," + y * 0.28 + "px)";
        if (inner) inner.style.transform = "translate(" + x * 0.08 + "px," + y * 0.1 + "px)";
      });
      el.addEventListener("pointerleave", function () { el.style.transform = ""; if (inner) inner.style.transform = ""; });
    });
  }

  /* FAQ: smooth open/close */
  $$(".faq details").forEach(function (d) {
    var s = $("summary", d), body = $("div", d);
    s.addEventListener("click", function (e) {
      if (reduce || !body.animate) return;
      e.preventDefault();
      if (d.open) {
        var h = body.offsetHeight;
        body.animate([{ height: h + "px", opacity: 1 }, { height: "0px", opacity: 0 }], { duration: 320, easing: "cubic-bezier(.2,.8,.2,1)" }).onfinish = function () { d.open = false; };
      } else {
        d.open = true;
        var h2 = body.offsetHeight;
        body.animate([{ height: "0px", opacity: 0 }, { height: h2 + "px", opacity: 1 }], { duration: 420, easing: "cubic-bezier(.16,1,.3,1)" });
      }
    });
  });

  // touch screens: the hint says drag, not mouse
  var hint = $(".hero-hint");
  if (hint && matchMedia("(hover: none)").matches) hint.firstChild.textContent = "Drag the sphere. Every point is a piece of the model: ";

  onScroll();
  // screenshots of one section (development only): ?still&go=demo hides what comes before it
  var go = /[?&]go=([a-z]+)/.exec(location.search), target = go && document.getElementById(go[1]);
  if (target) {
    var sec = target.closest("section") || target, prev = sec.previousElementSibling;
    while (prev) { prev.style.display = "none"; prev = prev.previousElementSibling; }
    $$(".reveal").forEach(function (el) { el.classList.add("in"); });
    dispatchEvent(new Event("scroll"));
  }
})();
