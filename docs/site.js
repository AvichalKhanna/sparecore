/* SpareCore site: live stars, download and copy, the speed replay, the globe. */
(function () {
  "use strict";
  var REPO = "AvichalKhanna/sparecore";
  var still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  var all = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var one = function (s, r) { return (r || document).querySelector(s); };

  var nav = one("#nav");
  function onScroll() { nav.classList.toggle("on", scrollY > 8); }
  addEventListener("scroll", onScroll, { passive: true }); onScroll();

  /* light and dark: the system's, until the visitor picks one */
  var root = document.documentElement, onTheme = [];
  function theme(t) {
    root.dataset.theme = t; one('meta[name="theme-color"]').content = t === "dark" ? "#0e0f11" : "#ffffff";
    onTheme.forEach(function (f) { f(); });
  }
  theme(root.dataset.theme || "light");
  one("#theme").addEventListener("click", function () { var t = root.dataset.theme === "dark" ? "light" : "dark"; try { localStorage.setItem("theme", t); } catch (e) {} theme(t); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function (e) { var kept = null; try { kept = localStorage.getItem("theme"); } catch (x) {} if (!kept) theme(e.matches ? "dark" : "light"); });

  /* stars: from GitHub, remembered for ten minutes. Nothing is shown until there is a number to show. */
  function showStars(n) {
    all(".js-stars").forEach(function (b) { b.textContent = n >= 1000 ? (n / 1000).toFixed(1).replace(".0", "") + "k" : n; b.hidden = false; });
  }
  (function () {
    var kept = null;
    try { kept = JSON.parse(localStorage.getItem("stars")); } catch (e) {}
    if (kept) showStars(kept.n);
    if (kept && Date.now() - kept.at < 6e5) return;
    fetch("https://api.github.com/repos/" + REPO).then(function (r) { return r.ok ? r.json() : Promise.reject(); }).then(function (d) {
      showStars(d.stargazers_count);
      try { localStorage.setItem("stars", JSON.stringify({ n: d.stargazers_count, at: Date.now() })); } catch (e) {}
    }).catch(function () {});
  })();

  /* after a download or a copy: what to do next, and the request for a star */
  var box = one("#thanks");
  function thanks(title, next, code) {
    one("#thanks-title").textContent = title; one("#thanks-next").textContent = next; one("#thanks-code").textContent = code;
    if (box.showModal && !box.open) box.showModal();
  }
  all(".js-download").forEach(function (a) {
    a.addEventListener("click", function () { if (a.getAttribute("href").charAt(0) === "#") return; thanks("Your download is starting", "Unpack the zip, open a terminal in that folder, and run:", ".\\sparecore"); });
  });
  all(".js-copy").forEach(function (b) {
    var label = b.textContent;
    b.addEventListener("click", function () {
      var code = one("code", b.parentElement), text = b.getAttribute("data-copy") || code.textContent;
      var pick = b.closest("[data-next]");
      var next = pick ? pick.getAttribute("data-next") : "Paste it into PowerShell. It sets itself up and opens the coding agent. Later, open a terminal and run:";
      function done() { b.textContent = "Copied"; setTimeout(function () { b.textContent = label; }, 2000); thanks("Copied", next, "sparecore"); }
      function select() { var c = code || one("code", b.closest(".pick")); getSelection().selectAllChildren(c); b.textContent = "Ctrl+C"; setTimeout(function () { b.textContent = label; }, 3000); }
      if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, select); else select();
    });
  });

  /* Windows, macOS or Linux: every picker shows the same one, the visitor's own to begin with */
  var navget = one("#navget"), ZIP = navget.getAttribute("href");
  function pickOS(os) {
    all(".os [data-os]").forEach(function (t) { t.setAttribute("aria-selected", t.getAttribute("data-os") === os ? "true" : "false"); t.tabIndex = t.getAttribute("data-os") === os ? 0 : -1; });
    all(".pick").forEach(function (p) { p.hidden = p.getAttribute("data-os") !== os; });
    navget.setAttribute("href", os === "win" ? ZIP : "#top");
    navget.textContent = os === "win" ? "Download" : "Install";
  }
  all(".os [data-os]").forEach(function (t) {
    t.addEventListener("click", function () { pickOS(t.getAttribute("data-os")); });
    t.addEventListener("keydown", function (e) {
      var tabs = all("[data-os]", t.parentElement), i = tabs.indexOf(t);
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      var n = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      pickOS(n.getAttribute("data-os")); n.focus(); e.preventDefault();
    });
  });
  (function () {
    var asked = location.search.match(/[?&]os=(win|mac|linux)\b/);
    if (asked) return pickOS(asked[1]);
    var ua = navigator.userAgent, plat = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || "";
    if (/Mac/i.test(plat) && !/iPhone|iPad/.test(ua)) pickOS("mac");
    else if ((/Linux|CrOS|X11/i.test(plat + " " + ua)) && !/Android/i.test(ua)) pickOS("linux");
    else pickOS("win");
  })();
  setTimeout(function () { all(".os").forEach(function (o) { o.classList.add("ready"); }); }, 60);   /* no fade for the first pick */
  all(".js-close").forEach(function (b) { b.addEventListener("click", function () { box.close(); }); });
  box.addEventListener("click", function (e) { if (e.target === box) box.close(); });

  /* menu links and the arrow: stop where no text or box is cut by the bar above or by the bottom of the window */
  (function () {
    var BLOCKS = "main h1, main h2, main h3, main p, .pane, .three > div, .btn, .cmd, .cue, summary";
    function land(to) {
      var bar = nav.offsetHeight, view = innerHeight, head = one("h2", to), blocks = [], start = 0;
      all(BLOCKS).forEach(function (el) {
        var r = el.getBoundingClientRect(), wait = el.closest(".rise:not(.in)");   /* not risen yet: measure where it will be */
        if (!r.height || el.closest("dialog, .nav") || el.matches("details:not([open]) p")) return;
        var y = r.top + scrollY - (wait ? new DOMMatrix(getComputedStyle(wait).transform).m42 : 0);
        blocks.push([y, y + r.height]); if (el === head) start = y;
      });
      var gap = parseFloat(getComputedStyle(to).paddingTop), want = gap;
      if (to.id === "benchmark") want = Math.max(24, (view - bar - (to.offsetHeight - gap)) / 2);   /* in the middle, when it fits */
      function cuts(space) {
        var top = start - space, a = top, b = top - bar + view;   /* just under the bar, and the bottom of the window */
        return blocks.filter(function (k) { return k[0] < a - 1 && k[1] > a + 1 || k[0] < b - 1 && k[1] > b + 1; }).length;
      }
      var best = want, least = cuts(want);
      for (var d = 2; d <= 130 && least; d += 2) [want - d, want + d].forEach(function (s) { if (s < 24 || s > 190) return; var c = cuts(s); if (c < least) { least = c; best = s; } });
      return Math.max(0, Math.round(start - best - bar));
    }
    all('.nav nav a, .cue').forEach(function (a) {
      a.addEventListener("click", function (e) {
        var to = one(a.getAttribute("href")); if (!to) return;
        e.preventDefault(); history.replaceState(null, "", a.getAttribute("href"));
        to.tabIndex = -1; to.focus({ preventScroll: true });
        scrollTo({ top: land(to), behavior: still ? "auto" : "smooth" });
      });
    });
  })();

  /* sections rise gently as they come into view */
  if (!still && "IntersectionObserver" in window) {
    var seen = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); seen.unobserve(e.target); } }); }, { rootMargin: "0px 0px -8% 0px" });
    all("section.mid > *, .end > *").forEach(function (el) { el.classList.add("rise"); seen.observe(el); });
  }

  /* the same example answer, written at each engine's measured speed: 128 tokens, so SpareCore needs 10.6 s */
  (function () {
    var panes = all(".pane"), N = 128, raf = 0, again = 0, text = one(".off", panes[0]).textContent;
    function draw(pane, t) {
      var total = N / pane.dataset.rate, n = Math.floor(text.length * Math.min(1, t / total));
      if (n < text.length) n = Math.max(0, text.lastIndexOf(" ", n));   /* whole words */
      if (pane.shown !== n) { pane.shown = n; one(".on", pane).textContent = text.slice(0, n); }
      one("em", pane).textContent = Math.min(t, total).toFixed(1); pane.classList.toggle("done", t >= total);
      return t < total;
    }
    function play() {
      stop();
      var t0 = performance.now();
      (function tick() { var t = (performance.now() - t0) / 1000, busy = false; panes.forEach(function (p) { if (draw(p, t)) busy = true; }); if (busy) raf = requestAnimationFrame(tick); else { raf = 0; again = setTimeout(play, 3000); } })();
    }
    function stop() { cancelAnimationFrame(raf); clearTimeout(again); raf = again = 0; }
    /* without motion: the moment SpareCore finishes */
    if (still || !("IntersectionObserver" in window)) { panes.forEach(function (p) { draw(p, N / 12.1); }); return; }
    new IntersectionObserver(function (es) { var e = es[es.length - 1]; if (!e.isIntersecting) stop(); else if (e.intersectionRatio >= .4 && !raf && !again) play(); }, { threshold: [0, .4] }).observe(one(".answer"));
  })();

  /* the globe: every point is a piece of the model, coloured by where it is kept */
  (function () {
    var cv = one("#globe"), hero = one("#hero"), ctx = cv.getContext("2d"), COL = [], pts = [], arcs = [], W, H, R, cx, cy;
    var spin = 0, speed = still ? 0 : .00011, tilt = -.32, visible = true, last = 0, mx = -1e4, my = -1e4, raf = 0;
    function size() {
      var d = Math.min(devicePixelRatio || 1, 2); W = cv.clientWidth; H = cv.clientHeight; cv.width = W * d; cv.height = H * d; ctx.setTransform(d, 0, 0, d, 0, 0);
      R = Math.min(W * .47, H * .88); cx = W / 2; cy = H;
      var n = W < 700 ? 1100 : 2600, ga = Math.PI * (3 - Math.sqrt(5)); pts = []; arcs = [];
      for (var i = 0; i < n; i++) {
        var y = 1 - i / (n - 1) * 2, r = Math.sqrt(1 - y * y), a = ga * i, x = Math.cos(a) * r, z = Math.sin(a) * r, lon = ((Math.atan2(z, x) + Math.PI) / (2 * Math.PI) * 3) % 1;
        pts.push([x, y, z, lon < .18 ? 0 : lon < .32 ? 1 : 2]);
      }
    }
    function turn(x, y, z) { var c = Math.cos(spin), s = Math.sin(spin), X = x * c + z * s, Z = z * c - x * s, ct = Math.cos(tilt), st = Math.sin(tilt), Y = y * ct - Z * st; Z = y * st + Z * ct; var p = 3.4 / (3.4 - Z); return [cx + X * R * p * .96, cy + Y * R * p * .96, Z]; }
    function frame(now) {
      raf = 0; var dt = Math.min(50, now - last); last = now; spin += speed * dt; ctx.clearRect(0, 0, W, H);
      for (var i = 0; i < pts.length; i++) {
        var p = pts[i], q = turn(p[0], p[1], p[2]), k = (q[2] + 1) / 2; if (q[1] > H + 4) continue;
        var near = Math.max(0, 1 - Math.hypot(q[0] - mx, q[1] - my) / 120);
        ctx.globalAlpha = .1 + k * k * .9; ctx.fillStyle = COL[p[3]]; ctx.beginPath(); ctx.arc(q[0], q[1], (.8 + k * 2) * (1 + near * .9), 0, 6.284); ctx.fill();
      }
      if (!still && arcs.length < 7 && Math.random() < .05) { var a = pts[Math.random() * pts.length | 0], b = pts[Math.random() * pts.length | 0]; if (a[3] === 2 && b[3] < 2 && a[0] * b[0] + a[1] * b[1] + a[2] * b[2] > -.2) arcs.push({ a: a, b: b, t: 0 }); }
      for (var j = arcs.length - 1; j >= 0; j--) {
        var c = arcs[j]; c.t += dt / 1700; if (c.t > 1.25) { arcs.splice(j, 1); continue; }
        ctx.strokeStyle = COL[1]; ctx.lineWidth = 1.5; ctx.lineCap = "round";
        for (var s = 0, prev = null; s <= 14; s++) {
          var u = Math.max(0, Math.min(1, c.t - .25 + s * .25 / 14)), x = c.a[0] * (1 - u) + c.b[0] * u, y = c.a[1] * (1 - u) + c.b[1] * u, z = c.a[2] * (1 - u) + c.b[2] * u, l = (1 + Math.sin(Math.PI * u) * .14) / (Math.hypot(x, y, z) || 1), e = turn(x * l, y * l, z * l);
          if (prev) { ctx.globalAlpha = Math.max(0, (e[2] + .5) / 1.5) * s / 14; ctx.beginPath(); ctx.moveTo(prev[0], prev[1]); ctx.lineTo(e[0], e[1]); ctx.stroke(); } prev = e;
        }
      }
      ctx.globalAlpha = 1; if (!still && visible && !document.hidden) raf = requestAnimationFrame(frame);
    }
    function go() { if (!raf) { last = performance.now(); raf = requestAnimationFrame(frame); } }
    hero.addEventListener("pointermove", function (e) { var r = cv.getBoundingClientRect(); mx = e.clientX - r.left; my = e.clientY - r.top; });
    hero.addEventListener("pointerleave", function () { mx = my = -1e4; });
    addEventListener("resize", function () { size(); go(); }); document.addEventListener("visibilitychange", go);
    if ("IntersectionObserver" in window) new IntersectionObserver(function (es) { visible = es[0].isIntersecting; if (visible) go(); }).observe(cv);
    function colors() { var c = getComputedStyle(root); COL = ["--gpu", "--ram", "--ssd"].map(function (v) { return c.getPropertyValue(v).trim(); }); go(); }
    onTheme.push(colors); size(); colors();
  })();
})();
