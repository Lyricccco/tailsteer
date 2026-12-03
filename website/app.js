(() => {
  "use strict";
  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => [...root.querySelectorAll(s)];
  const clamp = (v, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
  const smooth = (v) => {
    v = clamp(v);
    return v * v * (3 - 2 * v);
  };
  const svgNS = "http://www.w3.org/2000/svg";
  const node = (tag, attrs, text) => {
    const n = document.createElementNS(svgNS, tag);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const attr = (el, attrs) => {
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  };
  const show = (selector, visible) => {
    $(selector).style.opacity = visible ? "1" : "0";
  };
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let paused = reduced.matches;
  let activeChapter = "home";
  let visible = !document.hidden;
  let heroTime = 0;

  const main = $("#main");
  const chapters = $$(".chapter", main);
  const resultsStage = $("#results-stage");
  const nav = $(".chapters");
  const chapterLinks = $$("a", nav);
  const header = $(".site-header");
  for (const chapter of chapters) chapter.tabIndex = -1;

  function positionChapterIndicator() {
    const link = $("a.active", nav);
    const bounds = link.getBoundingClientRect();
    const left = bounds.left - nav.getBoundingClientRect().left - nav.clientLeft + nav.scrollLeft;
    nav.style.setProperty("--tab-left", left + "px");
    nav.style.setProperty("--tab-width", bounds.width + "px");

    if (left < nav.scrollLeft) nav.scrollLeft = left;
    else if (left + bounds.width > nav.scrollLeft + nav.clientWidth)
      nav.scrollLeft = left + bounds.width - nav.clientWidth;
  }
  let lightFrame = 0;
  let lightClientX = 0;
  nav.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "mouse" || reduced.matches) return;
    lightClientX = event.clientX;
    if (!lightFrame) {
      lightFrame = requestAnimationFrame(() => {
        const x = lightClientX - nav.getBoundingClientRect().left + nav.scrollLeft;
        nav.style.setProperty("--glass-light-x", x + "px");
        lightFrame = 0;
      });
    }
  }, { passive: true });
  const headerObserver = new ResizeObserver(() => {
    document.documentElement.style.setProperty(
      "--header-height", header.offsetHeight + "px",
    );
    positionChapterIndicator();
  });
  headerObserver.observe(header);
  headerObserver.observe(nav);
  document.fonts.ready.then(positionChapterIndicator);

  let destination = null, jumpFrame = 0, scrollFrame = 0, initialLanding = true;
  let landingChapter = null, landingTop = 0;
  const chapterTop = chapter => window.scrollY + chapter.getBoundingClientRect().top - header.offsetHeight;
  function chapterHash(chapter) {
    if (chapter.id === "results" && chapter.dataset.view !== chapter.dataset.defaultView) {
      const scores = $(".results-pane:not([hidden]) .rs-benchmarks:not([hidden])", chapter);
      return scores ? "#" + scores.id : $(".rs-index [aria-current]", chapter).hash;
    }
    return "#" + chapter.id;
  }
  function setCurrentChapter(chapter, updateAddress) {
    if (main.dataset.chapter === chapter.id) return;
    const index = chapters.indexOf(chapter);
    nav.dataset.direction = index < chapters.indexOf(document.getElementById(activeChapter)) ? "backward" : "forward";
    activeChapter = main.dataset.chapter = chapter.id;
    if (chapter.id === "home") {
      for (const icon of $$("img[data-home-icon]:not([src])", chapter)) icon.src = icon.dataset.homeIcon;
      if (paused) animateHero(7);
    }
    for (const link of chapterLinks) {
      const selected = link.hash === "#" + chapter.id;
      link.classList.toggle("active", selected);
      if (selected) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
    positionChapterIndicator();
    if (chapter.id === "motivation" && scene === 1) syncFrequency();
    if (updateAddress) history.replaceState(history.state, "", chapterHash(chapter));
  }
  function readChapters() {
    scrollFrame = 0;
    if ($("dialog[open]")) return;
    const masthead = header.getBoundingClientRect().bottom;
    const readingLine = masthead + (innerHeight - masthead) * 0.25;
    const bounds = chapters.map(chapter => chapter.getBoundingClientRect());
    const resultsTop = resultsStage.getBoundingClientRect().top;
    let current = chapters[0];
    chapters.forEach((chapter, i) => {
      const {top, bottom} = bounds[i];
      if (top <= readingLine) current = chapter;

      const entry = chapter.id === "results" && top > readingLine ? resultsTop : top;
      const inView = destination ? chapter === destination : entry < innerHeight - 1 && bottom > masthead + 1;
      chapter.toggleAttribute("data-in-view", inView);
    });
    if (!destination) setCurrentChapter(current, true);
  }
  function scheduleReading() {
    if (!scrollFrame) scrollFrame = requestAnimationFrame(readChapters);
  }
  document.addEventListener("close", scheduleReading, true);
  function updateLayout() {
    if (landingChapter && !destination) {
      const top = chapterTop(landingChapter);

      if (Math.abs(top - landingTop) > 1) window.scrollTo({top, behavior: "instant"});
      landingTop = top;
    }
    scheduleReading();
  }
  const layoutObserver = new ResizeObserver(updateLayout);
  document.fonts.ready.then(updateLayout);
  for (const chapter of chapters) layoutObserver.observe(chapter);
  layoutObserver.observe(header);
  function releaseDestination() {
    cancelAnimationFrame(jumpFrame);
    jumpFrame = 0;
    destination = null;
  }
  function goToChapter(chapter, animate = false, focus = false) {
    releaseDestination();
    landingChapter = destination = chapter;
    for (const dialog of $$("dialog[open]")) dialog.close();
    setCurrentChapter(chapter, false);
    chapter.setAttribute("data-in-view", "");
    if (focus) chapter.focus({preventScroll: true});

    const start = window.scrollY;
    const distance = Math.abs(chapterTop(chapter) - start);
    const duration = animate && !reduced.matches && distance > 1 ? clamp(distance * 0.22, 260, 650) : 0;
    const began = performance.now();
    function advance(now) {
      const progress = duration ? clamp((now - began) / duration) : 1;

      landingTop = chapterTop(chapter);
      window.scrollTo({top: start + (landingTop - start) * smooth(progress), behavior: "instant"});
      if (progress < 1) jumpFrame = requestAnimationFrame(advance);
      else {
        releaseDestination();
        scheduleReading();
      }
    }
    if (!duration) chapter.scrollIntoView({block: "start", behavior: "instant"});
    jumpFrame = requestAnimationFrame(advance);
  }
  function openLocationChapter() {
    const target = document.getElementById(location.hash.slice(1));
    goToChapter(target?.closest(".chapter") || chapters[0]);
  }

  window.addEventListener("pageshow", () => {
    if (initialLanding && location.hash) openLocationChapter();
  }, {once: true});
  window.addEventListener("scroll", scheduleReading, {passive: true});
  function interruptNavigation() {
    initialLanding = false;
    landingChapter = null;
    if (destination) {
      releaseDestination();
      scheduleReading();
    }
  }
  for (const type of ["wheel", "touchstart", "pointerdown", "keydown"])
    window.addEventListener(type, interruptNavigation, {passive: true, capture: true});
  window.addEventListener("resize", scheduleReading, {passive: true});
  document.addEventListener("click", event => {
    if (event.defaultPrevented || event.button !== 0 || event.ctrlKey ||
        event.metaKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest('a[href^="#"]');
    if (!link) return;
    if (link.hash === "#main") {
      event.preventDefault();
      main.focus({preventScroll: true});
      goToChapter(chapters[0]);
      return;
    }
    const chapter = chapters.find(section => link.hash === "#" + section.id);
    if (!chapter) return;
    event.preventDefault();
    const hash = chapterHash(chapter);
    if (location.hash !== hash) history.pushState(null, "", hash);
    goToChapter(chapter, true, main.contains(link));
  });
  nav.addEventListener("keydown", (event) => {
    const index = chapterLinks.indexOf(event.target);
    if (index < 0 || event.altKey || event.metaKey || event.ctrlKey || event.shiftKey) return;
    const last = chapterLinks.length - 1;
    const next = {
      ArrowUp: index === 0 ? last : index - 1,
      ArrowLeft: index === 0 ? last : index - 1,
      ArrowRight: index === last ? 0 : index + 1,
      ArrowDown: index === last ? 0 : index + 1,
      Home: 0,
      End: last,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    chapterLinks[next].focus({ preventScroll: true });
    chapterLinks[next].click();
  });
  history.scrollRestoration = "manual";
  window.addEventListener("hashchange", openLocationChapter);
  document.addEventListener("visibilitychange", () => {
    visible = !document.hidden;
  });
  const revealObserver = new IntersectionObserver(
    (entries) =>
      entries.forEach((e) => {
        if (e.isIntersecting) {
          e.target.classList.add("visible");
          revealObserver.unobserve(e.target);
        }
      }),
    { threshold: 0.08 },
  );
  $$(".reveal").forEach((el) => revealObserver.observe(el));
  function updateMotionState() {
    document.body.classList.toggle("motion-paused", paused);
  }
  reduced.addEventListener("change", (e) => {
    paused = e.matches;
    if (paused) renderStatic();
    updateMotionState();
    carouselButton();
    trainingButton();
  });
  updateMotionState();

  const models = $(".resource-models");
  const modelsTrigger = $("#models-trigger");
  const modelLinks = $("#model-links");
  let modelsPinned = false;
  let modelCloseTimer;
  function positionModels() {
    models.classList.toggle(
      "opens-below",
      models.getBoundingClientRect().right + modelLinks.offsetWidth + 28 >
        innerWidth,
    );
  }
  function showModels(open) {
    clearTimeout(modelCloseTimer);
    if (open) {
      for (const icon of modelLinks.querySelectorAll("img:not([src])")) icon.src = icon.dataset.src;
      positionModels();
    }
    models.classList.toggle("is-open", open);
    modelsTrigger.setAttribute("aria-expanded", String(open));
    modelLinks.inert = !open;
  }
  models.addEventListener("pointerenter", (e) => {
    if (e.pointerType === "mouse") showModels(true);
  });
  models.addEventListener("pointerleave", () => {
    if (!modelsPinned && !models.contains(document.activeElement))
      modelCloseTimer = setTimeout(() => showModels(false), 160);
  });
  models.addEventListener("focusin", () => showModels(true));
  models.addEventListener("focusout", (e) => {
    if (!models.contains(e.relatedTarget)) {
      modelsPinned = false;
      showModels(false);
    }
  });
  modelsTrigger.addEventListener("click", () => {
    modelsPinned = !modelsPinned;
    showModels(modelsPinned);
  });
  models.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      modelsPinned = false;
      modelsTrigger.focus();
      showModels(false);
    } else if (e.key === "ArrowDown" && e.target === modelsTrigger) {
      e.preventDefault();
      showModels(true);
      $("a", modelLinks).focus();
    }
  });
  document.addEventListener("pointerdown", (e) => {
    if (!models.contains(e.target)) {
      modelsPinned = false;
      showModels(false);
    }
  });
  addEventListener("resize", () => {
    if (models.classList.contains("is-open")) positionModels();
  });

  const heroStage = $(".hero-stage");
  const heroDiagram = $(".hero-diagram");
  const heroBase = $("#hero-base");
  const heroPath = $("#hero-path");
  const heroOnset = $("#hero-onset");
  const heroTooltip = $("#hero-trajectory-tooltip");
  const heroRegionLabels = $$("[data-hero-region]", heroDiagram);
  const heroSegments = [
    [
      { x: -20, y: 475 },
      { x: 210, y: 562 },
      { x: 420, y: 505 },
      { x: 670, y: 437 },
    ],
    [
      { x: 670, y: 437 },
      { x: 826, y: 395 },
      { x: 964, y: 263 },
      { x: 1150, y: 160 },
    ],
  ];
  const heroEchoes = [];
  for (let i = -4; i <= 4; i++) {
    if (!i) continue;
    const echo = node("path", {});
    $("#hero-echoes").append(echo);
    heroEchoes.push({ element: echo, offset: i });
  }
  let heroLength = heroPath.getTotalLength();
  let heroDisplayedTime = 0;
  const heroOnsetMinX = 610;

  const heroOnsetMaxX = heroBase.getPointAtLength(
    heroBase.getTotalLength() * 0.95,
  ).x;
  const heroOnsetSpan = heroOnsetMaxX - heroOnsetMinX;
  const heroDefaultOnset = (100 * (670 - heroOnsetMinX)) / heroOnsetSpan;
  let heroOnsetValue = heroDefaultOnset;
  let heroDrag = null;
  let heroFocusedCurve = null;
  let heroFocusedRegion = null;
  let heroSplitX = 670;
  const heroMix = (a, b, t) => ({
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
  });
  function splitHeroCurve(curve, t) {
    const a = heroMix(curve[0], curve[1], t);
    const b = heroMix(curve[1], curve[2], t);
    const c = heroMix(curve[2], curve[3], t);
    const d = heroMix(a, b, t);
    const e = heroMix(b, c, t);
    return [curve[0], a, d, heroMix(d, e, t)];
  }
  function heroAnchorAt(x) {
    const index = x <= 670 ? 0 : 1;
    const curve = heroSegments[index];
    let lo = 0,
      hi = 1;
    for (let i = 0; i < 28; i++) {
      const t = (lo + hi) / 2;
      if (splitHeroCurve(curve, t)[3].x < x) lo = t;
      else hi = t;
    }
    const left = splitHeroCurve(curve, x === 670 ? 1 : (lo + hi) / 2);
    return { left, index, point: left[3] };
  }
  const heroXY = (p) => `${p.x.toFixed(3)} ${p.y.toFixed(3)}`;
  const heroCubic = (c) => `C ${c.slice(1).map(heroXY).join(" ")}`;
  function sampleHeroCurve(curve) {
    const length = curve.getTotalLength();
    const count = Math.ceil(length / 5);
    return Array.from({ length: count + 1 }, (_, i) =>
      curve.getPointAtLength((length * i) / count),
    );
  }
  const heroSamples = { base: sampleHeroCurve(heroBase), steered: [] };
  function highlightHeroRegion(region) {
    if (region) heroStage.dataset.region = region;
    else delete heroStage.dataset.region;
  }
  function positionHeroRegionLabels() {
    for (const label of heroRegionLabels) {
      const text = $("text", label);
      const halfWidth = text.getComputedTextLength() / 2 + 12;
      const center =
        label.dataset.heroRegion === "prior"
          ? (heroSplitX - 20) / 2
          : (heroSplitX + 1150) / 2;
      const x = clamp(center, -20 + halfWidth, 1150 - halfWidth);
      text.setAttribute("x", x);
      attr($("rect", label), { x: x - halfWidth, width: halfWidth * 2 });
    }
  }
  function animateHero(t) {
    heroDisplayedTime = t;
    const progress = (t / 9) % 1;
    const p = heroPath.getPointAtLength(heroLength * progress);
    attr($("#hero-particle"), {
      cx: p.x,
      cy: p.y,
      opacity: smooth(progress * 12) * smooth((1 - progress) * 12),
    });
  }
  function setHeroOnset(value) {
    heroOnsetValue = clamp(value, 0, 100);
    const {
      left,
      index,
      point: q,
    } = heroAnchorAt(heroOnsetMinX + (heroOnsetSpan * heroOnsetValue) / 100);
    const tangent = { x: q.x - left[2].x, y: q.y - left[2].y };

    const tailScale = Math.min(1, (1150 - q.x) / (1150 - 670));
    const handle = 170 * tailScale;
    const control = {
      x: q.x + handle,
      y: q.y + (handle * tangent.y) / tangent.x,
    };
    const landingControl = { x: 1150 - 165 * tailScale, y: 515 };
    const prefix = index
      ? `${heroCubic(heroSegments[0])} ${heroCubic(left)}`
      : heroCubic(left);

    heroSplitX = q.x;
    attr($("#hero-prior-mask"), { width: q.x + 60 });
    attr($("#hero-transition-mask"), { x: q.x, width: 1240 - q.x });
    $("#hero-prior-wash").setAttribute(
      "d",
      `M -20 475 ${prefix} L ${q.x} 640 L -20 640 Z`,
    );
    const baseTail = heroSamples.base.filter((p) => p.x > q.x);
    $("#hero-transition-wash").setAttribute(
      "d",
      `M ${heroXY(q)} ${baseTail.map((p) => `L ${heroXY(p)}`).join(" ")} L 1150 640 L ${q.x} 640 Z`,
    );
    positionHeroRegionLabels();
    heroPath.setAttribute(
      "d",
      `M -20 475 ${prefix} C ${heroXY(control)} ${heroXY(landingControl)} 1150 570`,
    );
    heroLength = heroPath.getTotalLength();
    heroSamples.steered = sampleHeroCurve(heroPath);
    for (const { element, offset: i } of heroEchoes) {
      const offsetCurve = (curve, offsets) =>
        curve.map((p, j) => ({ x: p.x, y: p.y + i * offsets[j] }));
      const echoPrefix = index
        ? `${heroCubic(offsetCurve(heroSegments[0], [13, 10, 9, 7]))} ${heroCubic(offsetCurve(left, [7, 7, 7, 7]))}`
        : heroCubic(offsetCurve(left, [13, 10, 9, 7]));
      element.setAttribute(
        "d",
        `M -20 ${475 + i * 13} ${echoPrefix} C ${control.x} ${control.y + i * 15} ${landingControl.x} ${landingControl.y + i * 16} 1150 ${570 + i * 15}`,
      );
    }
    attr(heroOnset, {
      transform: `translate(${q.x} ${q.y})`,
      "aria-valuenow": heroOnsetValue.toFixed(1),
      "aria-valuetext":
        Math.abs(heroOnsetValue - heroDefaultOnset) < 0.5
          ? "Default steering onset"
          : heroOnsetValue === 100
            ? "Latest steering onset; final five percent reserved"
            : heroOnsetValue < heroDefaultOnset
              ? "Earlier steering onset"
              : "Later steering onset",
    });

    $$("text", heroOnset).forEach((text) =>
      text.setAttribute("x", Math.min(0, 1060 - q.x)),
    );
    animateHero(heroDisplayedTime);
  }
  const heroRange = Array.from({ length: 65 }, (_, i) => {
    const p = heroAnchorAt(heroOnsetMinX + (heroOnsetSpan * i) / 64).point;
    return `${i ? "L" : "M"} ${p.x} ${p.y - 24}`;
  }).join(" ");
  $("#hero-onset-range").setAttribute("d", heroRange);
  setHeroOnset(heroDefaultOnset);

  const heroPointer = (event) =>
    new DOMPoint(event.clientX, event.clientY).matrixTransform(
      heroDiagram.getScreenCTM().inverse(),
    );
  function heroDistance(points, p) {
    let nearest = Infinity;
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1],
        b = points[i];
      const dx = b.x - a.x,
        dy = b.y - a.y;
      const t = clamp(
        ((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy),
      );
      nearest = Math.min(
        nearest,
        Math.hypot(p.x - a.x - t * dx, p.y - a.y - t * dy),
      );
    }
    return nearest;
  }
  function highlightHero(kinds, clientX = 0, clientY = 0) {
    for (const [kind, curve] of [
      ["base", heroBase],
      ["steered", heroPath],
    ]) {
      curve.classList.toggle("is-highlighted", kinds.includes(kind));
      $(`[data-trajectory="${kind}"]`, heroTooltip).hidden =
        !kinds.includes(kind);
      if (kinds.includes(kind))
        curve.setAttribute("aria-describedby", heroTooltip.id);
      else curve.removeAttribute("aria-describedby");
    }
    $(".hero-tooltip-separator", heroTooltip).hidden = kinds.length !== 2;
    heroTooltip.hidden = kinds.length === 0;
    if (!kinds.length) return;
    const bounds = heroStage.getBoundingClientRect();
    const width = heroTooltip.offsetWidth,
      height = heroTooltip.offsetHeight;
    heroTooltip.style.left = `${clamp(clientX - bounds.left + 16, 0, Math.max(0, bounds.width - width))}px`;
    heroTooltip.style.top = `${Math.max(6, clientY - bounds.top - height - 18)}px`;
  }
  function focusHeroCurve(kind) {
    const curve = kind === "base" ? heroBase : heroPath;
    const local = curve.getPointAtLength(curve.getTotalLength() * 0.8);
    const p = new DOMPoint(local.x, local.y).matrixTransform(
      curve.getScreenCTM(),
    );
    highlightHero([kind], p.x, p.y);
    highlightHeroRegion(local.x <= heroSplitX ? "prior" : "transition");
  }
  function hoverHero(event) {
    if (heroDrag || heroOnset.contains(event.target)) {
      highlightHero([]);
      highlightHeroRegion("transition");
      return;
    }
    const p = heroPointer(event);
    const scale = Math.hypot(
      heroDiagram.getScreenCTM().a,
      heroDiagram.getScreenCTM().b,
    );

    const label = event.target.closest("[data-hero-region]");
    const right = heroSamples.base.findIndex((point) => point.x >= p.x);
    let region = label?.dataset.heroRegion || null;
    if (!region && right > 0 && p.y <= 684) {
      const a = heroSamples.base[right - 1],
        b = heroSamples.base[right];
      const y = a.y + ((b.y - a.y) * (p.x - a.x)) / (b.x - a.x);
      if (p.y >= y - 18 / scale)
        region = p.x <= heroSplitX ? "prior" : "transition";
    }
    highlightHeroRegion(region || heroFocusedRegion);
    const base = heroDistance(heroSamples.base, p) * scale;
    const steered = heroDistance(heroSamples.steered, p) * scale;
    const near = Math.min(base, steered) <= 14;
    const kinds = !near
      ? []
      : Math.abs(base - steered) <= 3 && Math.max(base, steered) <= 14
        ? ["base", "steered"]
        : [base < steered ? "base" : "steered"];
    if (!kinds.length && heroFocusedCurve) focusHeroCurve(heroFocusedCurve);
    else highlightHero(kinds, event.clientX, event.clientY);
  }
  heroStage.addEventListener("pointermove", (e) => {
    if (e.pointerType === "mouse" || e.pointerType === "pen") hoverHero(e);
  });
  heroStage.addEventListener("pointerleave", (e) => {
    if (e.pointerType === "touch") return;
    if (heroFocusedCurve) focusHeroCurve(heroFocusedCurve);
    else {
      highlightHero([]);
      highlightHeroRegion(heroFocusedRegion);
    }
  });
  heroStage.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch") hoverHero(e);
  });
  document.addEventListener("pointerdown", (e) => {
    if (!heroStage.contains(e.target)) {
      highlightHero([]);
      highlightHeroRegion(null);
    }
  });
  for (const label of heroRegionLabels) {
    label.addEventListener("focus", () => {
      if (!label.matches(":focus-visible")) return;
      heroFocusedRegion = label.dataset.heroRegion;
      highlightHero([]);
      highlightHeroRegion(heroFocusedRegion);
    });
    label.addEventListener("blur", () => {
      heroFocusedRegion = null;
      highlightHeroRegion(null);
    });
    label.addEventListener("keydown", (e) => {
      if (e.key === "Escape") label.blur();
    });
  }
  for (const [kind, curve] of [
    ["base", heroBase],
    ["steered", heroPath],
  ]) {
    curve.addEventListener("focus", () => {
      if (curve.matches(":focus-visible")) {
        heroFocusedCurve = kind;
        focusHeroCurve(kind);
      }
    });
    curve.addEventListener("blur", () => {
      heroFocusedCurve = null;
      highlightHero([]);
      highlightHeroRegion(null);
    });
    curve.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        heroFocusedCurve = null;
        highlightHero([]);
        highlightHeroRegion(null);
      }
    });
  }
  heroOnset.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || heroDrag) return;
    e.preventDefault();
    heroOnset.focus({ preventScroll: true });
    heroDrag = { id: e.pointerId, x: heroPointer(e).x, value: heroOnsetValue };
    heroOnset.setPointerCapture(e.pointerId);
    heroOnset.classList.add("is-dragging");
    highlightHero([]);
    highlightHeroRegion("transition");
  });
  heroOnset.addEventListener("pointermove", (e) => {
    if (!heroDrag || e.pointerId !== heroDrag.id) return;
    setHeroOnset(
      heroDrag.value + (100 * (heroPointer(e).x - heroDrag.x)) / heroOnsetSpan,
    );
  });
  function endHeroDrag(e) {
    if (!heroDrag || e.pointerId !== heroDrag.id) return;
    heroDrag = null;
    heroOnset.classList.remove("is-dragging");
    if (heroOnset.hasPointerCapture(e.pointerId))
      heroOnset.releasePointerCapture(e.pointerId);
  }
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"])
    heroOnset.addEventListener(event, endHeroDrag);
  heroOnset.addEventListener("dblclick", () => setHeroOnset(heroDefaultOnset));
  heroOnset.addEventListener("keydown", (e) => {
    const delta = e.shiftKey ? 10 : 2;
    const values = {
      ArrowLeft: heroOnsetValue - delta,
      ArrowDown: heroOnsetValue - delta,
      ArrowRight: heroOnsetValue + delta,
      ArrowUp: heroOnsetValue + delta,
      Home: 0,
      End: 100,
      Escape: heroDefaultOnset,
    };
    if (Object.hasOwn(values, e.key)) {
      e.preventDefault();
      setHeroOnset(values[e.key]);
    }
  });

  function sizeHeroOnsetHitArea() {
    const matrix = heroDiagram.getScreenCTM();
    const scale = matrix && Math.hypot(matrix.a, matrix.b);
    if (scale) $(".hero-onset-hit", heroOnset).setAttribute("r", 40 / scale);
  }
  new ResizeObserver(() => {
    if (!heroStage.getClientRects().length) return;
    highlightHero([]);
    highlightHeroRegion(null);
    positionHeroRegionLabels();
    sizeHeroOnsetHitArea();
  }).observe(heroStage);
  document.fonts.ready.then(() => {
    if (heroStage.getClientRects().length) positionHeroRegionLabels();
  });

  let scene = 0,
    sceneTime = 0,
    carouselPaused = false;
  let motivationInView = false;
  new IntersectionObserver(([entry]) => {
    motivationInView = entry.isIntersecting && entry.intersectionRatio >= 0.2;
  }, { threshold: 0.2 }).observe($(".motivation-stage"));
  const motivationPlaybackRate = 1.5;
  const frequencyStops = [0, 10, 20, 30, 40, 42, 44, 46, 48, 50];
  const frequencyDuration = 13;
  const stopDuration = frequencyDuration / (frequencyStops.length - 1);
  $("#motivation").style.setProperty("--motivation-rate", motivationPlaybackRate);
  const durations = [window.TailSteerDrift.duration + 3, 18, 16, 4];
  const panels = $$(".scene"),
    tabs = $$(".scene-tabs button");
  function terminalFinished() {
    return scene === 3 && sceneTime >= durations[3];
  }
  function carouselButton() {
    const stopped = paused || carouselPaused || terminalFinished();
    $("#carousel-play").textContent = stopped ? "▷" : "Ⅱ";
    $("#carousel-play").setAttribute(
      "aria-label",
      stopped ? "Play motivation autoplay" : "Pause motivation autoplay",
    );
    $("#carousel-play").setAttribute("aria-pressed", String(stopped));
  }
  function selectScene(index, focus = false) {
    clearCurationInspect();
    if (scene === 1) stopFrequencyRequests();
    scene = (index + panels.length) % panels.length;
    sceneTime = 0;
    if (scene === 1) {
      displayedSnapshot = null;
      frequencySeek = null;
    }
    panels.forEach((p, i) => {
      p.hidden = i !== scene;
      p.classList.toggle("active", i === scene);
    });
    tabs.forEach((t, i) => {
      t.classList.toggle("selected", i === scene);
      t.setAttribute("aria-selected", String(i === scene));
      t.tabIndex = i === scene ? 0 : -1;
    });
    $("#motivation-title").textContent = panels[scene].dataset.heading;
    if (focus) tabs[scene].focus();
    if (scene === 2) curationGeometry = null;
    if (scene === 3) loadTerminalResults();
    sceneTime = paused || carouselPaused ? durations[scene] * 0.85 : 0;
    carouselButton();
    renderScene(sceneTime);
  }
  tabs.forEach((t, i) => t.addEventListener("click", () => selectScene(i)));
  $(".scene-tabs").addEventListener("keydown", (e) => {
    if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) {
      e.preventDefault();
      carouselPaused = true;
      carouselButton();
      selectScene(
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? panels.length - 1
            : scene + (e.key === "ArrowRight" ? 1 : -1),
        true,
      );
    }
  });
  $("#carousel-play").addEventListener("click", () => {
    const restartTerminal = terminalFinished();
    if (scene === 1) {
      if ((paused || carouselPaused) && sceneTime >= frequencyDuration) {
        stopFrequencyRequests();
        displayedSnapshot = null;
        frequencySeek = null;
        sceneTime = 0;
      } else if (!paused && !carouselPaused && displayedSnapshot !== null) {
        frequencySeek = displayedSnapshot;
        sceneTime = frequencyTimeAt(displayedSnapshot);
        cancelFrequencyFrame();
        imageQueue.cancel(frequencyAheadOwner);
      }
    }
    if (paused) {
      paused = false;
      updateMotionState();
      trainingButton();
      carouselPaused = false;
    } else {
      carouselPaused = restartTerminal ? false : !carouselPaused;
    }
    if (restartTerminal) sceneTime = 0;
    carouselButton();
    if (scene === 1) {
      syncFrequency();
      if (displayedSnapshot !== null && !pendingFrequency) preloadNextFrequency(displayedSnapshot);
    }
  });
  $("#scene-drift").addEventListener("driftseek", ({ detail }) => {
    sceneTime = detail.time;
    carouselPaused = !detail.play || reduced.matches;
    if (detail.play && !reduced.matches) {
      paused = false;
      updateMotionState();
    }
    carouselButton();
    renderScene(sceneTime);
  });
  let swipeStart = null;
  $(".motivation-stage").addEventListener(
    "touchstart",
    (e) => {
      const touch = e.touches[0];
      swipeStart = e.touches.length === 1 && !e.target.closest("input,button,.drift-viewport")
        ? {x: touch.clientX, y: touch.clientY} : null;
    },
    { passive: true },
  );
  $(".motivation-stage").addEventListener(
    "touchend",
    (e) => {
      if (!swipeStart) return;
      const touch = e.changedTouches[0], dx = touch.clientX - swipeStart.x, dy = touch.clientY - swipeStart.y;
      swipeStart = null;
      if (Math.abs(dx) > 70 && Math.abs(dx) > 1.4 * Math.abs(dy)) selectScene(scene + (dx < 0 ? 1 : -1));
    },
    { passive: true },
  );
  $(".motivation-stage").addEventListener("touchcancel", () => { swipeStart = null; }, {passive: true});
  function renderScene(t) {
    if (scene === 0) window.TailSteerDrift.render(t);
    if (scene === 1) syncFrequency(t);
    if (scene === 2) renderCuration(t);
    if (scene === 3) renderTerminal(t);
  }

  let frequencyFrames = [];
  let msePoints = new Map(),
    mseMax = 0.16,
    mseTailMax = 0.01;
  const imageQueue = window.TailSteerImages;
  const frequencyAheadOwner = {};
  let frequencyNear = false;
  const loadImage = (src, priority = 1, owner = "illustrations") =>
    imageQueue.load(src, priority, owner);
  function assetFailure(error) {
    if (error.name !== "AbortError") console.error(error);
  }
  const stepX = (step) => 42 + (step / 50) * 344;
  const similarityY = (similarity) => 222 - similarity * 202;
  const mseY = (value) => 172 - (value / mseMax) * 162;
  const grid = $("#frequency-grid");
  for (let i = 0; i <= 4; i++) {
    const y = similarityY(i / 4);
    grid.append(
      node("line", {
        x1: 42,
        y1: y,
        x2: 386,
        y2: y,
        stroke: "#e5e9ee",
        "stroke-width": 1,
      }),
    );
    grid.append(
      node(
        "text",
        { x: 34, y: y + 4, "text-anchor": "end", class: "svg-small" },
        (i * 0.25).toFixed(i === 0 || i === 4 ? 0 : 2),
      ),
    );
  }
  for (let s = 0; s <= 50; s += 10)
    grid.append(
      node(
        "text",
        {
          x: stepX(s),
          y: 244,
          "text-anchor": "middle",
          class: "svg-small",
        },
        s,
      ),
    );
  const frequencyVersions = {"frequency-sequence.json": "d9724e8237b6", "frequency-mse.json": "91addbbc0b7f"};
  const frequencyRetry = $("#frequency-retry");
  const frequencyVisible = () => frequencyNear && scene === 1 && activeChapter === "motivation";
  function showFrequencyError(error) {
    if (!frequencyVisible()) return;
    assetFailure(error);
    frequencyRetry.hidden = false;
  }
  async function retryFrequencyLoad(load, current) {
    for (let attempt = 0; ; attempt++) {
      if (!current()) throw new DOMException("Frequency view changed", "AbortError");
      try {
        return await load();
      } catch (error) {
        if (!current() || attempt === 2) throw error;
        await new Promise(resolve => setTimeout(resolve, 250 * (attempt + 1)));
      }
    }
  }
  let frequencyRequest;
  function loadFrequencyData() {
    if (frequencyFrames.length || frequencyRequest) return;
    frequencyRequest = retryFrequencyLoad(() => Promise.all(
      Object.entries(frequencyVersions).map(async ([name, version]) => {
        const response = await fetch("assets/" + name + "?v=" + version);
        if (!response.ok) throw Error(`Frequency data unavailable: ${name}`);
        return response.json();
      }),
    ), frequencyVisible)
    .then(([data, mse]) => {
      if (
        mse.sequence_data_sha256 !== data.data_sha256 ||
        mse.roi_sha256 !== data.measurement.roi_sha256 ||
        mse.values.length !== data.frames.length ||
        mse.values.some(
          (v, i) =>
            v.step !== data.frames[i].step ||
            !Number.isFinite(v.mse) ||
            v.mse < 0,
        )
      )
        throw Error("MSE must match the measured frequency trajectory");
      prepareMSE(mse.values);
      positionFrequencyLink();
      const { colors } = data;
      for (const [band, values] of Object.entries(data.bands)) {
        const d = values
          .map(
            (v, i) =>
              `${i ? "L" : "M"}${stepX(v.step)},${similarityY(v.similarity)}`,
          )
          .join(" ");
        $("#frequency-curves").append(
          node("path", {
            d,
            stroke: colors[band],
            "stroke-width": 3,
            fill: "none",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
          }),
        );
        for (const v of values)
          $("#frequency-curves").append(
            node("circle", {
              cx: stepX(v.step),
              cy: similarityY(v.similarity),
              r: 2,
              fill: colors[band],
            }),
          );
      }
      frequencyFrames = data.frames;
      $("#frequency-progress").min = frequencyFrames[0].step;
      $("#frequency-progress").disabled = false;
      syncFrequency();
    })
    .catch(showFrequencyError).finally(() => { frequencyRequest = null; });
  }

  function prepareMSE(values) {
    msePoints = new Map(values.map((v) => [v.step, v.mse]));
    mseMax = Math.ceil(Math.max(...msePoints.values()) * 100) / 100;
    const tail = values.filter((v) => v.step >= 48);
    mseTailMax = Math.ceil(Math.max(...tail.map((v) => v.mse)) * 1000) / 1000;
    const charts = [
      {
        id: "mse",
        values,
        x: (s) => stepX(s),
        y: (v) => mseY(v),
        max: mseMax,
        ticks: [0, 10, 20, 30, 40, 50],
        digits: 2,
      },
      {
        id: "mse-tail",
        values: tail,
        x: (s) => 40 + ((s - 48) / 2) * 140,
        y: (v) => 120 - (v / mseTailMax) * 80,
        max: mseTailMax,
        ticks: [48, 49, 50],
        digits: 3,
      },
    ];
    for (const chart of charts) {
      const { id, x, y, ticks, max, digits } = chart;
      const grid = $(`#${id}-grid`);
      for (const value of [0, max / 2, max]) {
        grid.append(
          node("line", {
            x1: x(ticks[0]),
            x2: x(ticks.at(-1)),
            y1: y(value),
            y2: y(value),
            stroke: value === 0 ? "#9ba7b5" : "#e5e9ee",
            "stroke-dasharray": value === 0 ? "3 4" : "none",
          }),
          node(
            "text",
            {
              x: x(ticks[0]) - 8,
              y: y(value) + 3,
              "text-anchor": "end",
              class: "svg-small",
            },
            value === 0 ? "0" : value.toFixed(digits),
          ),
        );
      }
      for (const step of ticks)
        grid.append(
          node(
            "text",
            {
              x: x(step),
              y: y(0) + 19,
              "text-anchor": "middle",
              class: "svg-small",
            },
            step,
          ),
        );
      attr($(`#${id}-curve`), {
        d: chart.values
          .map((v, i) => `${i ? "L" : "M"}${x(v.step)},${y(v.mse)}`)
          .join(" "),
      });
    }
    const endpoint = msePoints.get(50),
      y = 120 - (endpoint / mseTailMax) * 80;
    attr($("#mse-endpoint"), { cx: 180, cy: y });
    attr($("#mse-endpoint-halo"), { cx: 180, cy: y });
    attr($("#mse-endpoint-value"), { y: y - 16 });
    $("#mse-endpoint-value").textContent = `${endpoint.toFixed(5)} ≠ 0`;
    attr($("#residual-arrow"), { d: `M246 110 C235 140 205 138 187 ${y + 7}` });
    attr($("#residual-arrowhead"), {
      d: `M184 ${y + 15} L187 ${y + 7} L195 ${y + 11}`,
    });
  }
  function renderMSE(step) {
    const value = msePoints.get(step);
    if (value === undefined) return;
    const x = stepX(step);
    $("#frequency-mse-value").textContent = value.toFixed(5);
    attr($("#mse-current"), {
      cx: x,
      cy: mseY(value),
      opacity: 1,
    });
    attr($("#mse-cursor"), { x1: x, x2: x });
    attr($("#mse-clip"), { width: x - 42 + 1 });
    const tailX = 40 + clamp((step - 48) / 2) * 140;
    attr($("#mse-tail-clip"), { width: tailX - 40 + 1 });
    attr($("#mse-tail-current"), {
      cx: tailX,
      cy: 120 - (value / mseTailMax) * 80,
    });
    $("#frequency-residual").classList.toggle("is-tail", step >= 48);
    $("#frequency-residual").classList.toggle("at-endpoint", step === 50);
    $("#frequency-residual").setAttribute("aria-hidden", String(step < 48));
  }
  function positionFrequencyLink() {
    const layout = $(".frequency-layout").getBoundingClientRect();
    if (!layout.width || !layout.height) return;
    const anchor = $("#frequency-region-anchor").getBoundingClientRect();
    const image = $(".frequency-error-frame").getBoundingClientRect();
    const stacked = anchor.left < image.right;
    const box = $("#frequency-region-box").getBoundingClientRect();
    const sx = box.right - layout.left;
    const sy = box.top + box.height * 0.22 - layout.top;
    const ex = anchor.left + anchor.width / 2 - layout.left - 6;
    const ey = anchor.top + anchor.height / 2 - layout.top;
    const outerX = image.right - layout.left + 10;
    const underY = image.bottom - layout.top + 32;
    const d = stacked
      ? `M${sx} ${sy} C${outerX} ${sy} ${outerX} ${underY - 28} ${outerX} ${underY - 12}
         Q${outerX} ${underY} ${outerX - 18} ${underY}
         C${outerX - 80} ${underY + 16} ${ex - 30} ${ey - 26} ${ex} ${ey}`
      : `M${sx} ${sy} C${sx + 28} ${sy} ${ex - 30} ${ey} ${ex} ${ey}`;
    attr($("#frequency-region-link"), {
      viewBox: `0 0 ${layout.width} ${layout.height}`,
    });
    attr($("#frequency-region-connector"), { d });
  }
  const frequencyLayoutObserver = new ResizeObserver(positionFrequencyLink);
  [
    ".frequency-layout",
    ".frequency-error-frame",
    ".frequency-mse-chart",
  ].forEach((selector) => frequencyLayoutObserver.observe($(selector)));
  document.fonts.ready.then(positionFrequencyLink);

  let pendingFrequency = null, displayedSnapshot = null, frequencySeek = null;
  function nextFrequencyStop(step) {
    return frequencyStops.find(stop => stop > step);
  }
  function frequencyTimeAt(step) {
    const i = frequencyStops.findIndex(stop => stop > step);
    if (i < 0) return frequencyDuration;
    const start = frequencyStops[i - 1];
    return (i - 1 + (step - start) / (frequencyStops[i] - start)) * stopDuration;
  }
  function cancelFrequencyFrame() {
    if (pendingFrequency) imageQueue.cancel(pendingFrequency);
    pendingFrequency = null;
  }
  function stopFrequencyRequests() {
    cancelFrequencyFrame();
    imageQueue.cancel(frequencyAheadOwner);
    frequencyRetry.hidden = true;
  }
  function syncFrequency(time = sceneTime) {
    if (!frequencyVisible() || !frequencyRetry.hidden) return;
    if (!frequencyFrames.length) { loadFrequencyData(); return; }
    const index = Math.min(frequencyStops.length - 1, Math.floor(time / stopDuration + 1e-8));
    let step = frequencySeek ?? frequencyStops[index];
    if (frequencySeek === null && !paused && !carouselPaused && displayedSnapshot !== null) {
      const next = nextFrequencyStop(displayedSnapshot);
      step = next !== undefined && step >= next ? next : displayedSnapshot;
    }
    renderFrequency(step);
  }
  function preloadNextFrequency(step) {
    imageQueue.cancel(frequencyAheadOwner);
    if (paused || carouselPaused || !visible || navigator.connection?.saveData) return;
    const nextStep = nextFrequencyStop(step);
    const next = frequencyFrames.find(frame => frame.step === nextStep);
    if (!next) return;
    for (const src of [next.state, next.error]) {

      loadImage(src, 2, frequencyAheadOwner).catch(() => {});
    }
  }
  function frequencyCursor(progress) {
    const x = stepX(progress);
    attr($("#frequency-cursor"), { x1: x, x2: x });
    attr($("#frequency-clip"), { width: x - 42 });
  }
  function renderFrequency(snap) {
    const playing = !paused && !carouselPaused;
    if (pendingFrequency) {
      if (pendingFrequency.step === snap) return;
      cancelFrequencyFrame();
    }
    if (displayedSnapshot === snap) {
      if (playing) frequencySeek = null;
      return;
    }
    const frame = frequencyFrames.find(item => item.step === snap);
    const request = {step: snap};
    pendingFrequency = request;
    retryFrequencyLoad(() => Promise.all([frame.state, frame.error].map(src =>
      loadImage(src, playing ? 1 : 0, request)
    )), () => pendingFrequency === request && frequencyVisible())
      .then(([state, error]) => {
        if (pendingFrequency !== request || !frequencyVisible()) return;
        displayedSnapshot = snap;
        if (playing && frequencySeek === snap) frequencySeek = null;
        $("#frequency-state").dataset.src = frame.state;
        $("#frequency-error").dataset.src = frame.error;
        $("#frequency-state").src = state.src;
        $("#frequency-error").src = error.src;
        $("#frequency-progress").value = snap;
        $("#frequency-progress-label").textContent = snap;
        $("#frequency-state").alt =
          `Actual decoded state after ${snap} denoising updates`;
        $("#frequency-step").textContent = snap;
        $("#frequency-error").alt =
          `Full-image RGB MAE heatmap after ${snap} denoising updates; the square highlights an illustrative non-edit area above the flowerpot`;
        renderMSE(snap);
        frequencyCursor(snap);
        preloadNextFrequency(snap);
      })
      .catch(error => {
        if (pendingFrequency !== request || !frequencyVisible()) return;
        imageQueue.cancel(request);
        showFrequencyError(error);
      })
      .finally(() => {
        if (pendingFrequency === request) pendingFrequency = null;
      });
  }
  $("#frequency-progress").addEventListener("input", (e) => {
    frequencySeek = Number(e.target.value);
    sceneTime = frequencyTimeAt(frequencySeek);
    carouselPaused = true;
    frequencyRetry.hidden = true;
    imageQueue.cancel(frequencyAheadOwner);
    carouselButton();
    syncFrequency();
  });
  function retryFrequency() {
    if (!frequencyVisible() || frequencyRetry.hidden) return;
    frequencyRetry.hidden = true;
    syncFrequency();
  }
  frequencyRetry.addEventListener("click", retryFrequency);
  window.addEventListener("online", retryFrequency);

  let editType = "local",
    compositeReady = false;
  const curationFlow = $("#curation-flow");
  const localCuration = {
    source: $("#curation-source").dataset.src,
    generated: $("#curation-generated").dataset.src,
    sourceAlt: $("#curation-source").alt,
    generatedAlt: $("#curation-generated").alt,
    prompt: $("#curation-prompt").textContent.trim(),
    aspectRatio:
      Number($("#curation-source").getAttribute("width")) /
        Number($("#curation-source").getAttribute("height")) || 1,
  };
  let curationGeometry = null,
    curationTime = 0,
    curationInspect = null,
    curationHover = null;
  const curationReferences = $$(".curation-reference");
  function inspectCuration() {
    const focused = document.activeElement.closest?.(".curation-reference");
    curationInspect = curationHover || focused?.dataset.curationPart || null;
    curationFlow.dataset.inspect = curationInspect || "";
    curationReferences.forEach((reference) =>
      reference.classList.toggle(
        "is-matched",
        reference.dataset.curationPart === curationInspect,
      ),
    );
    $$("[data-curation-image]").forEach((card) =>
      card.classList.toggle(
        "is-matched",
        card.dataset.curationImage === curationInspect,
      ),
    );
  }
  function clearCurationInspect() {
    curationHover = null;
    if (document.activeElement.matches(".curation-reference"))
      document.activeElement.blur();
    inspectCuration();
  }
  curationReferences.forEach((reference) => {
    reference.addEventListener("pointerenter", (event) => {
      if (event.pointerType === "touch" || reference.disabled) return;
      curationHover = reference.dataset.curationPart;
      inspectCuration();
    });
    reference.addEventListener("pointerleave", () => {
      curationHover = null;
      inspectCuration();
    });
    reference.addEventListener("focus", inspectCuration);
    reference.addEventListener("blur", () => queueMicrotask(inspectCuration));
    reference.addEventListener("click", () =>
      reference.focus({ preventScroll: true }),
    );
  });
  document.addEventListener("pointerdown", (event) => {
    if (curationInspect && !event.target.closest(".curation-reference"))
      clearCurationInspect();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && curationInspect) clearCurationInspect();
  });
  const canvasIds = [
    "source-mask-canvas",
    "edit-mask-canvas",
    "target-source-canvas",
    "target-edit-canvas",
  ];
  async function prepareComposite() {
    const [src, generated, mask] = await Promise.all(
      [
        localCuration.source,
        localCuration.generated,
        "assets/curation-keep_mask.webp?v=a26f0e6bb8e4",
      ].map((src) => loadImage(src, 1, curationOwner)),
    );
    if (
      src.naturalWidth !== generated.naturalWidth ||
      src.naturalHeight !== generated.naturalHeight
    )
      throw new Error("Endpoint composition requires aligned source and result images");
    if (editType === "local") {
      $("#curation-source").src = src.src;
      $("#curation-generated").src = generated.src;
    }
    localCuration.aspectRatio = src.naturalWidth / src.naturalHeight;
    if (editType === "local")
      curationFlow.style.setProperty(
        "--curation-aspect-ratio", localCuration.aspectRatio,
      );
    const scale = Math.min(
        1, 768 / Math.max(src.naturalWidth, src.naturalHeight),
      ),
      width = Math.round(src.naturalWidth * scale),
      height = Math.round(src.naturalHeight * scale),
      c = document.createElement("canvas");
    c.width = width;
    c.height = height;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(src, 0, 0, width, height);
    const a = ctx.getImageData(0, 0, width, height);
    ctx.drawImage(generated, 0, 0, width, height);
    const b = ctx.getImageData(0, 0, width, height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(mask, 0, 0, width, height);
    const m = ctx.getImageData(0, 0, width, height);
    for (let i = 0; i < a.data.length; i += 4) {
      a.data[i + 3] = m.data[i];
      b.data[i + 3] = 255 - m.data[i];
    }
    canvasIds.forEach((id, i) => {
      const target = $("#" + id);
      target.width = width;
      target.height = height;
      target.getContext("2d").putImageData(i % 2 === 0 ? a : b, 0, 0);
    });
    curationGeometry = null;
    compositeReady = true;
    curationFlow.dataset.ready = "true";
    if (scene === 2) renderCuration(paused || carouselPaused ? 15 : sceneTime);
  }
  let compositePreparing = false;
  const curationOwner = {};
  const sceneObserver = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (target.id === "scene-frequency") {
        frequencyNear = isIntersecting;
        if (frequencyNear) syncFrequency();
        else stopFrequencyRequests();
      } else if (isIntersecting) {
        const icon = target.querySelector('img[data-src*="frozen-base-model"]');
        if (icon && !icon.hasAttribute("src")) icon.src = icon.dataset.src;
        if (!compositeReady && !compositePreparing) {
          compositePreparing = true;
          prepareComposite().catch(error => {
            assetFailure(error);
            if (error.name === "AbortError" && !target.hidden && $("#motivation").hasAttribute("data-in-view")) {
              sceneObserver.unobserve(target);
              sceneObserver.observe(target);
            }
          }).finally(() => { compositePreparing = false; });
        }
      } else {
        imageQueue.cancel(curationOwner);
      }
    }
  }, {rootMargin:"120px 0px"});
  sceneObserver.observe($("#scene-frequency"));
  sceneObserver.observe($("#scene-curation"));
  function changeEditType(type) {
    clearCurationInspect();
    editType = type;
    curationFlow.dataset.editType = type;
    sceneTime = 0;
    const identity = type === "identity";
    curationFlow.style.setProperty(
      "--curation-aspect-ratio", identity ? 1 : localCuration.aspectRatio,
    );
    curationGeometry = null;
    $("#local-edit-button").classList.toggle("selected", !identity);
    $("#local-edit-button").setAttribute("aria-pressed", String(!identity));
    $("#identity-edit-button").classList.toggle("selected", identity);
    $("#identity-edit-button").setAttribute("aria-pressed", String(identity));
    $("#curation-source").src =
      identity ? "assets/identity-source.webp" : localCuration.source;
    $("#curation-source").alt = identity
      ? "Source image for an identity edit"
      : localCuration.sourceAlt;
    $("#curation-generated").src =
      identity ? "assets/identity-generated.webp" : localCuration.generated;
    $("#curation-generated").alt = identity
      ? "Frozen base model output for the instruction to keep the image unchanged"
      : localCuration.generatedAlt;
    $("#curation-prompt").textContent = identity
      ? "Keep the image exactly unchanged."
      : localCuration.prompt;
    $("#identity-target").hidden = !identity;
    if (identity && !$("#identity-target").hasAttribute("src")) $("#identity-target").src = $("#identity-target").dataset.src;
    canvasIds.forEach((id) => ($("#" + id).hidden = identity));
    $("#curation-target").setAttribute(
      "aria-label",
      identity
        ? "Identity endpoint: the entire source image, unchanged."
        : "Preservation-aware endpoint: source pixels outside the edit region, generated pixels inside it.",
    );
    $("#equation-source-mask").hidden = identity;
    $("#equation-correction").hidden = identity;
    $(".curation-symbol[data-curation-part='edit']").disabled = identity;
    $(".equation-term[data-curation-part='source']").setAttribute(
      "aria-label",
      identity
        ? "Source term: the entire source image"
        : "Source term: preserve the source pixels selected by M",
    );
    $("#source-label").innerHTML = identity
      ? '<i class="legend-dot green"></i><span class="mask-symbol">M = 1</span> · Entire source'
      : '<i class="legend-dot green"></i><span class="mask-symbol">M</span> · Preserved region';
    $("#base-label").innerHTML = identity
      ? "Excluded"
      : '<i class="legend-dot blue"></i><span class="mask-symbol">1 − M</span> · Edited region';
    $("#target-label").innerHTML = identity
      ? '<i class="legend-dot green"></i>Source'
      : '<i class="legend-dot green"></i>Preserve <span>+</span> <i class="legend-dot blue"></i>Edit';
    renderCuration(paused || carouselPaused ? 15 : 0);
  }
  $("#local-edit-button").addEventListener("click", () =>
    changeEditType("local"),
  );
  $("#identity-edit-button").addEventListener("click", () =>
    changeEditType("identity"),
  );
  $("#curation-replay").addEventListener("click", () => {
    clearCurationInspect();
    sceneTime = 0;
    paused = carouselPaused = false;
    updateMotionState();
    carouselButton();
    trainingButton();
    renderCuration(0);
  });

  function measureCuration() {
    const origin = curationFlow.getBoundingClientRect();
    const boxes = [
      "#curation-source",
      "#curation-generated",
      "#curation-target",
    ].map((selector) => {
      const box = $(selector).getBoundingClientRect();
      return {
        x: box.left - origin.left,
        y: box.top - origin.top,
        width: box.width,
        height: box.height,
      };
    });
    if (boxes.some((box) => !box.width || !box.height)) return null;
    for (const piece of $$(".curation-pieces > *")) {
      piece.style.width = `${boxes[2].width}px`;
      piece.style.height = `${boxes[2].height}px`;
    }
    return boxes;
  }

  function renderCuration(t) {
    curationTime = t;
    if (!curationGeometry) curationGeometry = measureCuration();
    if (!curationGeometry) return;
    const identity = editType === "identity";
    const highlight = compositeReady ? smooth((t - 0.9) / 0.7) : 0;
    const settled = smooth((t - (identity ? 4.4 : 6.7)) / 0.7);
    const [source, generated, target] = curationGeometry;
    const place = (selector, from, start, duration) => {
      const progress = smooth((t - start) / duration);
      const lift = Math.sin(Math.PI * progress);
      const x = from.x + (target.x - from.x) * progress;
      const y =
        from.y +
        (target.y - from.y) * progress -
        lift * Math.min(32, from.width * 0.15);
      const sx =
        (from.width + (target.width - from.width) * progress) / target.width;
      const sy =
        (from.height + (target.height - from.height) * progress) /
        target.height;
      const piece = $(selector);
      piece.style.opacity = compositeReady && t >= start ? "1" : "0";
      piece.style.transform = `translate3d(${x}px, ${y}px, 0) scale(${sx}, ${sy})`;
      piece.style.filter =
        lift > 0.01
          ? `drop-shadow(0 ${lift * 7}px ${lift * 8}px #26395030)`
          : "none";
    };
    place(
      identity ? "#identity-target" : "#target-source-canvas",
      source,
      2.2,
      2.2,
    );
    if (!identity) place("#target-edit-canvas", generated, 4.9, 1.8);
    $("#source-mask-canvas").style.opacity =
      highlight * (1 - smooth((t - 2.2) / 0.18));
    $("#edit-mask-canvas").style.opacity =
      highlight * smooth((t - 4.2) / 0.5) * (1 - smooth((t - 4.9) / 0.18));
    $("#curation-source").style.opacity =
      1 -
      0.78 * (1 - settled) * (identity ? smooth((t - 2.2) / 0.2) : highlight);
    $("#curation-generated").style.opacity =
      1 - 0.78 * (1 - settled) * highlight;
    curationFlow.classList.toggle(
      "composing",
      compositeReady && t >= (identity ? 4.4 : 6.7),
    );
    curationFlow.dataset.phase =
      t < 0.9
        ? "rollout"
        : t < 2.2
          ? "select"
          : t < 4.4
            ? "preserve"
            : !identity && t < 6.7
              ? "edit"
              : "complete";
    curationFlow.style.setProperty("--rollout-progress", clamp(t / 0.9));
    curationFlow.classList.toggle("rolling", t < 0.9);
  }
  new ResizeObserver(() => {
    curationGeometry = null;
    if (scene === 2) renderCuration(curationTime);
  }).observe(curationFlow);

  const terminalGrid = $("#terminal-grid");
  const terminalStatus = $("#terminal-status");
  function terminalRetry() {
    const retry = document.createElement("button");
    retry.type = "button";
    retry.textContent = "Reload comparison";
    retry.onclick = loadTerminalResults;
    terminalStatus.replaceChildren(retry);
  }
  const terminalRows = new IntersectionObserver(entries => {
    for (const {target:row,isIntersecting} of entries) {
      if (!isIntersecting || scene !== 3) {
        imageQueue.cancel(row);
        continue;
      }
      const images = $$("img:not([src])", row);
      if (!images.length) continue;
      Promise.all(images.map(img => imageQueue.load(img.dataset.src,1,row))).then(frames => {
        images.forEach((img,i) => {img.src=frames[i].src;});
        terminalRows.unobserve(row);
        if (!terminalGrid.querySelector("img:not([src])")) terminalGrid.dataset.ready = "true";
      }).catch(error => { if(error.name !== "AbortError") terminalRetry(); });
    }
  }, {rootMargin:"100px 0px"});
  async function loadTerminalResults() {
    if (terminalGrid.dataset.ready || terminalGrid.getAttribute("aria-busy") === "true") return;
    terminalGrid.setAttribute("aria-busy", "true");
    terminalStatus.replaceChildren();
    try {
      const body = terminalGrid.tBodies[0];
      if (!body.rows.length) {
        const response = await fetch("assets/terminal-sequence.json?v=91b34d9ebda4");
        if (!response.ok) throw Error("Terminal results unavailable");
        const {rows} = await response.json();
        const series = new Map(rows.map(({method, frames}) =>
          [method, new Map(frames.map(frame => [frame.turn, frame.src]))]));
        const turns = [...new Set(rows.flatMap(row => row.frames.map(frame => frame.turn)))].sort((a, b) => a - b);
        const methods = $$("thead [data-method]", terminalGrid);
        const fragment = document.createDocumentFragment();
        for (const turn of turns) {
          const row = document.createElement("tr");
          row.dataset.turn = turn;
          const header = document.createElement("th");
          header.scope = "row";
          header.textContent = turn;
          row.append(header);
          for (const method of methods) {
            const src = series.get(method.dataset.method)?.get(turn);
            if (!src) throw Error("Missing terminal result");
            const img = new Image(347, 217);
            img.alt = method.textContent + ", edit turn " + turn;
            img.dataset.src = src;
            img.decoding = "async";
            row.insertCell().append(img);
          }
          fragment.append(row);
        }
        body.replaceChildren(fragment);
      }
      for (const row of body.rows) {
        if (row.querySelector("img:not([src])")) {
          terminalRows.unobserve(row);
          terminalRows.observe(row);
        }
      }
    } catch {
      terminalRetry();
    } finally {
      terminalGrid.setAttribute("aria-busy", "false");
    }
  }

  const terminalGradient = $("#terminal-gradient");
  const terminalDot = $("#terminal-gradient-dot");
  let gradientLength;
  function renderTerminal(t) {
    const progress = clamp((t - 0.4) / 2.1);
    const moving = progress > 0 && progress < 1;
    terminalDot.setAttribute("opacity", moving ? "1" : "0");
    if (moving) {
      gradientLength ||= terminalGradient.getTotalLength();
      const point = terminalGradient.getPointAtLength(gradientLength * progress);
      attr(terminalDot, {cx: point.x, cy: point.y});
    }
  }
  $("#terminal-target-link").addEventListener("click", () =>
    selectScene(2, true),
  );
  $("#terminal-replay").addEventListener("click", () => {
    sceneTime = 0;
    paused = carouselPaused = false;
    updateMotionState();
    carouselButton();
    trainingButton();
    renderTerminal(0);
  });

  const trainingPlaybackRate = 1.5;
  const phaseDurations = [3, 3.5, 5.5, 4, 7, 7, 6.5, 6];
  const phaseStarts = phaseDurations.map((_, i) =>
    phaseDurations.slice(0, i).reduce((sum, value) => sum + value, 0),
  );
  const totalTime = phaseDurations.reduce((sum, value) => sum + value, 0);
  let trainingTime = 0,
    trainingPhase = -1,
    trainingPaused = false,
    trainingDone = false;
  let trainingInView = false;
  new IntersectionObserver(
    ([entry]) => {
      trainingInView = entry.isIntersecting && entry.intersectionRatio >= 0.1;
    },
    { threshold: [0, 0.1] },
  ).observe($(".training-canvas"));
  let onset = 0.6,
    onsetLocked = 0.6,
    priorSample = 0.34,
    tailSample = 0.84;
  const X = (t) => 75 + 870 * t;
  const baseY = (t) => 210 + 29 * Math.sin(t * Math.PI) - 110 * t ** 3;
  const baseDY = (t) => 29 * Math.PI * Math.cos(t * Math.PI) - 330 * t ** 2;
  const terminalTime = 0.98;
  const targetY = 340;
  const blendWeight = (t) => clamp((terminalTime - t) / (terminalTime - onset));

  const baseVelocityY = (t, y) => baseDY(t) + 0.4 * (baseY(t) - y);
  const targetVelocityY = (t, y) => {
    const lambda = blendWeight(t);
    return (
      lambda * baseVelocityY(t, y) + ((1 - lambda) * (targetY - y)) / (1 - t)
    );
  };
  let guidedCurve = [],
    curveOnset = -1;
  function prepareGuidedCurve() {
    if (curveOnset === onset) return;
    curveOnset = onset;
    const h = (terminalTime - onset) / 256;
    let y = baseY(onset);
    guidedCurve = [{ y, dy: baseDY(onset) }];

    for (let i = 0; i < 256; i++) {
      const t = onset + i * h;
      const a = targetVelocityY(t, y);
      const b = targetVelocityY(t + h / 2, y + (a * h) / 2);
      const c = targetVelocityY(t + h / 2, y + (b * h) / 2);
      const d = targetVelocityY(t + h, y + c * h);
      y += (h * (a + 2 * b + 2 * c + d)) / 6;
      guidedCurve.push({ y, dy: targetVelocityY(t + h, y) });
    }
  }
  function steerY(t) {
    if (t <= onset) return baseY(t);
    if (t >= terminalTime)
      return (
        targetY +
        ((guidedCurve.at(-1).y - targetY) * (1 - t)) / (1 - terminalTime)
      );
    const position = ((t - onset) / (terminalTime - onset)) * 256;
    const i = Math.floor(position),
      u = position - i;
    const a = guidedCurve[i],
      b = guidedCurve[i + 1];
    const h = (terminalTime - onset) / 256;
    return (
      (2 * u ** 3 - 3 * u ** 2 + 1) * a.y +
      (u ** 3 - 2 * u ** 2 + u) * h * a.dy +
      (-2 * u ** 3 + 3 * u ** 2) * b.y +
      (u ** 3 - u ** 2) * h * b.dy
    );
  }
  const point = (t) => ({ x: X(t), y: steerY(t) });
  function path(from, to, type = "steer", morph = 1) {
    return Array.from({ length: 201 }, (_, i) => {
      const t = from + ((to - from) * i) / 200;
      const y =
        type === "base" ? baseY(t) : baseY(t) + morph * (steerY(t) - baseY(t));
      return `${i ? "L" : "M"}${X(t).toFixed(3)},${y.toFixed(3)}`;
    }).join(" ");
  }
  function trainingButton() {
    const stopped = paused || trainingPaused || trainingDone;
    $("#training-play").textContent = stopped ? "▷" : "Ⅱ";
    $("#training-play").setAttribute(
      "aria-label",
      stopped ? "Play training animation" : "Pause training animation",
    );
    $("#training-play").setAttribute("aria-pressed", String(stopped));
  }
  function focusTrainingDiagram(phase, animate = false) {
    if (phase < 0) return;
    const canvas = $(".training-canvas"),
      tabs = $(".training-steps");
    const behavior =
      animate && !paused && !reduced.matches ? "smooth" : "instant";
    if (canvas.scrollWidth > canvas.clientWidth + 1) {
      const focus = [
        0.15,
        0.8,
        onsetLocked,
        0.3,
        priorSample,
        tailSample,
        tailSample,
        0.65,
      ][phase];
      canvas.scrollTo({
        left:
          (X(focus) / 1100) * $("#training-svg").getBoundingClientRect().width -
          canvas.clientWidth * 0.55,
        behavior,
      });
    }
    const selected = $("button.selected", tabs);
    if (selected && tabs.scrollWidth > tabs.clientWidth + 1)
      tabs.scrollTo({
        left:
          selected.offsetLeft -
          tabs.offsetLeft -
          (tabs.clientWidth - selected.offsetWidth) / 2,
        behavior,
      });
  }
  new ResizeObserver(() => focusTrainingDiagram(trainingPhase)).observe(
    $(".training-canvas"),
  );
  function setTrainingPhase(p) {
    if (p === trainingPhase) return;
    trainingPhase = p;
    $("#training-svg").dataset.phase = p;
    $("#vector-base-label").innerHTML =
      `${p === 6 ? "λ" : p === 4 ? "v* = " : ""}v<tspan baseline-shift="super" font-size="11">base</tspan>`;
    $("#vector-pres-label").innerHTML =
      `${p === 6 ? "(1 − λ)" : ""}v<tspan baseline-shift="super" font-size="11">pres</tspan>`;
    $$(".training-steps button").forEach((button) => {
      const selected =
        Number(button.dataset.trainingPhase) === (p === 1 ? 0 : p);
      button.classList.toggle("selected", selected);
      if (selected) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
    });
    focusTrainingDiagram(p, true);
  }
  function seekTraining(phase, hold = false) {
    trainingTime =
      phaseStarts[phase] + (hold ? phaseDurations[phase] * 0.82 : 0);
    trainingPaused = hold;
    trainingDone = false;
    trainingButton();
    renderTraining(trainingTime);
  }
  $$(".training-steps button").forEach((button) =>
    button.addEventListener("click", () =>
      seekTraining(Number(button.dataset.trainingPhase), paused),
    ),
  );
  $("#training-replay").addEventListener("click", () => {
    onset = onsetLocked = 0.6;
    priorSample = 0.34;
    tailSample = 0.84;
    paused = false;
    updateMotionState();
    carouselButton();
    seekTraining(0);
  });
  $("#training-play").addEventListener("click", () => {
    if (paused) {
      paused = false;
      updateMotionState();
      carouselButton();
      trainingPaused = false;
      if (trainingDone) {
        trainingTime = 0;
        trainingDone = false;
      }
    } else if (trainingDone) {
      trainingTime = 0;
      trainingDone = false;
      trainingPaused = false;
    } else trainingPaused = !trainingPaused;
    trainingButton();
  });
  $("#steering-onset").addEventListener("input", (event) => {
    onset = onsetLocked = Number(event.target.value) / 50;
    priorSample = Math.min(priorSample, onset - 0.08);
    tailSample = Math.round((onset + (terminalTime - onset) * 0.6) * 50) / 50;
    seekTraining(3, true);
  });
  $("#sample-another").addEventListener("click", () => {
    const prior = trainingPhase < 5;
    const onsetStep = Math.round(onsetLocked * 50);
    priorSample = (2 + Math.floor(Math.random() * (onsetStep - 3))) / 50;
    tailSample =
      (onsetStep + 1 + Math.floor(Math.random() * (49 - onsetStep))) / 50;
    seekTraining(prior ? 4 : 5, paused);
  });
  function setTrainingCaption(text) {
    const caption = $("#rollout-caption");
    if (caption.textContent === text) return;
    caption.replaceChildren(
      ...text
        .split(/(xₖ|vθ|v\*)/g)
        .map((part, i) =>
          i % 2 ? node("tspan", { class: "training-math" }, part) : part,
        ),
    );
  }
  function renderTraining(time) {
    let p = phaseDurations.findIndex(
      (duration, i) => time < phaseStarts[i] + duration,
    );
    if (p < 0) p = 7;
    const elapsed = time - phaseStarts[p];
    const local = clamp(elapsed / phaseDurations[p]);
    const enter = (phase, delay = 0, duration = 0.65) =>
      smooth((time - phaseStarts[phase] - delay) / duration);
    const exitPhase = (phase, duration = 0.6) =>
      1 -
      smooth(
        (time - phaseStarts[phase] - phaseDurations[phase] + duration) /
          duration,
      );
    const opacity = (id, value) => {
      $(id).style.opacity = String(value);
    };
    setTrainingPhase(p);
    if (p === 2 && !trainingPaused) {
      const u = clamp((local - 0.12) / 0.72);
      const amplitude = Math.min(0.12, onsetLocked - 0.4, 0.9 - onsetLocked);
      onset =
        onsetLocked +
        amplitude * Math.sin(u * Math.PI * 2) * Math.sin(u * Math.PI);
    } else onset = onsetLocked;
    prepareGuidedCurve();
    const inference = enter(7);
    const split = X(onset),
      onsetY = baseY(onset);
    $("#onset-value").textContent = `${Math.round(onset * 50)} / 50`;
    $("#steering-onset").value = Math.round(onset * 50);
    $("#training-progress-fill").style.transform =
      `scaleX(${clamp(time / totalTime)})`;

    attr($("#training-base"), {
      d: path(0, p === 0 ? smooth(local) : 1, "base"),
    });
    opacity("#training-base", 1 - 0.82 * inference);
    opacity("#original-endpoint", enter(0, 2.2, 0.8) * (1 - 0.75 * inference));
    attr($("#training-steered"), {
      d: path(0, 1, "steer", enter(1, 0.2, 2.3)),
    });
    opacity("#training-steered", enter(1));
    opacity("#target-endpoint", enter(1));
    opacity("#training-regions", enter(2, 0.25, 1) * (1 - 0.55 * inference));
    opacity("#training-onset", enter(2) * (1 - 0.75 * inference));
    attr($("#prior-region"), { width: split - 30 });
    attr($("#transition-region"), { x: split, width: 1065 - split });
    attr($("#transition-region-label"), { x: split + 25 });
    attr($("#onset-line"), { x1: split, x2: split });
    attr($("#onset-triangle"), {
      d: `M${split} ${onsetY - 12}L${split + 11} ${onsetY + 8}L${split - 11} ${onsetY + 8}Z`,
    });
    attr($("#onset-label"), { x: split, y: onsetY - 34 });
    if (p >= 3 && $("#training-anchors").dataset.onset !== String(onset)) {
      $("#training-anchors").replaceChildren();
      const anchors = [0];
      for (let t = 0.06; t < onset - 0.001; t += 0.06) anchors.push(t);

      anchors.forEach((t) =>
        $("#training-anchors").append(
          node("circle", {
            cx: X(t),
            cy: baseY(t),
            r: 5,
            fill: "#668f46",
            stroke: "#c6dfb4",
            "stroke-width": 3,
            "data-step": Math.round(t * 50),
          }),
        ),
      );
      $("#training-anchors").dataset.onset = String(onset);
    }
    const anchors = $$("#training-anchors circle");
    anchors.forEach((anchor, i) => {
      anchor.style.opacity =
        enter(3, 0.2 + (i / Math.max(1, anchors.length - 1)) * 2.1, 0.45) *
        (1 - inference);
    });
    const sampling = p >= 4 && p <= 6;
    let sampleAlpha =
      p === 4
        ? enter(4) * exitPhase(4)
        : p === 5
          ? enter(5)
          : p === 6
            ? exitPhase(6)
            : 0;
    opacity("#sample-point", sampleAlpha);
    opacity("#anchor-focus", sampleAlpha);
    opacity("#anchor-halo", p === 4 ? 1 : 0);
    opacity("#anchor-ring", p === 4 ? 1 : 0);
    opacity("#training-vectors", 0);
    opacity(
      "#training-rollout",
      sampling ? sampleAlpha : p === 7 ? inference : 0,
    );
    opacity(
      "#rollout-particle",
      sampling ? sampleAlpha : p === 7 ? inference : 0,
    );
    opacity("#rollout-caption", sampleAlpha);
    opacity("#velocity-mix", p === 6 ? enter(6, 0.3) * sampleAlpha : 0);
    if (sampling) {
      const sample = p === 4 ? Math.min(priorSample, onset - 0.04) : tailSample;
      const start =
        p === 4
          ? Math.max(0, (Math.ceil(sample / 0.06 - 1e-8) - 1) * 0.06)
          : onset;
      const progress =
        p === 6 ? 1 : smooth((elapsed - 0.8) / (p === 4 ? 1.8 : 2.6));
      const q = point(sample),
        r = point(start + (sample - start) * progress);
      $("#training-svg").dataset.sample = sample;
      $("#training-svg").dataset.anchor = start;
      attr($("#training-rollout"), {
        d: path(start, start + (sample - start) * progress),
      });
      attr($("#rollout-particle"), { cx: r.x, cy: r.y });
      attr($("#anchor-halo"), { cx: X(start), cy: baseY(start) });
      attr($("#anchor-ring"), { cx: X(start), cy: baseY(start) });
      attr($("#anchor-label"), { x: X(start), y: baseY(start) + 38 });
      $("#anchor-label").textContent =
        p === 4 ? `Cache ${Math.round(start * 50)}` : "Fixed onset";
      attr($("#sample-halo"), { x: q.x - 18, y: q.y - 18 });
      attr($("#sample-square"), { x: q.x - 8, y: q.y - 8 });
      attr($("#sample-label"), { x: q.x, y: q.y - 48 });
      $("#sample-step").textContent = `k = ${Math.round(sample * 50)}`;
      setTrainingCaption(
        p === 4
          ? progress < 1
            ? "Nearest cache → self-rollout → xₖ"
            : "Match the base velocity at xₖ · gradients here only"
          : p === 5
            ? progress < 1
              ? "Fixed onset → self-rollout → xₖ"
              : "At this reached state: recompute both velocities"
            : "Fit vθ to v* · gradients here only",
      );
      const vectorAlpha =
        p === 6 ? 1 : smooth((elapsed - (p === 4 ? 2.6 : 3.4)) / 0.8);
      opacity("#training-vectors", vectorAlpha * sampleAlpha);
      const lambda = p === 4 ? 1 : blendWeight(sample);
      const base = { x: 870, y: baseVelocityY(sample, q.y) };
      const pres = { x: 870, y: (targetY - q.y) / (1 - sample) };
      const blended = { x: 870, y: lambda * base.y + (1 - lambda) * pres.y };
      const scale = Math.min(
        93 / Math.max(Math.hypot(base.x, base.y), Math.hypot(pres.x, pres.y)),
        (1030 - q.x) / 870,
      );
      const componentMix = p === 6 ? enter(6, 0.2, 1) : 0;
      const baseScale = scale * (1 - componentMix * (1 - lambda));
      const presScale = scale * (1 - componentMix * lambda);
      const targetProgress = p === 6 ? enter(6, 1, 1) : 0;
      const fit =
        p === 4 ? smooth((elapsed - 4) / 2.2) : p === 6 ? enter(6, 3.2, 2) : 0;
      const angle = 0.29 * (1 - fit),
        length = 0.86 + 0.14 * fit;
      const prediction = {
        x: (blended.x * Math.cos(angle) - blended.y * Math.sin(angle)) * length,
        y: (blended.x * Math.sin(angle) + blended.y * Math.cos(angle)) * length,
      };
      function vector(id, v, factor, dx = 8, dy = -9) {
        attr($("#vector-" + id), {
          x1: q.x,
          y1: q.y,
          x2: q.x + v.x * factor,
          y2: q.y + v.y * factor,
        });
        const right = q.x > 820;
        attr($("#vector-" + id + "-label"), {
          x: q.x + v.x * factor + (right ? -6 : dx),
          y: q.y + v.y * factor + dy,
          "text-anchor": right ? "end" : "start",
        });
      }
      vector("base", base, baseScale, 5, -13);
      vector("pres", pres, presScale, 6, 22);
      vector("target", blended, scale * targetProgress, 10, -4);
      vector("prediction", prediction, scale, 5, 27);
      opacity("#vector-base", baseScale > scale * 0.001 ? 1 : 0);
      opacity("#vector-base-label", baseScale > scale * 0.001 ? 1 : 0);
      opacity("#vector-pres", p >= 5 ? 1 : 0);
      opacity("#vector-pres-label", p >= 5 ? 1 : 0);
      opacity("#vector-target", targetProgress);
      opacity("#vector-target-label", smooth((targetProgress - 0.7) / 0.3));
      const predictionAlpha = p === 4 ? 1 : p === 6 ? enter(6, 2.4) : 0;
      opacity("#vector-prediction", predictionAlpha * (1 - 0.75 * fit));
      opacity("#vector-prediction-label", predictionAlpha * (1 - fit));
      const a = {
        x: q.x + prediction.x * scale,
        y: q.y + prediction.y * scale,
      };
      const b = { x: q.x + blended.x * scale, y: q.y + blended.y * scale };
      attr($("#prediction-loss"), {
        d: `M${a.x} ${a.y} Q${(a.x + b.x) / 2 + 13} ${(a.y + b.y) / 2} ${b.x} ${b.y}`,
      });
      opacity("#prediction-loss", predictionAlpha * (1 - fit));
      attr($("#preservation-guide"), {
        x1: q.x,
        y1: q.y,
        x2: 945,
        y2: targetY,
      });
      opacity("#preservation-guide", p >= 5 ? 0.28 : 0);
      attr($("#blend-base-guide"), {
        x1: q.x + lambda * base.x * scale,
        y1: q.y + lambda * base.y * scale,
        x2: b.x,
        y2: b.y,
      });
      attr($("#blend-pres-guide"), {
        x1: q.x + (1 - lambda) * pres.x * scale,
        y1: q.y + (1 - lambda) * pres.y * scale,
        x2: b.x,
        y2: b.y,
      });
      opacity("#blend-guides", p === 6 ? enter(6, 1.2) : 0);
      attr($("#velocity-mix-base"), { width: 170 * lambda });
      $("#velocity-mix-label").textContent =
        `λ = ${lambda.toFixed(2)} · 1 − λ = ${(1 - lambda).toFixed(2)}`;
    } else if (p === 7) {
      const progress = smooth((elapsed - 0.55) / 4.5),
        q = point(progress);
      attr($("#training-rollout"), { d: path(0, progress) });
      attr($("#rollout-particle"), { cx: q.x, cy: q.y });
    }
    $("#sample-another").textContent =
      p >= 5 ? "Sample a tail step ↗" : "Sample a prior step ↗";
  }

  function renderStatic() {
    if (activeChapter === "home") animateHero(7);
    if (scene === 1) {
      frequencySeek = null;
      sceneTime = durations[scene] * 0.85;
    }
    renderScene(durations[scene] * 0.85);
    trainingTime = totalTime;
    trainingDone = true;
    trainingButton();
    renderTraining(totalTime);
  }

  const preload = window.TailSteerPreload;
  preload.register("framework", (tier) => ({ previews: tier === 0 ? ["assets/math-serif.ttf"] : [] }));
  preload.register("overview", (tier) => ({
    previews:
      tier === 0
        ? $$("#home [data-home-icon]").map((im) => im.dataset.homeIcon)
        : $$("#model-links img").map((im) => im.dataset.src),
  }));
  preload.register("curation", (tier) => ({
    previews:
      tier === 0
        ? [
            localCuration.source,
            localCuration.generated,
            "assets/curation-keep_mask.webp?v=a26f0e6bb8e4",
            $("#scene-curation img[data-src*='frozen-base-model']").dataset.src,
          ]
        : ["assets/identity-source.webp", "assets/identity-generated.webp"],
  }));
  let frequencyEntry, terminalEntry;
  preload.register("frequency", async (tier) => {
    if (!frequencyEntry) {
      const res = await fetch(
        "assets/frequency-sequence.json?v=" + frequencyVersions["frequency-sequence.json"],
        { priority: "low" },
      );
      if (!res.ok) throw Error("Frequency sequence unavailable");
      frequencyEntry = (await res.json()).frames;
    }
    const endpoint = frequencyEntry.at(-1);
    const first = paused || carouselPaused ? endpoint : frequencyEntry[0];
    const frames = tier === 0 ? [first] :
      frequencyEntry.filter(frame => [frequencyStops[0], frequencyStops[1], endpoint.step].includes(frame.step));
    return {
      previews: [
        ...frames.flatMap((frame) => [frame.state, frame.error]),
        "assets/frequency-mse.json?v=" + frequencyVersions["frequency-mse.json"],
      ],
    };
  });
  preload.register("terminal", async (tier) => {
    if (!terminalEntry) {
      const res = await fetch("assets/terminal-sequence.json?v=91b34d9ebda4", { priority: "low" });
      if (!res.ok) throw Error("Terminal sequence unavailable");
      terminalEntry = (await res.json()).rows;
    }
    return {
      previews: terminalEntry.flatMap((row) =>
        (tier === 0 ? row.frames.slice(0, 1) : row.frames.slice(1)).map((f) => f.src),
      ),
    };
  });

  renderTraining(0);
  renderScene(0);
  animateHero(0);
  if (paused) renderStatic();
  carouselButton();
  trainingButton();
  openLocationChapter();
  requestAnimationFrame(() => { nav.dataset.ready = ""; });
  let previous = performance.now();
  function tick(now) {
    const dt = Math.min((now - previous) / 1000, 0.08);
    previous = now;
    if (!paused && visible) {
      if (activeChapter === "home") {
        heroTime += dt;
        animateHero(heroTime);
      }
      if (
        activeChapter === "motivation" && motivationInView &&
        !carouselPaused && !terminalFinished() &&
        !curationInspect
      ) {
        if (scene === 1) {
          if (frequencyNear && displayedSnapshot !== null && frequencySeek === null && frequencyRetry.hidden) {
            const next = nextFrequencyStop(displayedSnapshot);
            const limit = next === undefined ? Infinity : frequencyTimeAt(next);
            sceneTime = Math.min(limit, sceneTime + dt * motivationPlaybackRate);
          }
        } else if (scene !== 2 || compositeReady) {
          sceneTime += dt * motivationPlaybackRate;
        }
        if (terminalFinished()) {
          sceneTime = durations[3];
          carouselButton();
        } else if (sceneTime > durations[scene]) selectScene(scene + 1);
        renderScene(sceneTime);
      }
      if (activeChapter === "training" && trainingInView && !trainingPaused && !trainingDone) {
        trainingTime += dt * trainingPlaybackRate;
        if (trainingTime >= totalTime) {
          trainingTime = totalTime;
          trainingDone = true;
          trainingButton();
        }
        renderTraining(trainingTime);
      }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
