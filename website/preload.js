(() => {
  "use strict";
  const images = window.TailSteerImages;
  const sources = new Map();
  const defaultOrder = [
    "generation",
    "guide",
    "editing",
    "frequency",
    "visuals",
    "workflows",
    "preservation",
    "terminal",
    "curation",
    "framework",
    "overview",
  ];
  const routes = {
    home: "overview",
    results: document.getElementById("results").dataset.defaultView,
    "results-generation": "generation",
    "results-single-turn": "editing",
    "results-visuals": "visuals",
    "results-workflows": "workflows",
    "results-preservation": "preservation",
    "results-capabilities": "generation",
    "results-single-turn-scores": "editing",
    practice: "guide",
    training: "framework",
    motivation: "frequency",
    "tab-frequency": "frequency",
    "tab-curation": "curation",
    "tab-terminal": "terminal",
    "tab-drift": "frequency",
  };
  const neighbors = {
    overview: [routes.results, "guide", "editing"],
    generation: ["editing", "visuals", "workflows"],
    editing: ["generation", "visuals", "workflows"],
    visuals: ["preservation", "workflows", "editing"],
    preservation: ["visuals", "workflows"],
    workflows: ["visuals", "preservation"],
    frequency: ["curation", "terminal", "guide"],
    curation: ["terminal", "frequency"],
    terminal: ["curation", "guide"],
    framework: ["guide", "frequency"],
    guide: ["framework", routes.results, "frequency"],
  };
  let owner,
    timer,
    intentTimer,
    idleHandle,
    epoch = 0,
    intent = "",
    pointedGroup,
    phase = "";
  let originalBytes = 0;
  const lowMemory = navigator.deviceMemory && navigator.deviceMemory <= 4;
  const originalBudget = (lowMemory ? 20 : 40) * 1024 * 1024;
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const unique = (values) => [...new Set(values.filter(Boolean))];
  const allowed = () =>
    !document.hidden &&
    !navigator.connection?.saveData &&
    !/^(slow-)?2g$/.test(navigator.connection?.effectiveType || "") &&
    !document.querySelector("dialog[open]");
  function onScreen(el) {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && r.top < innerHeight && r.bottom > 0;
  }
  function currentChapter() {
    return document.getElementById(document.getElementById("main").dataset.chapter);
  }
  function foregroundBusy() {
    if (images.foregroundBusy()) return true;
    return [...document.querySelectorAll(".chapter[data-in-view] img:is([src],[srcset])")]
      .some(img => !img.complete && onScreen(img));
  }
  function contentWidth() {
    const active = currentChapter();
    if (!active) return document.documentElement.clientWidth;
    const cs = getComputedStyle(active);
    return (
      active.clientWidth -
      parseFloat(cs.paddingLeft || 0) -
      parseFloat(cs.paddingRight || 0)
    );
  }
  function groupOf(el) {
    return el?.closest?.("[data-originals]");
  }
  function originalGroups(fallback) {
    const chapter = currentChapter();
    const visible = [
      ...(chapter?.querySelectorAll("[data-originals]") || []),
    ].filter(onScreen);
    const pointed =
      pointedGroup?.isConnected && onScreen(pointedGroup) ? [pointedGroup] : [];
    const read = (el) => JSON.parse(el.dataset.originals);
    return [
      ...pointed.map(read),
      ...visible.slice(0, 1).map(read),
      ...fallback,
      ...visible.slice(1).map(read),
    ];
  }
  function stop() {
    epoch++;
    clearTimeout(timer);
    if (idleHandle !== undefined && window.cancelIdleCallback)
      cancelIdleCallback(idleHandle);
    idleHandle = undefined;
    if (owner) {
      const old = owner;
      queueMicrotask(() => images.cancel(old));
      owner = null;
    }
  }
  function schedule(delay = 1400) {
    stop();
    phase = "";
    if (document.readyState !== "complete" || !allowed()) return;
    const token = epoch;
    timer = setTimeout(() => {
      const start = () => {
        if (token === epoch && allowed()) warm(token);
      };
      if (window.requestIdleCallback)
        idleHandle = requestIdleCallback(start, { timeout: 600 });
      else start();
    }, delay);
  }
  async function warm(token) {
    const batchOwner = {};
    owner = batchOwner;
    const current = () => token === epoch && allowed();
    async function settled() {
      while (current() && foregroundBusy()) await sleep(160);
      return current();
    }
    if (!(await settled())) return;
    const chapter = currentChapter();
    const selected = chapter?.querySelector(".scene-tabs [aria-selected=true], [data-results-pane]:not([hidden])");
    const active = routes[selected?.id || chapter?.id] || "overview";
    const order = unique([
      intent,
      active,
      ...(neighbors[active] || []),
      routes.results,
      ...defaultOrder,
    ]);
    const width = contentWidth();
    const defaults = new Map();
    phase = "previews";
    const parallel = navigator.connection?.effectiveType === "3g" ? 1 : 2;
    const pending = new Set();
    async function queuePreview(url) {
      if (images.warmed(url)) return;
      if (pending.size >= parallel) await Promise.race(pending);
      if (!(await settled()) || images.warmed(url)) return;
      const job = images.warm(url, batchOwner);
      pending.add(job);
      job.then(() => pending.delete(job));
    }

    for (const tier of [0, 1]) {
      const queues = [];
      for (const id of order) {
        if (!(await settled())) return;
        const provider = sources.get(id);
        if (!provider) continue;
        let plan;
        try {
          plan = await provider(tier, width);
        } catch {
          continue;
        }
        if (!current()) return;
        if (plan?.originals?.length) defaults.set(id, plan.originals);
        const urls = unique(plan?.previews || []).filter(
          (url) => !images.warmed(url),
        );
        for (const url of urls.splice(0, 2)) await queuePreview(url);
        if (urls.length) queues.push(urls);
      }
      while (current() && queues.some((urls) => urls.length)) {
        for (const urls of queues)
          for (const url of urls.splice(0, 4)) await queuePreview(url);
      }
      await Promise.all(pending);
    }
    if (!current()) return;
    phase = "originals";

    const slowerConnection = navigator.connection?.effectiveType === "3g";
    await sleep(slowerConnection ? 2200 : 800);
    if (!(await settled())) return;
    const budget = slowerConnection
      ? Math.min(originalBudget, 10 * 1024 * 1024)
      : originalBudget;
    const groups = originalGroups(
      unique([active, intent, ...order])
        .map((id) => defaults.get(id))
        .filter(Boolean),
    );
    const seen = new Set();
    const focusedKey =
      pointedGroup?.isConnected && onScreen(pointedGroup)
        ? JSON.parse(pointedGroup.dataset.originals).join("|")
        : "";
    for (const group of groups) {
      const key = group.join("|");
      if (seen.has(key)) continue;
      seen.add(key);
      const missing = unique(group).filter((url) => !images.warmed(url));
      if (!missing.length) continue;
      if (originalBytes >= budget && key !== focusedKey) break;

      for (const url of missing) {
        if (!(await settled())) return;
        originalBytes += (await images.warm(url, batchOwner, true)) || 0;
      }
    }
    if (current()) phase = "done";
  }
  function destination(el) {
    const nav = el?.closest?.("a[href^='#'],button[role=tab]");
    return nav ? routes[nav.hash?.slice(1) || nav.id] : "";
  }
  function anticipate(event) {
    const group = groupOf(event.target);
    const next = destination(event.target);
    if (group) {
      if (pointedGroup !== group && (phase === "originals" || phase === "done"))
        schedule(700);
      pointedGroup = group;
    }
    if (!next || next === intent) return;
    clearTimeout(intentTimer);
    intentTimer = setTimeout(() => {
      intent = next;
      schedule(120);
    }, 150);
  }
  document.addEventListener("pointerover", anticipate, { passive: true });
  document.addEventListener("focusin", anticipate);
  document.addEventListener("pointerout", (e) => {
    if (destination(e.target) !== destination(e.relatedTarget))
      clearTimeout(intentTimer);
  });
  function navigate() {
    intent = "";
    pointedGroup = null;
    clearTimeout(intentTimer);
    schedule();
  }
  addEventListener("load", () => schedule(), { once: true });
  addEventListener("pageshow", () => schedule());
  addEventListener("pagehide", stop);
  addEventListener("hashchange", navigate);
  let scrollTimer;
  addEventListener(
    "scroll",
    () => {
      if (phase !== "originals" && phase !== "done" && !scrollTimer) return;
      clearTimeout(scrollTimer);
      scrollTimer = setTimeout(() => {
        scrollTimer = undefined;
        pointedGroup = null;
        schedule(700);
      }, 180);
    },
    { passive: true },
  );
  addEventListener("resize", () => schedule(), { passive: true });
  document.addEventListener("visibilitychange", () => schedule());
  navigator.connection?.addEventListener?.("change", () => schedule());
  document.addEventListener("input", () => schedule(), { passive: true });
  document.addEventListener("click", (e) => {
    if (e.target.closest("button,select,a")) schedule();
  });
  const observer = new MutationObserver(navigate);
  document.querySelectorAll("#main,#results,dialog").forEach((el) =>
    observer.observe(el, {
      attributes: true,
      attributeFilter:
        el.tagName === "DIALOG" ? ["open"] : ["data-chapter", "data-view"],
    }),
  );
  window.TailSteerPreload = {
    register(id, provider) {
      sources.set(id, provider);
    },
    group(element, urls) {
      element.dataset.originals = JSON.stringify(urls.filter(Boolean));
    },
  };
})();
