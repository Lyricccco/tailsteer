(() => {
  "use strict";
  const originalRoot = document.currentScript.dataset.originals;
  const jobs = new Map(),
    active = new Set(),
    cache = new Map();
  const warmed = new Set(),
    retired = new Set();
  const decodedLimit = (navigator.deviceMemory && navigator.deviceMemory <= 4 ? 48 : 96) * 1024 * 1024;
  let decodedBytes = 0;
  const pins = new Map();
  const previewBytes = byteCache(16 * 1024 * 1024);
  const originalBytes = byteCache(24 * 1024 * 1024);

  function byteCache(limit) {
    const files = new Map();
    let bytes = 0;
    return {
      has(url) {
        return files.has(url);
      },
      get(url) {
        const blob = files.get(url);
        if (blob) {
          files.delete(url);
          files.set(url, blob);
        }
        return blob;
      },
      add(url, blob) {
        if (files.has(url) || blob.size > limit) return;
        files.set(url, blob);
        bytes += blob.size;
        while (bytes > limit) {
          const first = files.keys().next().value;
          bytes -= files.get(first).size;
          files.delete(first);
        }
      },
    };
  }

  let timer,
    lastForeground = performance.now(),
    pageLoaded = document.readyState === "complete";
  const abortError = () =>
    new DOMException("Image request superseded", "AbortError");
  const priority = (job) =>
    Math.min(...[...job.waiters.values()].map((w) => w.priority));
  const allowIdle = () =>
    pageLoaded &&
    !document.hidden &&
    !navigator.connection?.saveData &&
    !/^(slow-)?2g$/.test(navigator.connection?.effectiveType || "");

  function remember(url, image) {
    cache.set(url, image);
    decodedBytes += 4 * image.naturalWidth * image.naturalHeight;
    trimDecoded(url);
  }
  function trimDecoded(newest) {
    const pinned = new Set([...pins.values()].flat());
    while (cache.size > 1 && (cache.size > 72 || decodedBytes > decodedLimit)) {
      const oldest = [...cache.keys()].find(key => key !== newest && !pinned.has(key));
      if (oldest === undefined) break;
      const evicted = cache.get(oldest);
      decodedBytes -= 4 * evicted.naturalWidth * evicted.naturalHeight;
      retired.add(evicted.src);
      cache.delete(oldest);
    }

    if (!retired.size) return;
    const live = new Set([...document.images].map((im) => im.src));
    for (const src of retired)
      if (!live.has(src)) {
        URL.revokeObjectURL(src);
        retired.delete(src);
      }
  }

  async function run(job) {
    active.add(job);
    job.controller = new AbortController();
    let objectURL;
    try {
      let blob = previewBytes.get(job.url) || originalBytes.get(job.url);
      let transferred = 0;
      if (!blob) {
        const response = await fetch(job.url, {
          signal: job.controller.signal,
          cache: "force-cache",
          priority: priority(job) <= 1 ? "high" : "low",
        });
        if (!response.ok) throw new Error(`Cannot load image (${response.status})`);
        blob = await response.blob();
        transferred = blob.size;
      }
      if (job.controller.signal.aborted) throw abortError();
      const subscribers = [...job.waiters.values()];
      if (subscribers.some(w => w.warm)) {
        const store = subscribers.some(w => w.original) ? originalBytes : previewBytes;
        store.add(job.url, blob);
      }
      warmed.add(job.url);
      if (warmed.size > 2048) warmed.delete(warmed.values().next().value);
      let image;
      if ([...job.waiters.values()].some((w) => !w.warm)) {
        image = new Image();
        objectURL = URL.createObjectURL(blob);
        image.src = objectURL;
        await image.decode();
        if (job.controller.signal.aborted) throw abortError();
        remember(job.url, image);
        objectURL = null;
      }
      if (jobs.get(job.url) === job) jobs.delete(job.url);
      for (const w of job.waiters.values()) w.resolve(w.warm ? transferred : image);
    } catch (error) {
      if (objectURL) URL.revokeObjectURL(objectURL);

      if (error.name !== "AbortError" || !job.waiters.size) {
        if (jobs.get(job.url) === job) jobs.delete(job.url);
        for (const w of job.waiters.values()) w.reject(error);
      }
    } finally {
      active.delete(job);
      job.controller = null;
      if (priority(job) < 3) lastForeground = performance.now();
      pump();
    }
  }

  function pump() {
    clearTimeout(timer);
    const pending = [...jobs.values()]
      .filter((j) => !active.has(j) && j.waiters.size)
      .sort((a, b) => priority(a) - priority(b));
    const first = pending[0];
    if (!first) return;
    if (priority(first) < 3) {
      for (const job of active) {
        if (
          !job.controller?.signal.aborted && priority(job) > priority(first) &&
          (active.size >= 4 || priority(job) === 3)
        ) {
          job.controller?.abort();
          break;
        }
      }
    }
    for (const job of pending) {
      if (active.size >= 4) break;
      if (document.hidden && priority(job) >= 2) break;
      if (priority(job) === 3) {
        const idleLimit = navigator.connection?.effectiveType === "3g" ? 1 : 2;
        if (!allowIdle() || active.size >= idleLimit || [...active].some(job => priority(job) < 3)) break;
        const delay = 800 - (performance.now() - lastForeground);
        if (delay > 0) {
          timer = setTimeout(pump, delay);
          break;
        }
      }
      run(job);
    }
  }

  function request(url, p = 1, owner = "page", warm = false, original = false) {
    if (!url) return Promise.resolve();
    if (warm && (warmed.has(url) || cache.has(url))) return Promise.resolve(0);
    if (cache.has(url)) {
      const image = cache.get(url);
      cache.delete(url);
      cache.set(url, image);
      return Promise.resolve(image);
    }
    let job = jobs.get(url);
    if (!job) {
      job = { url, waiters: new Map() };
      jobs.set(url, job);
    }
    let waiter = job.waiters.get(owner);
    if (waiter) {
      waiter.priority = Math.min(p, waiter.priority);
      waiter.warm &&= warm;
    } else {
      waiter = { priority: p, warm, original };
      waiter.promise = new Promise((resolve, reject) =>
        Object.assign(waiter, { resolve, reject }),
      );
      job.waiters.set(owner, waiter);
    }
    if (p < 3) lastForeground = performance.now();
    queueMicrotask(pump);
    return waiter.promise;
  }

  function cancel(owner) {
    if (pins.delete(owner)) requestAnimationFrame(() => trimDecoded());
    for (const job of jobs.values()) {
      const waiter = job.waiters.get(owner);
      if (!waiter) continue;
      job.waiters.delete(owner);
      waiter.reject(abortError());
      if (!job.waiters.size) {
        jobs.delete(job.url);
        job.controller?.abort();
      }
    }
    pump();
  }
  function assign(element, url, p = 1, owner = element) {
    element.dataset.src = url;
    return request(url, p, owner).then((image) => {
      if (element.isConnected && element.dataset.src === url)
        element.src = image.src;
      return image;
    });
  }

  const baseDirectory = new URL(".", document.baseURI).href;
  function markPainted(img) {
    if (!(img instanceof HTMLImageElement)) return;
    const hasSource = img.hasAttribute("src") || img.hasAttribute("srcset");
    img.toggleAttribute("data-painted", hasSource && img.complete && img.naturalWidth > 0);
    if (img.hasAttribute("data-painted")) {
      img.removeAttribute("data-image-error");
      if (img.currentSrc.startsWith(baseDirectory))
        warmed.add(img.currentSrc.slice(baseDirectory.length));
    }
  }
  document.addEventListener("load", (event) => markPainted(event.target), true);
  document.addEventListener(
    "error",
    (event) => {
      const img = event.target;
      if (!(img instanceof HTMLImageElement)) return;
      img.removeAttribute("data-painted");
      img.setAttribute("data-image-error", "");
    },
    true,
  );
  new MutationObserver((records) => {
    for (const record of records) {
      if (record.type === "attributes") markPainted(record.target);
      else
        for (const node of record.addedNodes) {
          if (node.nodeType !== 1) continue;
          if (node.tagName === "IMG") markPainted(node);
          else if (node.namespaceURI === "http://www.w3.org/1999/xhtml")
            node.querySelectorAll("img").forEach(markPainted);
        }
    }
  }).observe(document.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["src", "srcset"],
  });
  [...document.images].forEach(markPainted);
  function detailState(root, frames, state) {
    for (const frame of frames) frame.dataset.detailState = state;
    root.setAttribute("aria-busy", String(state === "loading"));
    const modal = root.closest("dialog");
    const status = modal.querySelector(".media-status");
    status.textContent =
      state === "loading"
        ? "Loading full-resolution images."
        : state === "error"
          ? "Could not load the full-resolution images."
          : "";
    const controls = modal.querySelector(".rs-zoom,.comparison-zoom");
    if (controls) {
      controls.inert = state !== "ready";
      controls.setAttribute("aria-disabled", String(controls.inert));
    }
  }
  function retryDetail(root, retry) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "media-retry";
    button.textContent = "Retry full-resolution images";
    button.addEventListener(
      "click",
      () => {
        button.remove();
        retry();
      },
      { once: true },
    );
    root.after(button);
  }
  window.TailSteerImages = {
    originalURL: path => originalRoot + path,
    load: request,
    peek: (url) => cache.get(url),
    buffered: (url) => cache.has(url) || previewBytes.has(url) || originalBytes.has(url),
    warmed: (url) => warmed.has(url),
    foregroundBusy: () => [...jobs.values()].some((job) => priority(job) < 3),
    originals(urls, owner) {
      pins.set(owner, urls);
      return Promise.all(urls.map((url) => request(url, 0, owner)));
    },
    assign,
    cancel,
    detailState,
    retryDetail,
    warm: (url, owner, original = false) => request(url, 3, owner, true, original).catch(() => 0),
  };

  addEventListener(
    "load",
    () => {
      pageLoaded = true;
      pump();
    },
    { once: true },
  );
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      for (const job of active) if (priority(job) >= 2) job.controller?.abort();
    } else pump();
  });
})();
