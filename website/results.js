(() => {
  "use strict";
  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => [...root.querySelectorAll(s)];
  const make = (tag, cls, text) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined) el.textContent = text;
    return el;
  };
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const cards = new Set();
  const section = $("#results");
  const defaultView = section.dataset.defaultView;
  const images = window.TailSteerImages;
  const evidenceOwner = {};
  const initialIndex = (data) =>
    Math.max(0, data.turns.indexOf(data.defaultTurn ?? data.turns.at(-1)));
  function modelLabel(tag, text) {
    const el = make(tag, "", text);
    if (text.startsWith("After TailSteer"))
      el.replaceChildren(
        document.createTextNode("After "),
        make("span", "tailsteer-accent", "TailSteer"),
        document.createTextNode(text.slice("After TailSteer".length)),
      );
    return el;
  }
  const quiet = (error) => {
    if (error.name !== "AbortError") console.error(error);
  };
  const modelIds = ["flux2","sensenova","qwen"];
  const linkedModel = new URLSearchParams(location.search).get("model");
  const initialModel = modelIds.includes(linkedModel) ? linkedModel : modelIds[0];
  const catalogs = new Map();
  const sharedPreviews = Object.create(null);
  const requests = new Map();
  let gallery, evidence,
    currentModel = initialModel,
    currentView = defaultView;
  let lastModule = defaultView;
  section.dataset.view = defaultView;
  let dialogCard = null,
    galleryCards = [];
  const dialog = $("#result-comparison-dialog");
  function galleryPreview(url, width) {
    const stem = url.replace("assets/results/", "assets/media/").replace(/\.webp$/, "");
    const path = stem + "-" + width + ".webp";
    return sharedPreviews[path] || path;
  }
  function mediaURL(url, width, full = false) {
    if (!url) return url;
    if (full) {
      const prefix = "assets/results/";
      return url.startsWith(prefix) ? images.originalURL(url.slice(prefix.length)) : url;
    }
    const pixels = width * (window.devicePixelRatio || 1);
    if (pixels <= 152) return galleryPreview(url, 144);
    if (pixels <= 220) return galleryPreview(url, 208);
    if (pixels <= 300) return galleryPreview(url, 288);
    if (url.includes("/evidence/")) return galleryPreview(url, pixels > 690 ? 1120 : 640);
    return url;
  }
  function bestPreview(url, width) {
    if (!url) return url;
    const wanted = mediaURL(url, width);
    const sizes = url.includes("/evidence/") ? [144, 208, 288, 640, 1120] : [144, 208, 288];
    const choices = sizes.map(size => galleryPreview(url, size));
    if (!url.includes("/evidence/")) choices.push(url);
    return choices.slice(choices.indexOf(wanted)).find(images.warmed) || wanted;
  }

  function referenceImage(ref, owner) {
    const width = ref.image.getBoundingClientRect().width || 65;
    const url = bestPreview(ref.url, width);
    images.load(url, 1, owner).then(im => { if (ref.image.isConnected) ref.image.src = im.src; }).catch(quiet);
  }
  const cardObserver = new IntersectionObserver((entries) => {
    for (const {isIntersecting, target} of entries) {
      if (!isIntersecting || !section.hasAttribute("data-in-view") || currentView !== "visuals") continue;
      const state = target.resultState;
      cardObserver.unobserve(target);
      const upgrade = state.ready && state.images.some((img,i) => {
        if (!img || !state.widths) return false;
        const w = img.parentElement.getBoundingClientRect().width;
        const url = state.columns[i].frames[state.index];
        return w > state.widths[i] && mediaURL(url,w) !== mediaURL(url,state.widths[i]);
      });
      if ((!state.ready || upgrade) && !state.loading) setTurn(state,state.index,1);
      for (const ref of state.references) referenceImage(ref, state.referenceOwner);
    }
  }, {rootMargin:"70px 0px"});
  function frameColumns(state) {
    return [...state.columns, ...(state.guide ? [state.guide] : [])];
  }

  function updateTurnLabel(state) {
    const turn = state.data.turns[state.index];
    state.output.replaceChildren(
      make("b", "", `Turn ${turn}`),
      document.createTextNode(` / ${state.data.turns.at(-1)}`),
    );
    const raw = state.data.prompts?.[state.index] || "";
    state.prompt.textContent = state.expanded ? raw : state.data.shortPrompts?.[state.index] || raw;
    state.prompt.title = raw;
    if (state.expanded)
      state.prompt.dataset.label =
        state.data.promptLabel ||
        (state.data.kind === "t2i" ? "Prompt" : `Prompt · Turn ${turn}`);
    state.range.setAttribute(
      "aria-valuetext",
      `Turn ${turn} of ${state.data.turns.at(-1)}`,
    );
    state.range.style.setProperty(
      "--turn-progress",
      `${(state.index / Math.max(1, state.data.turns.length - 1)) * 100}%`,
    );
    state.element.dataset.turn = turn;
  }
  async function setTurn(state, index, priority = 0) {
    index = Math.max(0, Math.min(state.data.turns.length - 1, index));
    if (state.loading && state.pendingIndex === index) return;
    const request = ++state.request;
    images.cancel(state);
    state.pendingIndex = index;
    state.loading = true;
    state.element.setAttribute("aria-busy", "true");
    state.range.value = index;
    state.output.textContent = state.expanded
      ? "Turn " + state.data.turns[index]
      : `Loading ${state.data.turns[index]}…`;
    state.element.querySelector(".media-retry")?.remove();
    const columns = frameColumns(state);
    const logical = columns.map((col) => col.frames[index]);
    const targets = [...state.images, ...(state.guide ? [state.guideImages[0]] : [])];
    const widths = targets.map((img) => img?.parentElement.getBoundingClientRect().width || 144);
    const current = () => cards.has(state) && request === state.request;
    function show(sources, full) {
      if (!current()) return;
      state.index = index;
      state.ready = true;
      state.images.forEach((img, i) => {
        if (!img) return;
        img.dataset.src = logical[i];
        img.src = sources[i];
        img.alt = state.columns[i].label + ", " + state.data.title + ", turn " + state.data.turns[index];
      });
      for (const img of state.guideImages) {
        img.dataset.src = logical.at(-1);
        img.src = sources.at(-1);
      }
      if (!full) {
        state.element.dataset.resolution = "preview";
        window.TailSteerPreload.group(
          state.frames,
          logical.map((url) => mediaURL(url, 0, true)),
        );
      }
      updateTurnLabel(state);
      if (state.expanded) {
        $("#comparison-size-note").hidden = !logical.some((url) =>
          gallery?.archivedFrames?.includes(url),
        );
      }
    }
    try {
      let loaded;
      if (state.expanded) {
        const visible = [...section.querySelectorAll("img[data-src][src]")];
        const placeholders = [...state.images, ...state.guideImages].filter(Boolean);
        for (const img of placeholders) {
          const i = state.images.indexOf(img);
          const url = i >= 0 ? logical[i] : logical.at(-1);
          const matching = visible.find(
            (candidate) => candidate.dataset.src === url && candidate.naturalWidth,
          );
          if (matching) img.src = matching.currentSrc || matching.src;
          else if (img.dataset.src !== url) img.removeAttribute("src");
          img.dataset.src = url;
        }
        contacts.clear();
        state.element.dataset.resolution = "loading";
        images.detailState(
          state.frames,
          placeholders.map((img) => img.parentElement),
          "loading",
        );
        loaded = await images.originals(
          logical.map((url) => mediaURL(url, 0, true)),
          state,
        );
      } else {
        const targets = logical.map((url, i) => bestPreview(url, widths[i]));
        const warm = logical.map((url, i) => {
          if (!url) return null;
          const smaller = [288, 208, 144].map(size => galleryPreview(url, size));
          return [targets[i], url, ...smaller].find(images.buffered);
        });
        if (
          warm.every((preview, i) => preview || !logical[i]) &&
          warm.some((url, i) => url !== targets[i])
        ) {
          const early = await Promise.all(warm.map((url) => images.load(url, priority, state)));
          if (!current()) return;
          show(
            early.map((img) => img?.src),
            false,
          );
        }
        loaded = await Promise.all(targets.map((url) => images.load(url, priority, state)));
      }
      if (current()) {
        state.widths = widths;
        show(
          loaded.map((im) => im?.src),
          state.expanded,
        );
        if (state.expanded) {
          const all = [...state.images, ...state.guideImages].filter(Boolean);
          await Promise.all(all.map((img) => img.decode()));
          if (current()) {
            state.element.dataset.resolution = "full";
            images.detailState(
              state.frames,
              all.map((img) => img.parentElement),
              "ready",
            );
          }
        }
      }
    } catch (error) {
      if (request !== state.request || error.name === "AbortError") return;
      if (state.expanded) {
        images.cancel(state);
        state.element.dataset.resolution = "error";
        const frames = [...state.images, ...state.guideImages]
          .filter(Boolean)
          .map((img) => img.parentElement);
        images.detailState(state.frames, frames, "error");
        images.retryDetail(state.frames, () => setTurn(state, index, 0));
      } else {
        state.range.value = state.index;
        state.output.textContent = "Could not load";
      }
    } finally {
      if (request === state.request) {
        state.loading = false;
        state.element.removeAttribute("aria-busy");
      }
    }
  }

  function createCard(data, expanded = false, firstIndex = initialIndex(data)) {
    const element = make(
      "article",
      `result-card${data.featured ? " featured" : ""}`,
    );
    element.dataset.kind = data.kind;
    if (!expanded) element.dataset.case = data.id;
    element.setAttribute("aria-label", data.title);
    const state = {
      data,
      element,
      index: firstIndex,
      expanded,
      loading: false,
      request: 0,
      images: [],
      guideImages: [],
      ready: false,
      references: [],
      referenceOwner: {},
      columns: data.columns.filter((col) =>
        data.kind === "single"
          ? col.role !== "input"
          : ["skeleton", "people", "objects"].includes(data.kind)
            ? col.role !== "reference"
            : true,
      ),
      guide:
        data.kind === "skeleton"
          ? data.columns.find((col) => col.role === "reference")
          : null,
    };
    if (!state.columns.length) state.columns = data.columns;
    cards.add(state);
    element.resultState = state;
    const frames = make("div", "comparison-frames");
    frames.style.setProperty("--columns", state.columns.length);
    if (data.kind === "preservation")
      frames.style.setProperty(
        "--comparison-aspects",
        state.columns.map((c) => `${c.aspect}fr`).join(" "),
      );
    state.frames = frames;
    state.columns.forEach((col) => {
      const figure = make("figure", "comparison-frame");
      figure.dataset.role = col.role;
      if (col.role === "reference" && data.referenceDescription)
        figure.title = data.referenceDescription;
      figure.append(modelLabel("figcaption", col.label));
      const button = make(expanded ? "div" : "button", "comparison-image");
      if (!expanded) {
        button.setAttribute(
          "aria-label",
          `Enlarge ${col.label}, ${data.title}`,
        );
        button.addEventListener("click", () => {
          openComparison(data, state.index);
        });
      }
      if (col.frames[firstIndex]) {
        const image = make("img", "result-photo");
        image.dataset.src = col.frames[firstIndex];
        image.loading = "eager";
        image.decoding = "async";
        image.alt = `${col.label}, ${data.title}, turn ${data.turns[firstIndex]}`;
        if (expanded) {
          const known = col.aspect || data.aspect || 1;
          button.style.setProperty("--frame-aspect",String(known));
          image.style.aspectRatio = "auto " + known;
        }
        button.append(image);
        state.images.push(image);
      } else {
        button.append(make("span", "missing-frame", "Result unavailable"));
        state.images.push(null);
      }
      figure.append(button);
      if (state.guide) figure.append(guideButton());
      frames.append(figure);
    });
    function guideButton() {
      const button = make("button", "result-guide");
      button.type = "button";
      button.setAttribute("aria-label", "Enlarge pose guide for " + data.title);
      const image = make("img");
      image.alt = "Pose guide";
      image.dataset.src = state.guide.frames[firstIndex];
      button.append(image);
      state.guideImages.push(image);
      button.addEventListener("click", () => openReference(state.guide.frames[state.index], "Pose guide"));
      return button;
    }
    element.append(frames);
    const controls = make("div", "result-turnbar");
    const inputs = data.referenceImages || [];
    if (inputs.length) {
      const references = make("div", "result-references");
      references.setAttribute("aria-label", "Reference people and objects");
      for (const ref of inputs) {
        const button = make("button");
        button.setAttribute("aria-label", `Enlarge reference: ${ref.label}`);
        const image = make("img");
        image.dataset.src = ref.src;
        state.references.push({ image, url: ref.src });
        image.alt = ref.label;
        image.loading = "lazy";
        button.append(image);
        button.addEventListener("click", () =>
          openReference(ref.src, ref.label),
        );
        references.append(button);
      }
      element.append(references);
    }
    state.range = make("input");
    state.range.type = "range";
    state.range.min = 0;
    state.range.max = data.turns.length - 1;
    state.range.step = 1;
    state.range.value = firstIndex;
    state.range.setAttribute("aria-label", `Editing turn for ${data.title}`);
    state.range.addEventListener("input", () => {
      const index = Number(state.range.value);
      setTurn(state, index);
    });
    state.output = make("output");
    controls.append(state.range, state.output);
    if (data.turns.length > 1) element.append(controls);
    state.prompt = make("p", "result-prompt");
    if (data.kind === "single" && !expanded) element.insertBefore(state.prompt, controls);
    if (expanded && data.prompts?.some(Boolean)) element.append(state.prompt);
    updateTurnLabel(state);
    if (!expanded) cardObserver.observe(element);
    return state;
  }
  function openReference(src, title) {
    const source = [...document.querySelectorAll("img[data-src]")].find(im => im.dataset.src === src && im.naturalWidth);
    openComparison(
      {
        id: src,
        aspect: source ? source.naturalWidth / source.naturalHeight : 1,
        title,
        turns: [0],
        columns: [{ label: title, role: "reference", frames: [src] }],
        prompts: [],
        kind: "reference",
      },
      0,
    );
  }
  function removeCard(state) {
    cards.delete(state);
    cardObserver.unobserve(state.element);
    state.request++;
    images.cancel(state);
    images.cancel(state.referenceOwner);
  }
  function openComparison(data, index) {
    if (dialogCard) removeCard(dialogCard);
    resetScale();
    $("#comparison-size-note").hidden = true;
    dialogCard = createCard(data, true, index);
    $("#comparison-dialog-content").replaceChildren(dialogCard.element);
    if (!dialog.open) dialog.showModal();
    setTurn(dialogCard, index, 0);
    for (const ref of dialogCard.references) referenceImage(ref, dialogCard.referenceOwner);
    document.body.classList.add("comparison-open");
    $(".comparison-dialog-close").focus();
  }
  let scale = 1, offsetX = 0, offsetY = 0;
  const contacts = new Map();
  function scaleAt(next, x=0, y=0, dx=0, dy=0) {
    next = Math.max(1, Math.min(8, next));
    const limit=(next-1)/2;
    offsetX=Math.max(-limit,Math.min(limit,x-(x-offsetX)*next/scale+dx));
    offsetY=Math.max(-limit,Math.min(limit,y-(y-offsetY)*next/scale+dy));
    scale=next;
    dialog.style.setProperty("--image-scale", String(scale));
    dialog.style.setProperty("--image-x", (offsetX*100)+"%");
    dialog.style.setProperty("--image-y", (offsetY*100)+"%");
    dialog.dataset.zoomed=String(scale>1);
    $('[data-scale="out"]',dialog).disabled=scale<=1;
    $('[data-scale="in"]',dialog).disabled=scale>=8;
    $('[data-scale="reset"]',dialog).textContent=Math.round(scale*100)+"%";
  }
  function resetScale() { contacts.clear(); scaleAt(1); }
  for(const button of $$("[data-scale]",dialog)) button.onclick=()=>{
    scaleAt(button.dataset.scale==="reset"?1:scale*(button.dataset.scale==="in"?1.5:1/1.5));
  };
  dialog.addEventListener("wheel", event=>{
    const image=event.target.closest(".comparison-image");
    if(!image || image.dataset.detailState !== "ready") return;
    event.preventDefault();
    const r=image.getBoundingClientRect();
    scaleAt(scale*Math.exp(-event.deltaY*(event.deltaMode===1?.044:.002)),
      (event.clientX-r.left)/r.width-.5,(event.clientY-r.top)/r.height-.5);
  },{passive:false});
  dialog.addEventListener("pointerdown", event=>{
    const image=event.target.closest(".comparison-image");
    if(!image || image.dataset.detailState !== "ready" || event.button!==0) return;
    contacts.set(event.pointerId,[event.clientX,event.clientY]);
    image.setPointerCapture(event.pointerId);
  });
  dialog.addEventListener("pointermove", event=>{
    if(!contacts.has(event.pointerId)) return;
    const image=event.target.closest(".comparison-image");
    if(!image) return;
    const r=image.getBoundingClientRect(), last=contacts.get(event.pointerId);
    const point=[event.clientX,event.clientY];
    if(contacts.size===2){
      const other=[...contacts.entries()].find(([id])=>id!==event.pointerId)[1];
      const oldGap=Math.hypot(last[0]-other[0],last[1]-other[1]);
      const gap=Math.hypot(point[0]-other[0],point[1]-other[1]);
      if(oldGap>0) scaleAt(scale*gap/oldGap,(other[0]-r.left)/r.width-.5,(other[1]-r.top)/r.height-.5);
    } else {
      scaleAt(scale,0,0,(point[0]-last[0])/r.width,(point[1]-last[1])/r.height);
    }
    contacts.set(event.pointerId,point);
  });
  for(const name of ["pointerup","pointercancel","lostpointercapture"]) dialog.addEventListener(name,e=>contacts.delete(e.pointerId));
  dialog.addEventListener("dragstart", e=>{if(e.target.matches("img")) e.preventDefault();});
  $(".comparison-dialog-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {
      const r = dialog.getBoundingClientRect();
      if (
        event.clientX < r.left ||
        event.clientX > r.right ||
        event.clientY < r.top ||
        event.clientY > r.bottom
      )
        dialog.close();
    }
  });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    if (dialogCard) removeCard(dialogCard);
    dialogCard = null;
    $("#comparison-dialog-content").replaceChildren();
    contacts.clear();
    document.body.classList.remove("comparison-open");
  });

  function splitAspects(state) {
    return [
      state.columns.find((c) => c.role === "tailsteer"),
      ...state.columns.filter((c) => c.role !== "tailsteer"),
    ].map((c) => c.aspect || 1);
  }
  function mosaicTrees(states, promptHeight) {
    const gap = 7,
      memo = new Map();
    function trees(mask) {
      if (memo.has(mask)) return memo.get(mask);
      const ids = states.map((_, i) => i).filter((i) => mask & (1 << i));
      const result = [];
      if (ids.length === 1) {
        const state = states[ids[0]];
        const ratios = state.columns.map((c) => c.aspect || 1);
        const split = ratios.length === 3 ? splitAspects(state) : [];
        const chrome =
          20 +
          (state.data.kind === "single" ? promptHeight : 0) +
          (state.data.referenceImages?.length ? 35 : 0);
        for (const mode of ratios.length === 3
          ? ["row", "column", "split"]
          : ["row", "column"]) {
          const aspect =
            mode === "row"
              ? ratios.reduce((a, b) => a + b, 0)
              : mode === "column"
                ? 1 / ratios.reduce((a, b) => a + 1 / b, 0)
                : split[0] + 1 / (1 / split[1] + 1 / split[2]);
          result.push({ state, mode, a: 1 / aspect, b: chrome, c: 0, cuts: 0 });
        }
      } else {
        const first = mask & -mask;
        for (let left = (mask - 1) & mask; left; left = (left - 1) & mask) {
          const right = mask ^ left;
          if (!(left & first) || !right) continue;
          for (const p of trees(left))
            for (const q of trees(right)) {
              result.push({
                p,
                q,
                axis: "y",
                a: p.a + q.a,
                b: p.b + q.b + gap,
                c: p.c + q.c,
                cuts: p.cuts | q.cuts | 1,
              });
              const a = 1 / (1 / p.a + 1 / q.a);
              result.push({
                p,
                q,
                axis: "x",
                a,
                b: a * (p.b / p.a + q.b / q.a),
                c: a * (p.c / p.a + q.c / q.a - gap),
                cuts: p.cuts | q.cuts | 2,
              });
            }
        }
      }

      const candidates =
        states.length > 4 && result.length > 128
          ? compactMosaics(result, ids.length)
          : result;
      memo.set(mask, candidates);
      return candidates;
    }
    return trees((1 << states.length) - 1);
  }
  function compactMosaics(trees, count) {
    const shapes = new Map();
    for (const tree of trees) {
      const height = tree.a * 600 + tree.b + tree.c;
      const rects = mosaicRects(tree, 600, height, 1);
      const score = rects.reduce(
        (sum, r) =>
          sum +
          Math.abs(Math.log((r.width * r.height * count) / (600 * height))),
        0,
      );
      const key = `${Math.round(Math.log(tree.a) * 24)}:${Math.round(tree.b / 16)}:${tree.cuts}`;
      if (!shapes.has(key) || score < shapes.get(key).score)
        shapes.set(key, { tree, score });
    }
    const diverse = [...shapes.values()].sort((p, q) => p.tree.a - q.tree.a);
    const stride = Math.max(1, diverse.length / 128);
    return Array.from(
      { length: Math.min(128, diverse.length) },
      (_, i) => diverse[Math.floor(i * stride)].tree,
    );
  }
  function mosaicRects(tree, width, height, scale, x = 0, y = 0, result = []) {
    if (tree.state) result.push({ ...tree, x, y, width, height });
    else if (tree.axis === "y") {
      const h = scale * (tree.p.a * width + tree.p.c) + tree.p.b;
      mosaicRects(tree.p, width, h, scale, x, y, result);
      mosaicRects(tree.q, width, height - h - 7, scale, x, y + h + 7, result);
    } else {
      const w = (height - tree.p.b - scale * tree.p.c) / (scale * tree.p.a);
      mosaicRects(tree.p, w, height, scale, x, y, result);
      mosaicRects(tree.q, width - w - 7, height, scale, x + w + 7, y, result);
    }
    return result;
  }
  function packMosaic(list) {

    const layoutScale = parseFloat(getComputedStyle(document.documentElement).fontSize) / 16;
    const width = list.clientWidth / layoutScale,
      height = list.clientHeight / layoutScale;
    if (!width || !height) return;
    const prompt = list.querySelector(".result-prompt");
    const promptHeight = prompt ? Math.round(prompt.getBoundingClientRect().height / layoutScale) : 0;
    if (list.mosaicPromptHeight !== promptHeight) {
      list.mosaicPromptHeight = promptHeight;
      list.mosaicTrees = mosaicTrees(
        [...list.children].map((el) => el.resultState),
        promptHeight,
      );
    }
    let best,
      bestScore = Infinity;
    for (const tree of list.mosaicTrees) {
      const scale = (height - tree.b) / (tree.a * width + tree.c);
      if (scale <= 0) continue;
      const rects = mosaicRects(tree, width, height, scale);
      let score = 24 * Math.abs(Math.log(scale)) + (tree.cuts === 3 ? 0 : 1);
      for (const r of rects) {
        const count = r.state.columns.length;
        const iw =
          r.width / (r.mode === "row" ? count : r.mode === "split" ? 3 : 1);
        const ih =
          (r.height - r.b) /
          (r.mode === "row" ? 1 : r.mode === "split" ? 2 : count);
        const area = (r.width * r.height) / (width * height);
        if (iw < 48 || ih < 40 || r.width < 72 || area < 0.09) {
          score = Infinity;
          break;
        }
        score += 2 * Math.abs(Math.log(area * list.children.length));
        score += Math.max(0, 80 - iw) / 30 + Math.max(0, 80 - ih) / 30;
        if (r.state.data.featured) score += 30 * Math.max(0, 0.34 - area);
      }
      if (score < bestScore) {
        bestScore = score;
        best = rects;
      }
    }
    if (!best) {
      delete list.dataset.packed;
      return;
    }
    for (const r of best) {
      const { element, frames, columns } = r.state;
      Object.assign(element.style, {
        left: `${r.x * layoutScale}px`,
        top: `${r.y * layoutScale}px`,
        width: `${r.width * layoutScale}px`,
        height: `${r.height * layoutScale}px`,
      });
      element.dataset.arrangement = r.mode;
      const ratios = columns.map((c) => c.aspect || 1);
      if (r.mode === "split") {
        const [main, upper, lower] = splitAspects(r.state);
        frames.style.gridTemplateColumns = `${main}fr ${1 / (1 / upper + 1 / lower)}fr`;
        frames.style.gridTemplateRows = `${1 / upper}fr ${1 / lower}fr`;
      } else {
        frames.style.gridTemplateColumns =
          r.mode === "row" ? ratios.map((r) => `${r}fr`).join(" ") : "1fr";
        frames.style.gridTemplateRows =
          r.mode === "column"
            ? ratios.map((r) => `${1 / r}fr`).join(" ")
            : "1fr";
      }
    }
    list.dataset.packed = "true";
  }

  const mosaicObserver = new ResizeObserver(entries => {
    for (const {target} of entries) {
      packMosaic(target);
      for (const card of $$(".result-card",target)) cardObserver.observe(card);
    }
  });
  function renderGallery() {
    mosaicObserver.disconnect();
    for (const state of galleryCards) removeCard(state);
    galleryCards = [];
    const model = gallery;
    const lanes = ["single", "multi"].map(kind => {
      const lane = make("section", "result-lane");
      lane.dataset.kind = kind;
      const title = kind === "single" ? "Single-input" : "Multi-input";
      const header = make("header", "result-lane-heading");
      header.append(make("h3", "", title));
      const list = make("div", "result-case-list");
      list.id = "rs-examples-" + kind;
      list.style.setProperty("--case-count", model[kind].length);
      for (const data of model[kind]) {
        const state = createCard(data);
        galleryCards.push(state);
        list.append(state.element);
      }
      lane.append(header, list);
      return lane;
    });
    const container = $("#results-gallery");
    container.replaceChildren(...lanes);
    container.dataset.model = currentModel;
    container.setAttribute("aria-busy", "false");
    container.inert = false;
    for (const list of $$(".result-case-list", container)) mosaicObserver.observe(list);
  }

  const viewIds = {
    generation: "results-generation", editing: "results-single-turn", visuals: "results-visuals",
    workflows: "results-workflows", capabilities: "results-capabilities",
    editingScores: "results-single-turn-scores", preservation: "results-preservation",
  };
  const scoreParents = {capabilities: "generation", editingScores: "editing"};
  function selectView(view) {
    const scoreParent = scoreParents[view];
    const parent = scoreParent || view;
    if (view === currentView && parent === lastModule) return;
    const paneView = scoreParent || view;
    const sameToolbar = (scoreParents[currentView] || currentView) === paneView;
    currentView = view;
    lastModule = parent;
    section.dataset.view = view;
    for (const panel of $$("[data-results-pane]")) {
      panel.hidden = panel.dataset.resultsPane !== paneView;
      panel.getAnimations().forEach(animation => animation.cancel());
    }
    for (const link of $$("[data-module-link]")) {
      if (link.dataset.moduleLink === parent) link.setAttribute("aria-current", parent === view ? "page" : "location");
      else link.removeAttribute("aria-current");
    }
    for (const [key, host] of Object.entries(scoreParents)) {
      const pane = document.getElementById(viewIds[host]);
      const open = view === key;
      $(".rs-study-images", pane).hidden = open;
      $(".rs-benchmarks", pane).hidden = !open;
      const link = $("[data-score-toggle]", pane);
      link.href = "#" + viewIds[open ? host : key];
      link.setAttribute("aria-expanded", String(open));
      link.firstChild.textContent = open ? "Image results " : "Benchmark scores ";
      $("span", link).textContent = open ? "↶" : "↗";
    }
    const pane = document.getElementById(viewIds[paneView]);
    if (!sameToolbar && !reduced.matches) pane.animate([{opacity:0}, {opacity:1}], {duration:180, easing:"ease-out"});
    requestAnimationFrame(hydrateEvidence);
  }

  function navigateView(view) {
    selectView(view);
    const hash = "#" + viewIds[view];
    if (location.hash !== hash) history.pushState(null, "", hash);
    if (document.activeElement?.closest("[hidden]")) {
      $('[data-module-link="' + lastModule + '"]').focus({preventScroll:true});
    }
  }
  for (const link of $$(".rs-index a, [data-score-toggle]")) {
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.shiftKey || event.altKey || event.metaKey || event.button !== 0) return;

      if (section.closest("main").dataset.chapter !== section.id) return;
      event.preventDefault();
      const view = Object.keys(viewIds).find(key => "#" + viewIds[key] === link.hash);
      if (view) navigateView(view);
    });
  }

  const evidenceDialog = $("#results-evidence-dialog");
  $$("[data-evidence-details]").forEach((button) =>
    button.addEventListener("click", () => {
      const protocol = button.dataset.evidenceDetails === "protocol";
      $("#evidence-dialog-title").textContent = protocol
        ? "Evaluation protocol"
        : "General multi-turn editing";
      $("#preservation-protocol-details").hidden = !protocol;
      $("#general-scores").hidden = protocol;
      evidenceDialog.showModal();
      document.body.classList.add("comparison-open");
    }),
  );
  $(".evidence-dialog-close").addEventListener("click", () =>
    evidenceDialog.close(),
  );
  evidenceDialog.addEventListener("close", () =>
    document.body.classList.remove("comparison-open"),
  );
  function selectModel(id) {
    currentModel = id;
    const container = $("#results-gallery");
    container.setAttribute("aria-busy", "true");
    container.inert = true;
    for (const state of galleryCards) { images.cancel(state); images.cancel(state.referenceOwner); }
    $$("[data-result-model]").forEach((b) => {
      const active = b.dataset.resultModel === id;
      b.setAttribute("aria-pressed", String(active));
    });
    syncResults();
  }
  function stepModel(delta) {
    selectModel(modelIds[(modelIds.indexOf(currentModel) + delta + modelIds.length) % modelIds.length]);
  }
  $$("[data-result-model]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.resultModel === currentModel));
    button.addEventListener("click", () => {
      if (currentModel !== button.dataset.resultModel) selectModel(button.dataset.resultModel);
    });
    button.addEventListener("keydown", (event) => {
      if (["ArrowLeft", "ArrowRight"].includes(event.key)) {
        event.preventDefault();
        stepModel(event.key === "ArrowLeft" ? -1 : 1);
        $(`[data-result-model="${currentModel}"]`).focus();
      }
    });
  });
  const metricData = (id) => evidence.metrics.find((m) => m.id === id);
  const format = (value, definition) =>
    Number.isFinite(value) ? value.toFixed(definition.decimals) : "—";
  function paperScoreTable(model, metrics, general = false) {
    const table = make("table", "rs-score-table rs-ap-table");
    const caption = table.createCaption();
    caption.append(make("strong", "", general ? model.label : "Add & Preserve scores"));
    if (general) caption.append(make("span", "", "MSE-Bench · five edits and EdiVal · three edits"));
    const header = table.createTHead().insertRow();
    for (const label of ["Method", "Onset kₛ", ...metrics.map(m =>
      (m.tableLabel || m.label) + (m.unit === "%" ? " (%)" : m.unit === "dB" ? " (dB)" : "") +
      (m.direction === "up" ? " ↑" : " ↓"))]) {
      const th = make("th", "", label);
      th.scope = "col";
      header.append(th);
    }
    const rows = [...model.preservation.paperRows, {
      method: "GPT-Image-2.5 Sunburst", onset: null, values: general ? evidence.api.general : evidence.api.preservation,
    }];
    let body, methodHeader;
    for (const item of rows) {
      const isNew = methodHeader?.textContent !== item.method;
      if (isNew) body = table.createTBody();
      const row = body.insertRow();
      row.dataset.method = item.method;
      if (isNew) {
        methodHeader = make("th", "", item.method);
        methodHeader.scope = "rowgroup";
        row.append(methodHeader);
      } else {
        methodHeader.rowSpan++;
      }
      row.append(make("td", "rs-onset", item.onset ?? "—"));
      for (const metric of metrics) {
        const cell = row.insertCell();
        cell.dataset.metric = metric.id;
        cell.textContent = format(item.values[metric.id], metric);
      }
    }
    return table;
  }
  function imagePair(data) {
    const grid = make("div", "evidence-pair comparison-frames");
    window.TailSteerPreload.group(grid,data.columns.map(col=>mediaURL(col.frames[0],0,true)));
    grid.style.setProperty("--columns", data.columns.length);
    if (data.kind === "preservation")
      grid.style.gridTemplateColumns = data.columns
        .map((c) => `${c.aspect}fr`)
        .join(" ");
    for (const col of data.columns) {
      const fig = make("figure", "comparison-frame");
      fig.dataset.role = col.role;
      const button = make("button", "comparison-image");
      button.type = "button";
      button.setAttribute("aria-label", `Enlarge ${data.title}: ${col.label}`);
      const image = make("img", "evidence-photo");
      image.alt = `${data.title}, ${col.label}`;
      image.dataset.src = col.frames[0];
      image.decoding = "async";
      button.append(image);
      button.addEventListener("click", () => openComparison(data, 0));
      fig.append(modelLabel("figcaption", col.label), button);
      grid.append(fig);
    }
    return grid;
  }
  const curveStyles = [
    {id:"base", name:"Base model", color:"#62718a"},
    {id:"api", name:"GPT-Image-2.5 Sunburst", color:"#a76a3e"},
    {id:"tailsteer", name:"After TailSteer", color:"#692568"},
  ];
  let benchModel = initialModel;

  function hydrateEvidence() {
    if (currentView !== "preservation" || !section.hasAttribute("data-in-view")) {
      images.cancel(evidenceOwner);
      return;
    }
    for (const img of $$("#preservation-examples .evidence-photo")) {
      evidenceObserver.observe(img);
    }
  }
  const evidenceObserver = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (!isIntersecting || !section.hasAttribute("data-in-view") || currentView !== "preservation") continue;
      evidenceObserver.unobserve(target);
      const width = target.parentElement.getBoundingClientRect().width;
      if (target.naturalWidth >= width * devicePixelRatio) continue;
      const src = bestPreview(target.dataset.src, width);
      if (src === target.dataset.preview) continue;
      target.dataset.preview = src;
      images.load(src, 1, evidenceOwner).then(im => {
        if (target.isConnected && target.dataset.preview === src) target.src = im.src;
      }).catch(error => {
        if (target.dataset.preview === src) delete target.dataset.preview;
        quiet(error);
      });
    }
  }, {rootMargin:"100px 0px"});
  new ResizeObserver(([entry]) => {
    if (entry.contentRect.width) hydrateEvidence();
  }).observe($("#preservation-examples"));
  function selectBenchModel(id) {
    const model = evidence.models.find(item => item.id === id);
    benchModel = id;
    evidenceObserver.disconnect();
    images.cancel(evidenceOwner);
    for (const button of $$("[data-bench-model]")) {
      button.setAttribute("aria-pressed", String(button.dataset.benchModel === id));
    }
    $("#preservation-onset").textContent = "TailSteer onset kₛ = " + model.onset;
    const charts = $("#preservation-charts");
    charts.dataset.model = id;
    const metrics = ["psnr", "ssim", "lpips"];
    charts.replaceChildren(...metrics.map(metric => curveChart(model, metric)));
    $("#preservation-scores").replaceChildren(paperScoreTable(model, ["coa", ...metrics].map(metricData)));
    const ex = evidence.examples.find(item => item.modelId === id);
    $("#preservation-example-title").textContent = "Turn " + ex.turn + " · " + ex.label;
    $("#preservation-examples").replaceChildren(imagePair({
      id: "preservation-" + id + "-" + ex.id, title: ex.label, kind: "preservation",
      turns: [ex.turn], prompts: [ex.prompt], columns: [
        {label:"GPT-Image-2.5 Sunburst", role:"api", frames:[ex.api], aspect:ex.aspects.api},
        {label:"Base model", role:"base", frames:[ex.models[id].base], aspect:ex.aspects.base},
        {label:"After TailSteer", role:"tailsteer", frames:[ex.models[id].tailsteer], aspect:ex.aspects.tailsteer},
      ],
    }));
    $("#general-scores").replaceChildren(
      paperScoreTable(model, evidence.metrics.filter(metric => metric.group === "general"), true),
      make("p", "", evidence.protocol.general.mse), make("p", "", evidence.protocol.general.edival),
      make("p", "", evidence.protocol.general.apiCoverage));
    hydrateEvidence();
  }
  function renderEvidence() {
    const group = $("#rs-preserve-models");
    group.replaceChildren(...evidence.models.map(model => {
      const button = make("button");
      button.type = "button";
      button.dataset.benchModel = model.id;
      button.setAttribute("aria-label", model.label);
      button.append(make("span", "rs-model-full", model.label),
        make("span", "rs-model-short", {flux2: "FLUX.2 [klein]", sensenova: "SenseNova-U1.5", qwen: "Qwen-Image-2.1"}[model.id]));
      button.addEventListener("click", () => {
        if (benchModel !== model.id) selectBenchModel(model.id);
      });
      return button;
    }));
    $("#preservation-legend").replaceChildren(...curveStyles.map(series => {
      const item = make("span");
      const swatch = make("i");
      swatch.dataset.series = series.id;
      swatch.style.borderColor = series.color;
      item.append(swatch, series.name);
      return item;
    }));
    const protocol = evidence.protocol;
    $("#preservation-protocol-details").replaceChildren(...[
      protocol.reference, protocol.mask, protocol.curves.caption, protocol.table.caption,
      protocol.coa.caption, protocol.coa.caveat, protocol.api.caption, protocol.api.caveat,
    ].map(text => make("p", "", text)));
    selectBenchModel(benchModel);
    for (const button of $$("[data-evidence-details]")) button.disabled = false;
  }
  $("#rs-preserve-models").addEventListener("keydown", event => {
    if (!["ArrowRight", "ArrowLeft"].includes(event.key)) return;
    const buttons = [...event.currentTarget.children], index = buttons.indexOf(event.target);
    if (index < 0) return;
    event.preventDefault();
    const next = buttons[(index + buttons.length + (event.key === "ArrowRight" ? 1 : -1)) % buttons.length];
    next.focus();
    next.click();
  });
  function curveChart(model, metric) {
    const definition = metricData(metric);
    const series = curveStyles.map(style => ({...style, points: style.id === "api" ?
      evidence.api.curves[metric] : model.preservation.curves[metric][style.id]}));
    const tile = make("div", "curve-tile");
    tile.dataset.metric = metric;
    tile.append(
      make(
        "h5",
        "",
        `${definition.label}${metric === "psnr" ? " (dB)" : ""} ${definition.direction === "up" ? "↑" : "↓"}`,
      ),
    );

    const allPoints = [...evidence.api.curves[metric], ...evidence.models.flatMap(m =>
      [...m.preservation.curves[metric].base, ...m.preservation.curves[metric].tailsteer])];
    const values = allPoints.map(point => point.value);
    const interval = metric === "psnr" ? 5 : 0.2;
    const firstTick = Math.floor(Math.min(...values) / interval);
    const lastTick = Math.ceil(Math.max(...values) / interval);
    const lo = firstTick * interval, hi = lastTick * interval;
    const W = 366, H = 218, L = 41, R = 13, T = 12, B = 43;
    const x = (t) => L + ((t - 1) / 9) * (W - L - R),
      y = (v) => T + ((hi - v) / (hi - lo)) * (H - T - B);
    function node(tag, attrs, text) {
      const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
      if (text !== undefined) el.textContent = text;
      return el;
    }
    const svg = node("svg", {
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      tabindex: "0",
      "aria-label": `${model.label}, ${definition.label} over ten editing turns; base, GPT-2.5 and TailSteer onset ${model.onset}.`,
    });
    for (let tick = firstTick; tick <= lastTick; tick++) {
      const value = tick * interval;
      svg.append(
        node("line", {
          x1: L,
          x2: W - R,
          y1: y(value),
          y2: y(value),
          class: "chart-grid",
        }),
        node(
          "text",
          {
            x: L - 6,
            y: y(value) + 4,
            "text-anchor": "end",
            class: "chart-axis-label",
          },
          value.toFixed(metric === "psnr" ? 0 : 1),
        ),
      );
    }
    for (let turn = 1; turn <= 10; turn++)
      svg.append(
        node(
          "text",
          {
            x: x(turn),
            y: H - 24,
            "text-anchor": "middle",
            class: "chart-axis-label",
          },
          turn,
        ),
      );
    svg.append(
      node(
        "text",
        {
          x: (L + W - R) / 2,
          y: H - 3,
          "text-anchor": "middle",
          class: "chart-axis-label chart-axis-title",
        },
        "Editing turn",
      ),
    );
    for (const s of series) {
      const path = s.points
        .map(
          (p, i) =>
            `${i ? "L" : "M"}${x(p.turn).toFixed(2)},${y(p.value).toFixed(2)}`,
        )
        .join(" ");
      svg.append(
        node("path", {
          d: path,
          fill: "none",
          stroke: s.color,
          "stroke-width": s.id === "tailsteer" ? 3.1 : 2.35,
          "stroke-dasharray": s.id === "api" ? "6 4" : "none",
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
          "data-series": s.id,
        }),
      );
      for (const point of s.points) {
        svg.append(node("circle", {cx:x(point.turn), cy:y(point.value), r:2.4, fill:s.color, "aria-hidden":"true"}));
      }
    }
    const guide = node("line", {
      y1: T,
      y2: H - B,
      stroke: "#bdcadd",
      "stroke-dasharray": "3 4",
      opacity: 0,
    });
    svg.append(guide);
    const tooltip = make("div", "curve-tooltip");
    let inspected = 10;
    function inspect(turn) {
      inspected = turn;
      tooltip.style.insetInlineStart = turn < 6 ? "auto" : "0.4rem";
      tooltip.style.insetInlineEnd = turn < 6 ? "0.4rem" : "auto";
      guide.setAttribute("x1", x(turn));
      guide.setAttribute("x2", x(turn));
      guide.setAttribute("opacity", 1);
      tooltip.replaceChildren(make("b", "", `Turn ${turn}`));
      for (const s of series) {
        const line = make(
          "span",
          "",
          `${s.name}  ${format(s.points[turn - 1].value, definition)}`,
        );
        line.style.color = s.color;
        tooltip.append(line);
      }
      tile.dataset.inspect = "true";
    }
    function inspectAt(event) {
      const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(
        svg.getScreenCTM().inverse(),
      );
      inspect(
        Math.max(
          1,
          Math.min(10, Math.round(1 + ((p.x - L) / (W - L - R)) * 9)),
        ),
      );
    }
    svg.addEventListener("pointermove", inspectAt);
    svg.addEventListener("click", inspectAt);
    svg.addEventListener("focus", () => inspect(10));
    svg.addEventListener("keydown", event => {
      const next = {ArrowLeft: inspected - 1, ArrowRight: inspected + 1, Home: 1, End: 10}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      inspect(Math.max(1, Math.min(10, next)));
    });
    for (const event of ["pointerleave", "blur"])
      svg.addEventListener(event, () => {
        delete tile.dataset.inspect;
        guide.setAttribute("opacity", 0);
      });
    tile.append(svg, tooltip);
    return tile;
  }
  function applyLinkedResultView() {
    const id = location.hash.slice(1);
    const view = id === "results" ? defaultView :
      Object.keys(viewIds).find((name) => viewIds[name] === id);
    if (view) selectView(view);
  }
  applyLinkedResultView();
  window.addEventListener("hashchange", applyLinkedResultView);
  const versions = {"flux2": "adc6912b73f9", "sensenova": "9f73e213dd5c", "qwen": "50dea0821eb0", "evidence": "50b5ea30a498"};
  function loadManifest(name, priority = "high") {
    if (!requests.has(name)) {
      const prefix = name === "evidence" ? "assets/results/evidence" : "assets/media/gallery-" + name;
      const pending = fetch(prefix + ".json?v=" + versions[name],{priority}).then(response => {
        if (!response.ok) throw Error("Could not load comparison data");
        return response.json();
      }).then(manifest => {
        Object.assign(sharedPreviews, manifest.previewAliases);
        return manifest;
      }).finally(() => requests.delete(name));
      requests.set(name, pending);
    }
    return requests.get(name);
  }
  function retryManifest(container, message, retry) {
    const notice = make("p", "rs-retry", message + " ");
    const button = make("button", "", "Retry");
    button.type = "button";
    button.addEventListener("click", retry, {once: true});
    notice.append(button);
    container.replaceChildren(notice);
  }
  async function syncResults() {
    const view = section.hasAttribute("data-in-view") ? currentView : null;
    const id = currentModel;
    if (view !== "visuals") {
      cardObserver.disconnect();
      for (const state of galleryCards) {
        if (state.loading) { state.request++; state.loading = false; state.element.removeAttribute("aria-busy"); }
        images.cancel(state);
        images.cancel(state.referenceOwner);
      }
    }
    if (view !== "preservation") {
      evidenceObserver.disconnect();
      images.cancel(evidenceOwner);
    }
    try {
      if (view === "visuals") {
        if (!catalogs.has(id)) catalogs.set(id, await loadManifest(id));
        if (!section.hasAttribute("data-in-view") || currentView !== view || currentModel !== id) return;
        if (gallery !== catalogs.get(id)) {
          gallery = catalogs.get(id);
          renderGallery();
        } else {
          $("#results-gallery").inert = false;
          $("#results-gallery").setAttribute("aria-busy", "false");
          for (const state of galleryCards) cardObserver.observe(state.element);
        }
      } else if (view === "preservation") {
        evidence ??= await loadManifest("evidence");
        if (section.hasAttribute("data-in-view") && currentView === view) {
          if (!$("#preservation-charts").dataset.model) renderEvidence();
          else hydrateEvidence();
        }
      }
    } catch {
      if (!section.hasAttribute("data-in-view") || currentView !== view || currentModel !== id) return;
      if (view === "visuals") {
        $("#results-gallery").setAttribute("aria-busy", "false");
        $("#results-gallery").inert = false;
      }
      retryManifest($(view === "visuals" ? "#results-gallery" : "#preservation-charts"), "Could not load the comparison.", syncResults);
    }
  }
  window.TailSteerPreload.register("visuals", async (tier, width) => {
    const previews = [],
      originals = [];
    if (tier === 1 && section.hasAttribute("data-in-view") && currentView === "visuals") {
      const selected = galleryCards.find((card) => card.element.matches(":focus-within, :hover"));
      if (selected) {
        frameColumns(selected).forEach((column, i) => {
          const frameWidth = selected.widths?.[i] || 144;
          for (const key of [column.frames[selected.index + 1], column.frames[selected.index - 1]])
            if (key) previews.push(mediaURL(key, frameWidth));
        });
      }
    }
    const ids = tier === 0 ? [currentModel] : modelIds.filter((id) => id !== currentModel);
    for (const id of ids) {
      if (!catalogs.has(id)) catalogs.set(id, await loadManifest(id, "low"));
      const model = catalogs.get(id);
      for (const example of [...model.single, ...model.multi]) {
        const current = id === currentModel && galleryCards.find((card) => card.data.id === example.id);
        const index = current?.index ?? initialIndex(example);
        const columns = example.columns.filter((col) => col.role !== "input");
        for (const col of columns) {
          const matched =
            current &&
            [...current.element.querySelectorAll("img[data-src]")].find(
              (im) => im.dataset.src === col.frames[index],
            );
          const knownWidth = matched?.getBoundingClientRect().width;
          const estimate = col.role === "reference" ? 78 : width / (innerWidth > 740 ? 5 : 2.6);
          previews.push(mediaURL(col.frames[index], knownWidth || estimate));
        }
        for (const ref of example.referenceImages || []) previews.push(mediaURL(ref.src, 50));
        if (tier === 0 && !originals.length)
          originals.push(...columns.map((col) => mediaURL(col.frames[index], 0, true)));
      }
    }
    return { previews, originals };
  });
  window.TailSteerPreload.register("preservation", async (tier, width) => {
    evidence ??= await loadManifest("evidence", "low");
    const items =
      tier === 0
        ? evidence.examples.filter((ex) => ex.modelId === benchModel)
        : evidence.examples.filter((ex) => ex.modelId !== benchModel);
    const frames = items.flatMap((ex) => [
      ex.api,
      ex.models[ex.modelId].base,
      ex.models[ex.modelId].tailsteer,
    ]);
    return {
      previews: frames.map((url) => mediaURL(url, width / 3)),
      originals: tier === 0 ? frames.map((url) => mediaURL(url, 0, true)) : [],
    };
  });

  document.addEventListener("DOMContentLoaded", () => {
    new MutationObserver(syncResults).observe(section, {attributes:true,attributeFilter:["data-in-view","data-view"]});
    syncResults();
  }, {once:true});
})();
