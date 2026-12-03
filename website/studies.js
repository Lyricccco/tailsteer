(() => {
  "use strict";
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const node = (tag, className, text) => {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  };
  const section = $("#results");
  const dialog = $("#rs-inspect");
  const loader = window.TailSteerImages;
  const editions = ["Base model", "After TailSteer"];
  const catalog = {models: [{"id": "klein", "name": "FLUX.2 [klein] Base 9B"}, {"id": "sensenova", "name": "SenseNova-U1.5-8B-MoT"}, {"id": "qwen", "name": "Qwen-Image-2.1"}], images:{}};
  const catalogRequests = new Map();
  let active, revision = 0;
  function loadGroup(model, part, priority = "high") {
    if (model[part]) return Promise.resolve();
    const name = model.id + "-" + part;
    if (!catalogRequests.has(name)) {
      const pending = fetch("assets/media/catalog/" + name + ".json?v=" + section.dataset.studyCatalog,{priority})
        .then(response => {
          if (!response.ok) throw Error("Comparison data unavailable");
          return response.json();
        }).then(({content,images}) => {
          model[part] = content;
          Object.assign(catalog.images,images);
        }).finally(()=>catalogRequests.delete(name));
      catalogRequests.set(name,pending);
    }
    return catalogRequests.get(name);
  }
  let ticket = 0;
  const frameOwner = {};
  const linkedModel = new URLSearchParams(location.search).get("model");
  const studyModel = linkedModel === "flux2" ? "klein" : linkedModel;
  const initialModel = Math.max(0, catalog.models.findIndex(model => model.id === studyModel));
  const edit = { model: initialModel, mode: "local", selected: new Map() };
  const flow = { model: initialModel, cases: [0, 0, 0], turns: new Map() };
  let zoom = 1, panX = 0, panY = 0;
  const pointers = new Map();
  let pendingOriginals;
  const generation = { model: initialModel };
  const mosaics = $("#rs-generation-pair");
  const prompt = $("#rs-original-prompt");
  let activePair = null;
  let touchPair = null;

  function writeGenerationPrompt(element, text) {
    element.replaceChildren(node("span", "rs-prompt-label", "Prompt:"), " ", node("span", "rs-prompt-copy", "“" + text + "”"));
  }

  function clearPrompt() {
    for (const tile of $$(".rs-gen-tile.is-match", mosaics)) {
      tile.classList.remove("is-match");
      tile.removeAttribute("aria-describedby");
    }
    activePair = null;
    touchPair = null;
    prompt.textContent = "";
  }

  function showPair(index) {
    if (activePair === index) return;
    clearPrompt();
    activePair = index;
    const model = catalog.models[generation.model];
    if (!model.generation || mosaics.dataset.model !== model.id) return;
    const pair = model.generation.pairs[index];
    writeGenerationPrompt(prompt, pair.prompt);
    for (const tile of $$(".rs-gen-tile", mosaics)) {
      const selected = Number(tile.dataset.pair) === index;
      tile.tabIndex = selected ? 0 : -1;
      if (selected) {
        tile.classList.add("is-match");
        tile.setAttribute("aria-describedby", prompt.id);
      }
    }
  }

  function generationTile(pair, index, method, model) {
    const [x, y, width, height] = pair.cell;
    const [columns, rows] = model.generation.grid;
    const tile = node("button", "rs-gen-tile");
    tile.type = "button";
    tile.dataset.pair = index;
    tile.dataset.method = method;
    window.TailSteerPreload.group(tile,pair.results.map(imageURL));
    tile.tabIndex = index === 0 ? 0 : -1;
    tile.setAttribute("aria-label", editions[method] + " · " + pair.title);
    tile.setAttribute("aria-haspopup", "dialog");
    tile.style.gridColumn = (x + 1) + " / span " + width;
    tile.style.gridRow = (y + 1) + " / span " + height;
    const originX = x === 0 ? "left" : x + width === columns ? "right" : "center";
    const originY = y === 0 ? "top" : y + height === rows ? "bottom" : "center";
    tile.style.setProperty("--tile-origin", originX + " " + originY);
    const img = photo(pair.results[method], "");
    img.decoding = "async";
    img.loading = "lazy";
    img.draggable = false;
    tile.append(img);

    tile.addEventListener("pointerenter", (event) => {
      if (event.pointerType !== "touch" && touchPair === null) showPair(index);
    });
    tile.addEventListener("focus", () => showPair(index));
    let pointerType = "";
    tile.addEventListener("pointerdown", (event) => { pointerType = event.pointerType; });
    tile.addEventListener("click", (event) => {
      const byTouch = event.detail !== 0 && (event.pointerType || pointerType) === "touch";
      if (byTouch && touchPair !== index) {
        showPair(index);
        touchPair = index;
        return;
      }
      const items = pair.results.map((key, i) => ({ key, label: editions[i], after: i === 1 }));
      inspectImages(model.name + " · " + pair.title, items, pair.prompt);
    });
    tile.addEventListener("keydown", (event) => {
      let next = index, side = method;
      const count = model.generation.pairs.length;
      switch (event.key) {
        case "ArrowLeft": side = 0; break;
        case "ArrowRight": side = 1; break;
        case "ArrowUp": next = (index + count - 1) % count; break;
        case "ArrowDown": next = (index + 1) % count; break;
        case "Home": next = 0; break;
        case "End": next = count - 1; break;
        case "Escape": clearPrompt(); event.preventDefault(); return;
        default: return;
      }
      event.preventDefault();
      const target = $(`[data-pair="${next}"][data-method="${side}"]`, mosaics);
      target.focus({ preventScroll: true });
    });
    return tile;
  }

  function tileWidths(data, span) { return data.previewUnits.map(unit => unit * span); }
  function tileURL(key, width) { return "assets/media/generation-previews/" + key + "-" + width + ".webp"; }
  function sizeGenerationTiles() {
    if (active !== "generation" || !mosaics.clientWidth || !mosaics.dataset.model) return;
    const model = catalog.models[generation.model];
    if (mosaics.dataset.model !== model.id || !model.generation) return;
    const data = model.generation;
    const unitWidth = $(".rs-gen-grid", mosaics).getBoundingClientRect().width / data.grid[0];
    for (const tile of $$(".rs-gen-tile", mosaics)) {
      const img = tile.firstElementChild;
      const span = data.pairs[Number(tile.dataset.pair)].cell[2];

      img.sizes = Math.ceil(unitWidth * span * 1.14) + "px";
      if (!img.hasAttribute("srcset")) {
        img.srcset = tileWidths(data,span).map(w => tileURL(img.dataset.key,w) + " " + w + "w").join(", ");
        img.src = tileURL(img.dataset.key,data.previewUnits[1]*span);
      }
    }
  }
  new ResizeObserver(sizeGenerationTiles).observe(mosaics);

  const benchColumns = {
    generation: [
      ["Qwen-Image-Bench", [["English", "qwen_en"], ["Chinese", "qwen_zh"]]],
      ["BizGenEval", [["Error score (%)", "bizgen"]]],
    ],
    editing: [
      ["GEdit-Bench", [["English", "gedit_en"], ["Chinese", "gedit_zh"]]],
      ["RISEBench", [["Accuracy (%)", "rise"]]],
      ["ImgEdit-Bench", [["Overall", "imgedit"]]],
    ],
  };
  function showBenchmarks(pane, module, model) {
    const container = $(".rs-benchmarks", pane);
    const groups = benchColumns[module];
    const columns = groups.flatMap(([, metrics]) => metrics);
    const table = node("table", "rs-score-table");
    const caption = table.createCaption();
    caption.append(node("strong", "", module === "generation" ? "Text-to-image benchmarks" : "Single-turn editing benchmarks"),
      node("span", "", "Higher is better · Δ from base · Bold marks the best non-base score"));
    const head = table.createTHead(), names = head.insertRow(), metrics = head.insertRow();
    for (const text of ["Method", "Onset kₛ"]) {
      const th = node("th", "", text); th.rowSpan = 2; th.scope = "col"; names.append(th);
    }
    for (const [name, group] of groups) {
      const th = node("th", "rs-bench-group", name); th.colSpan = group.length; th.scope = group.length > 1 ? "colgroup" : "col";
      names.append(th);
      for (const [label] of group) {
        const metric = node("th", "", label); metric.scope = "col"; metrics.append(metric);
      }
    }
    const records = model.benchmarks.filter(record => columns.some(([, id]) => record.scores[id]));
    let body, methodHeader;
    for (const record of records) {
      const newMethod = methodHeader?.textContent !== record.method;
      if (newMethod) body = table.createTBody();
      const row = body.insertRow();
      row.dataset.method = record.method;
      if (newMethod) {
        methodHeader = node("th", "", record.method);
        methodHeader.scope = "rowgroup";
        row.append(methodHeader);
      } else {
        methodHeader.rowSpan++;
      }
      row.append(node("td", "rs-onset", record.onset ?? "—"));
      for (const [, id] of columns) {
        const score = record.scores[id], cell = row.insertCell();
        cell.dataset.metric = id;
        cell.append(node(score?.best ? "strong" : "span", "rs-score-value", score?.value ?? "—"));
        if (score?.delta) cell.append(node("small", score.delta.startsWith("+") ? "rs-up" : "rs-down", score.delta));
      }
    }
    container.replaceChildren(table);
    container.dataset.model = model.id;
  }

  function renderGeneration() {
    const pane = $("#results-generation");
    const model = catalog.models[generation.model];
    setupModels(pane, generation);
    if (active === "capabilities") return showBenchmarks(pane, "generation", model);
    if (!mosaics.childElementCount) document.fonts.load('1em "STIX Two Text"').catch(() => {});
    if (mosaics.dataset.model === model.id) { sizeGenerationTiles(); return; }
    clearPrompt();
    const [columns, rows] = model.generation.grid;
    const sides = editions.map((label, method) => {
      const figure = node("figure", "rs-gen-side");
      const caption = node("figcaption", method ? "rs-after" : "", label);
      const grid = node("div", "rs-gen-grid");
      grid.setAttribute("role", "group");
      grid.setAttribute("aria-label", model.name + " · " + label);
      grid.style.setProperty("--columns", columns);
      grid.style.setProperty("--rows", rows);
      for (const [index, pair] of model.generation.pairs.entries()) {
        grid.append(generationTile(pair, index, method, model));
      }
      figure.append(caption, grid);
      return figure;
    });
    mosaics.replaceChildren(...sides);
    mosaics.dataset.model = model.id;
    sizeGenerationTiles();
  }

  mosaics.addEventListener("pointermove", event => {
    if (touchPair === null || event.pointerType !== "mouse" || !(event.movementX || event.movementY)) return;
    const tile = event.target.closest(".rs-gen-tile");
    if (tile) {
      touchPair = null;
      showPair(Number(tile.dataset.pair));
    }
  });
  mosaics.parentElement.addEventListener("pointerleave", (event) => {
    if (event.pointerType !== "touch" && touchPair === null && !dialog.open) clearPrompt();
  });
  mosaics.addEventListener("focusout", (event) => {
    if (!dialog.open && !mosaics.contains(event.relatedTarget)) clearPrompt();
  });
  document.addEventListener("pointerdown", (event) => {
    if (activePair !== null && !dialog.open && !mosaics.contains(event.target) && !prompt.contains(event.target))
      clearPrompt();
  });

  function imageURL(key) {
    return loader.originalURL(catalog.images[key][2] + "/" + key + ".webp");
  }
  function photo(key, alt) {
    const el = node("img");
    const [width, height] = catalog.images[key];
    el.width = width; el.height = height;
    el.alt = alt; el.dataset.key = key;
    return el;
  }
  function labeledFigure(item, onClick) {
    const fig = node("figure", "rs-figure");
    const cap = node("figcaption", "rs-figure-label");
    cap.append(node("span", item.after ? "rs-after" : "", item.label));
    if (item.note) cap.append(node("small", "", item.note));
    const button = node("button", "rs-image");
    button.type = "button";
    button.setAttribute("aria-label", "Enlarge " + item.label);
    button.append(photo(item.key, item.label));
    button.addEventListener("click", onClick);
    fig.append(cap, button);
    return fig;
  }
  function comparison(items, title, kind) {
    const grid = node("div", "rs-grid rs-" + kind);
    grid.style.setProperty("--cols", items.length);
    window.TailSteerPreload.group(grid,items.map(item=>imageURL(item.key)));
    for (const item of items) grid.append(labeledFigure(item, () => inspectImages(title, items)));
    return grid;
  }

  function previewURL(img, width) {
    return studyPreview(img.dataset.key,width,Boolean(img.dataset.thumbnail));
  }
  function studyPreview(key, width, thumbnail = false) {
    const stem = "assets/media/studies/" + key;
    if (thumbnail) return stem + "-96.webp";
    const pixels = Math.min(width * (devicePixelRatio || 1), catalog.images[key][0]);
    if (pixels <= 332) return stem + "-320.webp";
    return stem + (pixels <= 670 ? "-640.webp" : "-1120.webp");
  }
  function loadPreview(img, width, priority) {
    const url = previewURL(img, width);
    return loader.load(url,priority,frameOwner).then(image => {
      img.dataset.preview = url;
      return image;
    });
  }
  function needsPreview(img) {
    if (!img.hasAttribute("src")) return true;
    const url = previewURL(img,img.getBoundingClientRect().width || 240);
    const pixels = path => Number(path?.match(/-(\d+)\.webp$/)?.[1] || 0);
    return pixels(url) > pixels(img.dataset.preview);
  }
  const nearby = new IntersectionObserver(entries => {
    for (const {target,isIntersecting} of entries) {
      if (!isIntersecting || !target.isConnected || !section.hasAttribute("data-in-view") || target.closest("[hidden]")) continue;
      nearby.unobserve(target);
      const revision = ticket;
      const imgs = $$("img[data-key]",target).filter(needsPreview);
      if (!imgs.length) continue;
      const fetchGroup = () => Promise.all(imgs.map(im => loadPreview(im,
        im.getBoundingClientRect().width || 240, im.dataset.thumbnail ? 2 : 1)))
        .then(decoded => {
          if (revision === ticket && target.isConnected) imgs.forEach((im,i) => {im.src = decoded[i].src;});
        }).catch(err => {
          if (err.name !== "AbortError" && revision === ticket && target.isConnected)
            target.after(retryMessage("Could not load these images.", () => {target.nextElementSibling?.remove(); fetchGroup();}));
        });
      fetchGroup();
    }
  }, {rootMargin:"120px 0px"});
  function observePhotos(body) {
    for (const row of $$(".rs-grid,.rs-refs", body)) {
      if ($$("img[data-key]",row).some(needsPreview)) nearby.observe(row);
    }
  }
  let lastPaneWidth = 0;
  new ResizeObserver(([entry]) => {
    const width = entry.contentRect.width;
    if (!width || Math.abs(width - lastPaneWidth) < 2) return;
    lastPaneWidth = width;
    if (active === "editing") observePhotos($("#rs-edit-body"));
    if (active === "workflows") observePhotos($("#rs-flow-body"));
  }).observe($("#results-stage"));

  function invalidate() {
    ticket++;
    nearby.disconnect();
    loader.cancel(frameOwner);
  }
  async function commit(body, content, description, frame) {
    invalidate();
    const revision = ticket;
    const status = $("#rs-flow-status");
    if (body.dataset.showing === description) {
      body.setAttribute("aria-busy", "false");
      body.classList.remove("rs-frame-pending");
      if (frame) status.textContent = "";
      observePhotos(body);
      return;
    }
    const continuing = frame && body.dataset.series === frame.series;
    body.classList.toggle("rs-frame-pending", Boolean(continuing));
    body.setAttribute("aria-busy","true");
    try {
      if (frame) {
        if (continuing) status.textContent = "Showing turn " + body.dataset.turn + " while turn " + frame.n + " loads.";
        const pair = $$(".rs-workflow-pair img",content);
        const w = body.querySelector(".rs-workflow-pair img")?.getBoundingClientRect().width || body.clientWidth / 2;
        const decoded = await Promise.all(pair.map(im => loadPreview(im,w,0)));
        if (revision !== ticket) return;
        pair.forEach((im,i)=>{im.src=decoded[i].src;});
        const previousCopy = continuing && body.querySelector(".rs-workflow-copy");
        const copy = workflowCopy(frame.model, frame.item, frame.n, previousCopy);
        content.querySelector(".rs-inputs").before(copy);
      }
      body.replaceChildren(content);
      body.dataset.showing = description;
      if (frame) { body.dataset.series = frame.series; body.dataset.turn = frame.n; }
      observePhotos(body);
    } catch (error) {
      if (revision === ticket && error.name !== "AbortError") {
        delete body.dataset.showing;
        body.replaceChildren(retryMessage("The images could not be loaded.", () => render(active)));
      }
    } finally {
      if (revision === ticket) {
        body.setAttribute("aria-busy","false"); body.classList.remove("rs-frame-pending");
        if (frame) status.textContent = "";
      }
    }
  }
  function retryMessage(text, retry) {
    const line = node("p", "rs-retry", text + " ");
    const button = node("button", "", "Retry");
    button.type = "button";
    button.addEventListener("click", retry);
    line.setAttribute("role", "status");
    line.append(button);
    return line;
  }
  function selectOptions(select, entries, current) {
    select.replaceChildren(...entries.map(([value, label]) => new Option(label, String(value))));
    select.value = current;
  }
  function setupModels(pane, state) {
    const group = $(".rs-models", pane);
    if (!group.childElementCount) {
      catalog.models.forEach((model, index) => {
        const button = node("button");
        button.setAttribute("aria-label", model.name);
        const compact = {klein:"FLUX.2 [klein]", sensenova:"SenseNova-U1.5", qwen:"Qwen-Image-2.1"};
        button.append(node("span", "rs-model-full", model.name), node("span", "rs-model-short", compact[model.id]));
        button.type = "button";
        button.addEventListener("click", () => {
          if (index !== state.model) { state.model = index; invalidate(); refresh(); }
        });
        let intent;
        const anticipate = () => {
          clearTimeout(intent);
          if (navigator.connection?.saveData || /^(slow-)?2g$/.test(navigator.connection?.effectiveType || "")) return;
          intent = setTimeout(() => {
            if (!pane.hidden && section.hasAttribute("data-in-view") && active) loadGroup(model, groupFor(active), "low").catch(()=>{});
          }, 150);
        };
        for (const event of ["pointerenter","focus"]) button.addEventListener(event,anticipate);
        for (const event of ["pointerleave","blur"]) button.addEventListener(event,()=>clearTimeout(intent));
        group.append(button);
      });
    }
    [...group.children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === state.model)));
  }
  function editExample(item, id) {
    const content = node("article", "rs-edit-example");
    const heading = node("h3", "rs-instruction", item.prompt);
    heading.id = "rs-instruction-" + id;
    content.setAttribute("aria-labelledby", heading.id);
    content.append(heading);
    const [base, refined] = editions.map((label, i) => ({
      label, key: item.results[i], error: item.errors?.[i], psnr: item.psnr?.[i], after: i === 1,
    }));
    const methods = [base, ...(item.baselines || []), refined];
    const plate = node("div", "rs-edit-plate");
    if (item.baselines?.length) {
      plate.classList.add("rs-wide-plate");
      plate.tabIndex = 0;
      plate.setAttribute("role", "region");
      plate.setAttribute("aria-label", "Method comparison · " + item.title);
    }
    content.append(plate);
    plate.append(comparison([{label: "Source", key: item.source}, ...methods], item.prompt, "outputs"));
    if (item.mask) {
      const maps = [{label: "Preservation region", key: item.mask, note: item.maskPercent.toFixed(1) + "% of source"},
        ...methods.map(method => ({label: method.label + " error", key: method.error, after: method.after,
          note: method.psnr.toFixed(2) + " dB"}))];
      plate.append(comparison(maps, item.prompt + " · Preservation error", "maps"));
      const legend = node("div", "rs-error-key");
      const ramp = node("span", "rs-ramp");
      ramp.setAttribute("aria-hidden", "true");
      const excluded = node("i", "rs-excluded");
      excluded.setAttribute("aria-hidden", "true");
      const colors = node("span", "rs-color-key");
      colors.append("RGB error", " 0 ", ramp, " 120+", excluded, "Excluded");
      const scores = node("span", "rs-score-note", "Masked PSNR · Higher is better");
      const gain = item.psnr[1] - item.psnr[0];
      scores.append(node("strong", "", (gain >= 0 ? "+" : "") + gain.toFixed(2) + " dB after TailSteer"));
      legend.append(colors, scores);
      content.append(legend);
    }
    return content;
  }
  function selectedLocal(model) {
    return edit.selected.get(model.id) ?? model.editing.cases.findIndex(item => item.mask);
  }
  function renderEditing() {
    const pane = $("#results-single-turn");
    const body = $("#rs-edit-body");
    const select = $("#rs-edit-case");
    const model = catalog.models[edit.model];
    const local = edit.mode === "local";
    setupModels(pane, edit);
    for (const b of $$("[data-edit-mode]", pane)) b.setAttribute("aria-pressed", String(edit.mode === b.dataset.editMode));
    const scores = active === "editingScores";
    $("#rs-edit-modes").hidden = scores;
    select.closest("label").hidden = scores || !local;
    if (scores) return showBenchmarks(pane, "editing", model);
    const entries = model.editing.cases.flatMap((item, i) => Boolean(item.mask) === local ? [[i, item]] : []);
    if (!local) {
      const gallery = node("div", "rs-global-edits");
      gallery.dataset.model = model.id;
      for (const [i, item] of entries) gallery.append(editExample(item, model.id + "-" + i));
      commit(body, gallery, model.id + "-global");
      return;
    }
    const index = selectedLocal(model);
    selectOptions(select, entries.map(([i, item]) => [i, item.title]), index);
    const id = model.id + "-" + index;
    commit(body, editExample(model.editing.cases[index], id), id);
  }
  $("#rs-edit-case").addEventListener("change", (e) => {
    edit.selected.set(catalog.models[edit.model].id, Number(e.target.value));
    renderEditing();
  });
  for (const b of $$("[data-edit-mode]")) b.addEventListener("click", () => {
    if (edit.mode !== b.dataset.editMode) { edit.mode = b.dataset.editMode; renderEditing(); }
  });

  function flowState(modelIndex = flow.model) {
    const model = catalog.models[modelIndex];
    const index = flow.cases[modelIndex];
    const item = model.workflows.cases[index];
    const key = model.id + "-" + index;
    const firstTurn = model.id === "sensenova" && item.panel === "a" ? 6 : item.turns.length;
    const turn = flow.turns.get(key) ?? firstTurn;
    return { model, item, index, key, turn, frame: item.turns[turn - 1] };
  }
  function workflowNote(model, panel, turn) {
    if (model === "klein" && panel === "b" && turn === 10)
      return "Look beneath the clock. TailSteer retains the mauve runner and brass tray. The base result shows bare wood.";
    if (model === "sensenova" && panel === "a" && turn === 6)
      return "Both edits keep the front wheel. Look at the wall and floor for the grain that builds up in the base sequence.";
    if (model === "sensenova" && panel === "a" && turn === 8)
      return "The basket material changes in the TailSteer sequence at this turn.";
    if (model === "qwen" && panel === "a" && turn === 20)
      return "Both portraits are warmer by this turn. TailSteer puts the beret back on the woman on the right. The base model leaves it on the counter.";
    return "";
  }
  function workflowTextSlot(className, alternatives) {
    const slot = node("div", "rs-turn-text " + className);
    const sizer = node("div", "rs-text-sizer");
    sizer.setAttribute("aria-hidden", "true");
    for (const text of alternatives) sizer.append(node("span", "", text));
    slot.append(node("p"), sizer);
    return slot;
  }
  function workflowCopy(model, item, turn, previous) {
    const copy = previous || node("div", "rs-workflow-copy");
    if (!previous) {
      const notes = item.turns.map(frame => workflowNote(model, item.panel, frame.n)).filter(Boolean);
      if (notes.length) copy.append(workflowTextSlot("rs-observation", notes));
      const brief = workflowTextSlot("rs-brief", item.turns.map(frame => frame.prompt));
      brief.setAttribute("aria-label", "Original edit prompt");
      copy.append(brief);
    }
    const note = copy.querySelector(".rs-observation p");
    if (note) note.textContent = workflowNote(model, item.panel, turn);
    copy.querySelector(".rs-brief p").textContent = item.turns[turn - 1].prompt;
    return copy;
  }
  function refThumb(key, label, context, inspect) {
    const button = node("button", "rs-ref");
    button.type = "button";
    const thumbnail = photo(key, label);
    thumbnail.dataset.thumbnail = "true";
    button.append(thumbnail, node("span", "", label));
    button.addEventListener("click", () => inspectImages(context, inspect || [{key, label}]));
    return button;
  }
  function workflowInputs(item, turn, frame) {
    const block = node("div", "rs-inputs");
    const heading = node("div", "rs-inputs-heading");
    heading.append(node("h4", "", "Inputs for this turn"));
    if (turn > 1) {
      const source = node("button", "rs-text-action", "View original source ↗");
      source.type = "button";
      source.addEventListener("click", () => inspectImages(item.title, [{key:item.source, label:"Shared source"}]));
      heading.append(source);
    }
    block.append(heading);
    const row = node("div", "rs-refs");
    row.style.setProperty("--reference-count", Math.max(...item.turns.map(frame => frame.refs.length)));
    const first = node("div", "rs-input-unit");
    const previous = node("div", "rs-ref-set");
    if (turn === 1) {
      first.append(node("small", "", "Input 1 · Shared source"));
      previous.append(refThumb(item.source, "Original scene", item.title));
    } else {
      first.append(node("small", "", "Input 1 · Each method’s turn " + (turn - 1) + " output"));
      const both = item.turns[turn - 2].results.map((key, i) => ({key, label:editions[i]}));
      for (const entry of both) previous.append(refThumb(entry.key, entry.label, item.title + " · Turn " + (turn-1), both));
    }
    first.append(previous); row.append(first);
    for (const ref of frame.refs) {
      const unit = node("div", "rs-input-unit");
      const [input, ...rest] = ref.label.split(" · ");
      const label = rest.join(" · ") || input;
      unit.append(node("small", "", input), refThumb(ref.path, label, item.title + " · " + input));
      row.append(unit);
    }
    block.append(row);
    return block;
  }
  function paintTurn() {
    const { model, item, key, turn, frame } = flowState();
    const slider = $("#rs-turn");
    slider.max = item.turns.length; slider.value = turn;
    slider.setAttribute("aria-valuetext", "Turn " + turn + " of " + item.turns.length);
    slider.style.setProperty("--progress", 100 * (turn - 1) / (item.turns.length - 1) + "%");
    $("#rs-turn-number").textContent = turn;
    $("#rs-turn-total").textContent = " / " + item.turns.length;
    $('[data-turn-step="-1"]').disabled = turn === 1;
    $('[data-turn-step="1"]').disabled = turn === item.turns.length;
    const content = document.createDocumentFragment();
    const items = frame.results.map((asset, i) => ({key:asset, label:editions[i], after:i===1}));
    content.append(comparison(items, item.title + " · Turn " + turn, "workflow-pair"));
    content.append(workflowInputs(item, turn, frame));
    commit($("#rs-flow-body"), content, key + "-" + turn, {series:key, n:turn, model:model.id, item});
  }
  function renderWorkflows() {
    const { model, index } = flowState();
    setupModels($("#results-workflows"), flow);
    selectOptions($("#rs-flow-case"), model.workflows.cases.map((item, i) => [i, item.title]), index);
    paintTurn();
  }
  function setTurn(value) {
    if (!catalog.models[flow.model].workflows) return;
    const { key, item, turn } = flowState();
    const next = Math.min(item.turns.length, Math.max(1, value));
    if (next !== turn) { flow.turns.set(key, next); paintTurn(); }
  }
  $("#rs-flow-case").addEventListener("change", (e) => {
    flow.cases[flow.model] = Number(e.target.value);
    renderWorkflows();
  });
  $("#rs-turn").addEventListener("input", (e) => setTurn(Number(e.target.value)));
  for (const b of $$("[data-turn-step]")) b.addEventListener("click", () => setTurn(flowState().turn + Number(b.dataset.turnStep)));

  function cancelOriginals() {
    if (pendingOriginals) loader.cancel(pendingOriginals);
    pendingOriginals = null;
  }

  async function loadOriginalPair(grid) {
    cancelOriginals();
    const owner = {};
    pendingOriginals = owner;
    const frames = $$(".rs-magnify", grid);
    const previews = frames.map((frame) => frame.querySelector("img"));
    const current = () => pendingOriginals === owner && dialog.open && grid.isConnected;
    loader.detailState(grid, frames, "loading");
    pointers.clear();
    try {
      const decoded = await loader.originals(
        previews.map((im) => imageURL(im.dataset.key)),
        owner,
      );
      if (!current()) return;
      const originals = decoded.map((source, i) => {
        const img = photo(previews[i].dataset.key, previews[i].alt);
        img.draggable = false;
        img.src = source.src;
        return img;
      });
      await Promise.all(originals.map((img) => img.decode()));
      if (!current()) return;
      originals.forEach((img, i) => previews[i].replaceWith(img));
      loader.detailState(grid, frames, "ready");
      applyZoom();
    } catch (error) {
      if (!current() || error.name === "AbortError") return;
      loader.cancel(owner);
      loader.detailState(grid, frames, "error");
      loader.retryDetail(grid, () => loadOriginalPair(grid));
    }
  }

  function inspectImages(title, items, originalPrompt = "") {
    cancelOriginals();
    $("#rs-inspect-title").textContent = title;
    dialog.classList.toggle("rs-dialog-generation", Boolean(originalPrompt));
    zoom = 1; panX = panY = 0;
    const grid = node("div", "rs-inspect-grid");
    grid.style.setProperty("--cols", items.length);
    grid.classList.toggle("rs-many-methods", items.length > 3);
    for (const item of items) {
      const fig = node("figure", "rs-figure");
      const frame = node("div", "rs-magnify");
      const img = photo(item.key, item.label);
      if (originalPrompt) {
        const tile = $(`img[data-key="${item.key}"]`, mosaics);
        if (tile?.naturalWidth) img.src = tile.currentSrc || tile.src;
      } else {
        const shown = section.querySelector('img[data-key="' + item.key + '"][src]');
        if (shown?.naturalWidth) img.src = shown.currentSrc || shown.src;
      }
      img.draggable = false;
      frame.append(img);
      fig.append(node("figcaption", item.after ? "rs-after" : "", item.label + (item.note ? " · " + item.note : "")), frame);
      grid.append(fig);
    }
    const caption = originalPrompt
      ? node("p", "rs-generation-prompt")
      : node("p", "rs-zoom-help", "Scroll to zoom. Drag to pan.");
    if (originalPrompt) writeGenerationPrompt(caption, originalPrompt);
    $("#rs-inspect-body").replaceChildren(grid, caption);
    applyZoom();
    if (!dialog.open) dialog.showModal();
    document.body.classList.add("rs-modal-open");
    $(".rs-close", dialog).focus({preventScroll:true});
    loadOriginalPair(grid);
  }
  function applyZoom() {
    const limit = (zoom - 1) / 2;
    panX = Math.max(-limit, Math.min(limit, panX));
    panY = Math.max(-limit, Math.min(limit, panY));
    for (const img of $$(".rs-magnify img", dialog))
      img.style.transform = `translate(${panX*100}%, ${panY*100}%) scale(${zoom})`;
    dialog.dataset.zoomed = String(zoom > 1);
    const percent = Math.round(zoom * 100);
    $('[data-zoom="reset"]', dialog).textContent = percent + "%";
    const slider = $("#rs-pair-zoom");
    slider.value = percent;
    slider.style.setProperty("--progress", ((percent - 100) / 7) + "%");
    slider.setAttribute("aria-valuetext", percent + "%");
    $('[data-zoom="out"]', dialog).disabled = zoom <= 1;
    $('[data-zoom="in"]', dialog).disabled = zoom >= 8;
  }
  function zoomAt(value, x = 0, y = 0, dx = 0, dy = 0) {
    if (!dialog.querySelector('.rs-magnify[data-detail-state="ready"]')) return;
    const next = Math.max(1, Math.min(8, value));
    panX = x - (x-panX) * next / zoom + dx;
    panY = y - (y-panY) * next / zoom + dy;
    zoom = next;
    applyZoom();
  }
  $("#rs-pair-zoom").addEventListener("input", (event) => zoomAt(Number(event.target.value) / 100));
  for (const b of $$("[data-zoom]", dialog)) b.addEventListener("click", () => {
    const action = b.dataset.zoom;
    zoomAt(action === "reset" ? 1 : zoom * (action === "in" ? 1.5 : 1/1.5));
  });
  dialog.addEventListener("wheel", (e) => {
    const frame = e.target.closest(".rs-magnify");
    if (!frame || frame.dataset.detailState !== "ready") return;
    e.preventDefault();
    const r = frame.getBoundingClientRect();
    const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? r.height : 1);
    zoomAt(zoom*Math.exp(-delta*0.002), (e.clientX-r.x)/r.width-.5, (e.clientY-r.y)/r.height-.5);
  }, { passive:false });
  dialog.addEventListener("pointerdown", (event) => {
    const frame = event.target.closest(".rs-magnify");
    if (!frame || frame.dataset.detailState !== "ready" || event.button !== 0 || pointers.size >= 2) return;
    if (event.pointerType !== "touch" && zoom <= 1) return;
    frame.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, {x:event.clientX, y:event.clientY, frame});
  });
  dialog.addEventListener("pointermove", (event) => {
    const point = pointers.get(event.pointerId);
    if (!point) return;
    const rect = pointers.values().next().value.frame.getBoundingClientRect();
    const dx = (event.clientX - point.x) / rect.width;
    const dy = (event.clientY - point.y) / rect.height;
    if (pointers.size === 1) {
      panX += dx;
      panY += dy;
      applyZoom();
    } else {
      const other = [...pointers.values()].find(p => p !== point);
      const oldDistance = Math.hypot(point.x - other.x, point.y - other.y);
      const distance = Math.hypot(event.clientX - other.x, event.clientY - other.y);
      const x = ((point.x + other.x) / 2 - rect.left) / rect.width - 0.5;
      const y = ((point.y + other.y) / 2 - rect.top) / rect.height - 0.5;
      if (oldDistance > 0) zoomAt(zoom * distance / oldDistance, x, y, dx / 2, dy / 2);
    }
    point.x = event.clientX;
    point.y = event.clientY;
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    dialog.addEventListener(type, (event) => pointers.delete(event.pointerId));
  }
  $(".rs-close", dialog).addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (e) => {
    if (e.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
  });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    cancelOriginals();
    document.body.classList.remove("rs-modal-open");
    $("#rs-inspect-body").replaceChildren();
    pointers.clear();
  });

  function render(view) {
    if (view === "generation" || view === "capabilities") renderGeneration();
    if (view === "editing" || view === "editingScores") renderEditing();
    if (view === "workflows") renderWorkflows();
  }
  function groupFor(view) {
    return view === "capabilities" || view === "editingScores" ? "benchmarks" : view;
  }
  async function refresh() {
    const token = ++revision, view = active;
    if (!["generation","editing","workflows","capabilities","editingScores"].includes(view)) return;
    const host = {capabilities:"generation",editingScores:"editing"}[view] || view;
    const pane = $('[data-results-pane="' + host + '"]');
    const state = {generation,editing:edit,workflows:flow}[host];
    const model = catalog.models[state.model], part = groupFor(view);
    setupModels(pane,state);
    const controls = [...pane.querySelectorAll(".rs-study-images,.rs-benchmarks,.rs-select,.rs-modes,#rs-flow-body,.rs-turnbar,.rs-flow-turn")];
    const loading = !model[part];
    pane.setAttribute("aria-busy",String(loading));
    controls.forEach(el=>{el.inert=loading;});
    $(".rs-retry",pane)?.remove();
    try {
      if (loading) await loadGroup(model,part);
      if (token === revision && active === view) {
        render(view);
        pane.dataset.model = model.id;
      }
    } catch {
      if (token === revision && active === view)
        pane.append(retryMessage("The examples could not be loaded.",refresh));
    } finally {
      if (token === revision) {
        pane.setAttribute("aria-busy","false");
        controls.forEach(el=>{el.inert=false;});
      }
    }
  }
  function sync() {
    const view = section.hasAttribute("data-in-view") ? section.dataset.view : null;
    if (view === active) return;
    if (view && mosaics.dataset.model && !["generation", "capabilities"].includes(view)) clearPrompt();
    active = view;
    invalidate(); refresh();
  }
  const preloader = window.TailSteerPreload;
  const modelOrder = (selected, tier) =>
    tier === 0 ? [selected] : catalog.models.map((_, i) => i).filter((i) => i !== selected);
  function cssGap(selector, fallback) {
    const value = parseFloat(getComputedStyle($(selector)).columnGap);
    return Number.isFinite(value) ? value : fallback;
  }
  preloader.register("generation", async (tier, width) => {
    const previews = [],
      originals = [];
    const side = (width - cssGap(".rs-generation-pair", 20)) / 2;
    for (const i of modelOrder(generation.model, tier)) {
      const model = catalog.models[i];
      await loadGroup(model, "generation", "low");
      const gen = model.generation;
      for (const pair of gen.pairs) {
        const span = pair.cell[2],
          target = Math.ceil(((side * span) / gen.grid[0]) * 1.14) * devicePixelRatio;
        const sizes = tileWidths(gen, span);
        const candidate = sizes.find((w) => w >= target) || sizes.at(-1);
        for (const key of pair.results) previews.push(tileURL(key, candidate));
      }
      if (tier === 0) originals.push(...gen.pairs[0].results.map(imageURL));
    }
    return { previews, originals };
  });
  preloader.register("editing", async (tier, width) => {
    const previews = [],
      originals = [];
    const nearbyMode = tier === 1 && active === "editing";
    const models = modelOrder(edit.model, tier);
    if (nearbyMode) models.unshift(edit.model);
    for (const i of models) {
      const model = catalog.models[i];
      await loadGroup(model, "editing", "low");
      const cases = model.editing.cases;
      const global = nearbyMode && i === edit.model ? edit.mode === "local" : edit.mode === "global";
      const entries = global ? cases.filter((c) => !c.mask) : [cases[selectedLocal(model)]];
      for (const c of entries) {
        const methods = [c.source, c.results[0], ...(c.baselines || []).map((b) => b.key), c.results[1]];
        const maps = c.mask
          ? [c.mask, c.errors[0], ...(c.baselines || []).map((b) => b.error), c.errors[1]]
          : [];
        const galleryWidth =
          !c.mask && model.id === "klein" && innerWidth > 700 ? (width - 24) / 2 : width;
        const plateWidth = methods.length > 3 ? Math.max(galleryWidth, 528) : galleryWidth;
        const cellWidth =
          (plateWidth - (methods.length - 1) * Math.min(20, Math.max(7.2, innerWidth * 0.0125))) /
          methods.length;
        previews.push(...[...methods, ...maps].map((key) => studyPreview(key, cellWidth)));
        if (tier === 0 && !originals.length) originals.push(...methods.map(imageURL));
      }
    }
    return { previews, originals };
  });
  preloader.register("workflows", async (tier, width) => {
    const previews = [],
      originals = [];
    if (tier === 1 && active === "workflows") {
      const { item, turn } = flowState();
      for (const frame of [item.turns[turn], item.turns[turn - 2]].filter(Boolean))
        previews.push(...frame.results.map((key) => studyPreview(key, width / 2)));
    }
    for (const i of modelOrder(flow.model, tier)) {
      const model = catalog.models[i];
      await loadGroup(model, "workflows", "low");
      const { item, frame, turn } = flowState(i);
      const refs = turn === 1 ? [item.source] : item.turns[turn - 2].results;
      previews.push(
        ...frame.results.map((key) => studyPreview(key, width / 2)),
        ...[...refs, ...frame.refs.map((ref) => ref.path)].map((key) => studyPreview(key, 50, true)),
      );
      if (tier === 0) originals.push(...frame.results.map(imageURL));
    }
    return { previews, originals };
  });

  document.addEventListener("DOMContentLoaded", () => {
    new MutationObserver(sync).observe(section, {attributes:true, attributeFilter:["data-in-view","data-view"]});
    sync();
  }, {once:true});
})();
