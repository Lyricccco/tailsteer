(() => {
  "use strict";
  const section = document.querySelector("#practice");
  const panel = section.querySelector("#guide-panel");
  const tabs = [...section.querySelectorAll("[data-topic]")];
  const dialog = section.querySelector("dialog");
  const root = "assets/training-guide/";
  const models = {
    klein: "FLUX.2 [klein]",
    sense: "SenseNova-U1.5",
    qwen: "Qwen-Image-2.1",
  };
  const rates = {
    "1e-6": "10⁻⁶",
    "2e-6": "2 × 10⁻⁶",
    "5e-6": "5 × 10⁻⁶",
    "1e-5": "10⁻⁵",
  };
  const settings = {
    example: "portrait",
    model: "klein",
    ratio: "1",
    measure: "delta",
  };
  let topic = "rates",
    rendered = "",
    data,
    fetching,
    detailOwner;

  function el(tag, cls, text) {
    const item = document.createElement(tag);
    if (cls) item.className = cls;
    if (text !== undefined) item.textContent = text;
    return item;
  }
  function heading(title, attribution) {
    const head = el("header", "guide-heading");
    head.append(el("h3", "", title), el("small", "", attribution));
    return head;
  }
  function group(name, options) {
    const group = el("div", "guide-choices");
    group.setAttribute("role", "group");
    group.setAttribute(
      "aria-label",
      {
        example: "Learning rate examples",
        model: "Base model",
        ratio: "Odds ratio",
        measure: "Weight change metric",
      }[name],
    );
    for (const [value, label] of options) {
      const b = el("button", "", label);
      b.type = "button";
      b.dataset.choice = name;
      b.value = value;
      b.setAttribute("aria-pressed", String(settings[name] === value));
      group.append(b);
    }
    return group;
  }
  function table(headers, rows, caption, highlight = () => false) {
    const wrap = el("div", "guide-table-wrap");
    const table = el("table");
    table.append(el("caption", "", caption));
    const head = table.createTHead().insertRow();
    for (const h of headers) {
      const cell = el("th", "", h);
      cell.scope = "col";
      head.append(cell);
    }
    const body = table.createTBody();
    rows.forEach((row, i) => {
      const tr = body.insertRow();
      tr.classList.toggle("guide-selected", highlight(i));
      row.forEach((value, j) => {
        const cell = el(j ? "td" : "th", "", value);
        if (!j) cell.scope = "row";
        tr.append(cell);
      });
    });
    wrap.append(table);
    return wrap;
  }
  function grid(...children) {
    const g = el("div", "guide-split");
    g.append(...children);
    return g;
  }
  function column(...children) {
    const c = el("div", "guide-column");
    c.append(...children);
    return c;
  }
  function note(text) {
    return el("p", "guide-note", text);
  }
  const guideSize = new ResizeObserver(() => {
    if (!section.hasAttribute("data-in-view")) return;
    for (const image of panel.querySelectorAll(".guide-film img")) {
      const width = Math.ceil(image.getBoundingClientRect().width);
      if (width > 0) image.sizes = width + "px";
    }
  });
  guideSize.observe(panel);
  function filmCellWidth(width, count) {
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
    const gap = Math.min(3.75 * rem, Math.max(1.5 * rem, innerWidth * 0.03));
    const left = innerWidth > 960 ? ((width - gap) * 1.45) / 2.45 : width;
    const filmGap = Math.min(0.7 * rem, Math.max(0.3 * rem, innerWidth * 0.008));
    return (left - (count - 1) * filmGap) / count;
  }

  function ratePanel() {
    const portrait = settings.example === "portrait";
    const labels = portrait
      ? ["source", "1e-6", "2e-6", "1e-5"]
      : ["source", "5e-6", "1e-5"];
    const strip = el("div", "guide-film");
    strip.style.setProperty("--count", labels.length);
    for (const rate of labels) {
      const label = rates[rate] || "Source";
      const figure = el("figure"),
        photo = el("button"),
        img = el("img");
      photo.type = "button";
      const key = settings.example + "-" + rate;
      photo.dataset.detail = key;
      window.TailSteerPreload.group(photo,[root + key + ".webp"]);
      const title =
        "Qwen-Image-2.1 · " +
        (portrait ? "Portrait colorization" : "Object additions, turn 10") +
        " · " +
        label;
      photo.setAttribute("aria-label", "Enlarge " + title);
      img.alt = title;
      img.width = portrait ? 640 : 1024;
      img.height = portrait ? 960 : 768;
      img.decoding = "async";
      img.sizes = Math.ceil(filmCellWidth(panel.clientWidth,labels.length)) + "px";
      img.srcset = [200, 280, 400]
        .map((w) => root + key + "-" + w + ".webp " + w + "w")
        .join(",");
      img.src = root + key + "-200.webp";
      photo.append(img);
      figure.append(photo, el("figcaption", "", label));
      strip.append(figure);
    }
    const left = column(
      group("example", [
        ["portrait", "Portrait colorization"],
        ["objects", "Object additions · Turn 10"],
      ]),
      strip,
      note(
        portrait
          ? "Qwen-Image-2.1 uses the same input-image features at every denoising step, including the last. This may explain why raising the learning rate to 10⁻⁵ leaves the portrait nearly gray."
          : "Qwen · Time mixture. Compare the pear inside the red box after ten additions.",
      ),
    );
    const rows = Object.entries(data.rates).flatMap(([m, rs]) =>
      rs.map((r, i) => [i ? "" : models[m], rates[r[0]], ...r.slice(1)]),
    );
    const right = column(
      table(
        ["Model", "Peak LR", "GEdit ↑", "COA ↑", "PSNR ↑"],
        rows,
        "Fixed split · 2,000 updates",
        (i) => i === 1 || i === 2,
      ),
      note(
        "Selected rates are shaded. COA (%) and exterior PSNR (dB) are measured at turn 10.",
      ),
    );
    return [
      heading("Start with a low learning rate and increase it gradually.", "D.2 · Fig. S6 / Table S4"),
      grid(left, right),
    ];
  }
  function scopePanel() {
    const fig = el("figure", "guide-scope");
    const img = el("img");
    img.src = root + "scope.svg";
    img.alt =
      "Published layerwise comparison of generation-only and full-model weight changes in SenseNova.";
    fig.append(img);
    const rows = [
      "RISE accuracy (%) ↑",
      "Mean COA (%) ↑",
      "Exterior PSNR (dB) ↑",
      "Exterior SSIM ↑",
      "Exterior LPIPS ↓",
    ].map((name, i) => [name, data.scope[0][i + 1], data.scope[1][i + 1]]);
    return [
      heading(
        "Train the conditioning and generation branches together.",
        "D.1 · Fig. S5 / Table S3",
      ),
      grid(
        fig,
        column(
          table(
            ["SenseNova-U1.5", "Generation only", "Full model"],
            rows,
            "Trainable scope · 8.17B / 17.53B parameters",
          ),
          note("Mean COA spans turns 1–10. Exterior metrics use turn 10."),
        ),
      ),
    ];
  }
  function samplingPanel() {
    const rows = data.sampling[settings.model];
    const bars = el("div", "guide-bars");
    for (const [label, pct] of rows) {
      const r = el("div", "guide-bar-row"),
        caption = el("div", "guide-bar-heading");
      caption.append(el("span", "", label), el("strong", "", pct + "% tail"));
      const bar = el("div", "guide-bar");
      bar.style.setProperty("--tail", pct + "%");
      r.append(caption, bar);
      bars.append(r);
    }
    const steps = { klein: "47–49", sense: "43–50", qwen: "31–39" };
    const legend = el("p", "guide-bar-key");
    legend.append(
      el("span", "", "Earlier steps"),
      el("span", "", "Tail steps " + steps[settings.model]),
    );
    const measures = [
      "GEdit ↑",
      "RISE (%) ↑",
      "Mean COA (%) ↑",
      "Exterior LPIPS ↓",
    ].map((n, i) => [n, rows[0][i + 2], rows[1][i + 2]]);
    return [
      heading(
        "Sample the whole trajectory while favoring the tail.",
        "D.3 · Fig. S7 / Table S5",
      ),
      group("model", Object.entries(models)),
      grid(
        column(bars, legend, note("Time mixture · ρ = 0.8, β = 3.")),
        table(
          ["Metric", "Fixed split", "Time mixture"],
          measures,
          "Matched sampler ablation",
        ),
      ),
    ];
  }
  function svgElement(tag, attrs) {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  }
  function blendPanel() {
    const selected = data.blend.find((r) => r[0] === settings.ratio);
    const fig = el("figure", "guide-plot");
    fig.append(
      el("figcaption", "", "Preservation weight in the velocity target (%)"),
    );
    const svg = svgElement("svg", {
      viewBox: "0 0 440 176",
      role: "img",
      "aria-label":
        "Preservation supervision weights at native steps 46 through 49: 0, " +
        selected[1] +
        ", " +
        selected[2] +
        ", 100 percent.",
    });
    const x = (i) => 42 + 124 * i,
      y = (n) => 143 - 1.17 * Number(n);
    function label(xx, yy, value, anchor = "middle") {
      const t = svgElement("text", { x: xx, y: yy, "text-anchor": anchor });
      t.textContent = value;
      svg.append(t);
    }
    for (const n of [0, 50, 100]) {
      svg.append(
        svgElement("line", {
          x1: 42,
          x2: 414,
          y1: y(n),
          y2: y(n),
          class: "guide-gridline",
        }),
      );
      label(29, y(n) + 4, n, "end");
    }
    for (const r of [...data.blend.filter((r) => r !== selected), selected]) {
      const values = [0, r[1], r[2], 100],
        active = r === selected;
      svg.append(
        svgElement("polyline", {
          points: values.map((v, i) => x(i) + "," + y(v)).join(" "),
          class: active ? "guide-line current" : "guide-line",
        }),
      );
      if (active)
        values.forEach((v, i) =>
          svg.append(
            svgElement("circle", {
              cx: x(i),
              cy: y(v),
              r: 4,
              class: "guide-point",
            }),
          ),
        );
    }
    [46, 47, 48, 49].forEach((v, i) => label(x(i), 167, v));
    fig.append(
      svg,
      note(
        "Native step · " +
          selected[1] +
          "% at step 47 · " +
          selected[2] +
          "% at step 48",
      ),
    );
    return [
      heading(
        "Blend preservation into the last updates.",
        "D.4 · Fig. S8 / Table S6",
      ),
      group(
        "ratio",
        data.blend.map((r) => [
          r[0],
          "r = " + r[0] + (r[0] === "1" ? " · default" : ""),
        ]),
      ),
      grid(
        fig,
        table(
          ["Odds ratio", "RISE ↑", "Mean COA ↑", "PSNR ↑", "LPIPS ↓"],
          data.blend.map((r) => [r[0], r[3], r[4], r[6], r[7]]),
          "FLUX.2 [klein] · Exterior metrics at turn 10",
          (i) => data.blend[i] === selected,
        ),
      ),
    ];
  }
  function precisionPanel() {
    const flow = el("div", "guide-precision");
    for (const [type, steps] of [
      ["BF16", ["Trainable weights", "Forward pass"]],
      ["FP32", ["Velocity targets", "Loss", "Gradient reduction"]],
    ]) {
      const lane = el("div", "guide-lane");
      lane.append(el("strong", "", type));
      const sequence = el("div", "guide-steps");
      steps.forEach((s, i) => {
        if (i) sequence.append(el("span", "guide-arrow", "→"));
        sequence.append(el("span", "", s));
      });
      lane.append(sequence);
      flow.append(lane);
    }
    return [
      heading("Start with BF16 trainable weights.", "D.5 · Precision pilot"),
      flow,
      note(
        "In the Klein pilot, FP32 master weights with a BF16 forward pass produced smoother outputs with less fine detail.",
      ),
    ];
  }
  function weightsPanel() {
    const index = settings.measure === "delta" ? 2 : 1;
    const rows = data.weights.map(([name, ...models]) => [
      name,
      ...models.map((m) => (m ? m[index] : "—")),
    ]);
    const view = table(
      ["Parameter group", "FLUX.2 [klein]", "Qwen-Image-2.1", "SenseNova-U1.5"],
      rows,
      settings.measure === "delta"
        ? "Relative weight change (%)"
        : "Share of BF16 weights that changed (%)",
    );
    const max = Math.max(
      ...rows.flatMap((r) =>
        r
          .slice(1)
          .filter((v) => v !== "—")
          .map(Number),
      ),
    );
    [...view.querySelectorAll("tbody tr")].forEach((tr, i) => {
      if (i === rows.length - 1) tr.classList.add("guide-total");
      [...tr.querySelectorAll("td")].forEach((cell) => {
        if (cell.textContent !== "—")
          cell.style.setProperty(
            "--shade",
            0.04 + 0.4 * Math.sqrt(Number(cell.textContent) / max),
          );
      });
    });
    view.classList.add("guide-heat");
    return [
      heading(
        "Most pretrained weights stay at their initial values.",
        "D.6 · Table S7",
      ),
      group("measure", [
        ["delta", "Relative change"],
        ["share", "Weights changed"],
      ]),
      view,
      note("2,000 updates · A dash marks a module absent from that backbone."),
    ];
  }
  const views = {
    rates: ratePanel,
    scope: scopePanel,
    sampling: samplingPanel,
    blend: blendPanel,
    precision: precisionPanel,
    weights: weightsPanel,
  };
  async function paint() {
    if (!section.hasAttribute("data-in-view")) return;
    const key = topic + JSON.stringify(settings);
    if (rendered === key) return;
    try {
      if (!data) {
        fetching ??= fetch(
          root + "measurements.json?v=" + section.dataset.metrics,
        )
          .then((r) => {
            if (!r.ok) throw new Error();
            return r.json();
          })
          .finally(() => {
            fetching = null;
          });
        data = await fetching;
      }
      if (!section.hasAttribute("data-in-view") || key !== topic + JSON.stringify(settings)) return;
      panel.replaceChildren(...views[topic]());
      rendered = key;
    } catch {
      if (!section.hasAttribute("data-in-view")) return;
      const b = el("button", "guide-retry", "Reload training results");
      b.type = "button";
      b.onclick = paint;
      panel.replaceChildren(b);
    }
  }
  function select(t, focus = false) {
    topic = t.dataset.topic;
    tabs.forEach((b) => {
      b.setAttribute("aria-selected", String(b === t));
      b.tabIndex = b === t ? 0 : -1;
    });
    panel.setAttribute("aria-labelledby", t.id);
    if (focus) t.focus();
    paint();
  }
  tabs.forEach((t, i) => {
    t.onclick = () => select(t);
    t.onkeydown = (e) => {
      const k = {
        Home: 0,
        End: tabs.length - 1,
        ArrowLeft: (i + tabs.length - 1) % tabs.length,
        ArrowRight: (i + 1) % tabs.length,
      }[e.key];
      if (k !== undefined) {
        e.preventDefault();
        select(tabs[k], true);
      }
    };
  });
  panel.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.choice) {
      settings[b.dataset.choice] = b.value;
      paint();
      panel
        .querySelector(
          'button[data-choice="' + b.dataset.choice + '"][aria-pressed=true]',
        )
        ?.focus({ preventScroll: true });
    }
    if (b.dataset.detail) {
      const img = dialog.querySelector("img"),
        name = b.querySelector("img").alt,
        owner = {};
      dialog.querySelector("#guide-detail-label").textContent = name;
      const preview = b.querySelector("img");
      if (preview.naturalWidth) img.src = preview.currentSrc || preview.src;
      else img.removeAttribute("src");
      const width = Number(preview.getAttribute("width"));
      const height = Number(preview.getAttribute("height"));
      img.width = width;
      img.height = height;
      img.alt = name;
      dialog.showModal();
      detailOwner = owner;
      const queue = window.TailSteerImages;
      const frame = img.parentElement;
      frame.style.setProperty("--guide-width", `min(${width}px, 78vw, ${76 * width / height}svh)`);
      frame.style.aspectRatio = width + "/" + height;
      async function load() {
        queue.detailState(frame, [frame], "loading");
        try {
          const [full] = await queue.originals([root + b.dataset.detail + ".webp"],owner);
          if (!dialog.open || detailOwner !== owner) return;
          img.src = full.src;
          await img.decode();
          if (dialog.open && detailOwner === owner) queue.detailState(frame,[frame],"ready");
        } catch (error) {
          if (error.name === "AbortError" || !dialog.open || detailOwner !== owner) return;
          queue.detailState(frame,[frame],"error");
          queue.retryDetail(frame,load);
        }
      }
      load();
    }
  });
  dialog.querySelector("button").onclick = () => dialog.close();
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    dialog.querySelector(".media-retry")?.remove();
    if (detailOwner) window.TailSteerImages.cancel(detailOwner);
    detailOwner = null;
    dialog.querySelector("img").removeAttribute("src");
  });
  window.TailSteerPreload.register("guide", (tier, width) => {
    const showObjects = settings.example === "objects";
    const objects = tier === 0 ? showObjects : !showObjects;
    const stem = objects ? "objects-" : "portrait-";
    const positive = objects ? ["source", "5e-6", "1e-5"] : ["source", "1e-6", "2e-6", "1e-5"];
    const maxWidth = parseFloat(getComputedStyle(panel.parentElement).maxWidth);
    const cell = filmCellWidth(Math.min(width, maxWidth), positive.length);
    const w = [200, 280, 400].find((w) => w >= Math.ceil(cell) * devicePixelRatio) || 400;
    const previews = positive.map((rate) => root + stem + rate + "-" + w + ".webp");
    if (tier === 0) previews.unshift(root + "measurements.json?v=" + section.dataset.metrics);
    else previews.push(root + "scope.svg");
    return { previews, originals: tier === 0 ? [root + stem + positive[1] + ".webp"] : [] };
  });

  new MutationObserver(paint).observe(section, {
    attributes: true,
    attributeFilter: ["data-in-view"],
  });
  document.addEventListener("DOMContentLoaded", paint, { once: true });
})();
