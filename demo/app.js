// Relit les prédictions de results/ (voir scripts/export_demo.py) et démonte les maisons
// selon la classe de chaque point : les vraies à gauche, celles du réseau à droite.
const COLORS = { mur: "#868d8b", toit: "#a9503c", porte: "#1f6b57", "fenêtre": "#3b7eb0" };
// Les classes gardent leur nom français dans maisons.json ; chaque page choisit ses mots par <html lang>.
const WORDS = {
  fr: {
    types: { farmhouse: "Ferme", palazzo: "Palais", townhouse: "Maison de ville", villa: "Villa" },
    parts: { mur: "Mur", toit: "Toit", porte: "Porte", "fenêtre": "Fenêtre" },
    from: { mur: "du mur", toit: "du toit", porte: "d'une porte", "fenêtre": "d'une fenêtre" },
    house: (type, number) => `${type} n° ${number}`,
    score: (house, model, wrong, total) => `des points justes sur cette maison (${house}), avec ${model} : ${wrong} erreurs sur ${total}.`,
    confusion: (count, from, to, model) => `L'erreur la plus fréquente ici : ${count} points ${from} rangés avec « ${to} ». Les points cerclés sont ceux que ${model} classe mal ; ils portent la couleur de la pièce qu'il a choisie.`,
    truth: (house) => `${house}, points colorés selon leur vraie pièce.`,
    guess: (model, score) => `La même maison selon ${model} : ${score} de points justes.`,
    stop: "Arrêter la rotation",
    spin: "Faire tourner",
  },
  en: {
    types: { farmhouse: "Farmhouse", palazzo: "Palazzo", townhouse: "Townhouse", villa: "Villa" },
    parts: { mur: "Wall", toit: "Roof", porte: "Door", "fenêtre": "Window" },
    from: { mur: "wall", toit: "roof", porte: "door", "fenêtre": "window" },
    house: (type, number) => `${type} ${number}`,
    score: (house, model, wrong, total) => `of points correct on this house (${house}) with ${model}: ${wrong} errors out of ${total}.`,
    confusion: (count, from, to, model) => `The most common error here: ${count} ${from} points labeled “${to}”. Circled points are the ones ${model} gets wrong; they take the color of the part it chose.`,
    truth: (house) => `${house}, points colored by their true part.`,
    guess: (model, score) => `The same house according to ${model}: ${score} of points correct.`,
    stop: "Stop rotating",
    spin: "Rotate",
  },
};
const LANG = document.documentElement.lang === "en" ? "en" : "fr";
const LOCALE = { fr: "fr-FR", en: "en-US" }[LANG];
const T = WORDS[LANG];
const TILT = 0.42;

const $ = (id) => document.getElementById(id);
const percent = (v) => new Intl.NumberFormat(LOCALE, { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(v);
const ratio = (v) => new Intl.NumberFormat(LOCALE, { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(v);
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

const [data, raw] = await Promise.all([
  fetch("/maisons.json").then((r) => r.json()),
  fetch("/maisons.bin").then((r) => r.arrayBuffer()),
]);
const N = data.points;
const houses = data.houses.map((house, h) => {
  const at = h * N * 9;
  const classes = (k) => new Uint8Array(raw, at + 6 * N + k * N, N);
  return {
    ...house,
    xyz: new Int16Array(raw, at, 3 * N),
    truth: classes(0),
    guess: Object.fromEntries(data.models.map((m, i) => [m, classes(i + 1)])),
  };
});

const state = { house: 0, model: data.models[0], apart: calm ? 1 : 0, errors: false, angle: 0.7, spin: !calm, drag: null };
// Le lien vers l'autre langue emporte la maison et le réseau choisis : #3-pointnet.
const [, wantedHouse, wantedModel] = location.hash.match(/^#(\d+)-(\w+)$/) ?? [];
if (houses[wantedHouse - 1] && data.models.includes(wantedModel)) Object.assign(state, { house: wantedHouse - 1, model: wantedModel });

/** Déplacement d'une pièce : le toit monte, les ouvertures s'écartent des murs. */
function shift(name, x, y, k) {
  if (name === "toit") return [0, 0, 0.62 * k];
  const out = name === "porte" ? 0.62 : name === "fenêtre" ? 0.3 : 0;
  const r = Math.hypot(x, y) || 1;
  return [(x / r) * out * k, (y / r) * out * k, 0];
}

const ink = Object.values(COLORS).map(shades);
/** Une teinte claire au loin, franche devant : la profondeur se lit sans lumière. */
function shades(hex) {
  const rgb = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  return Array.from({ length: 8 }, (_, i) => {
    const k = 0.5 * (1 - i / 7);
    return `rgb(${rgb.map((c) => Math.round(c + (237 - c) * k)).join(" ")})`;
  });
}

function draw(canvas, house, labels, { apart = 0, errors = false, angle = state.angle, size = 2.6, room = 1.5 } = {}) {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const scale = Math.min(w / (2 * room), h / (room * 1.46));
  const [c, s, ct, st] = [Math.cos(angle), Math.sin(angle), Math.cos(TILT), Math.sin(TILT)];
  const dots = [];
  for (let i = 0; i < N; i++) {
    const wrong = labels[i] !== house.truth[i];
    if (errors && !wrong && labels !== house.truth) continue;
    let x = house.xyz[3 * i] / 32767, y = house.xyz[3 * i + 1] / 32767, z = house.xyz[3 * i + 2] / 32767;
    const [dx, dy, dz] = shift(data.classes[labels[i]], x, y, apart);
    x += dx; y += dy; z += dz - 0.24 * apart;
    const depth = x * s + y * c;
    dots.push([w / 2 + (x * c - y * s) * scale, h / 2 - (z * ct + depth * st) * scale, depth, labels[i], wrong]);
  }
  dots.sort((a, b) => b[2] - a[2]);
  for (const [x, y, depth, label, wrong] of dots) {
    const near = Math.max(0, Math.min(7, Math.round((1 - depth) * 3.5)));
    const r = size * (0.8 + near * 0.05) * (wrong ? 1.25 : 1);
    g.beginPath();
    g.arc(x, y, r, 0, 7);
    g.fillStyle = ink[label][near];
    g.fill();
    if (wrong) {
      g.lineWidth = 1.2;
      g.strokeStyle = "#1c2624";
      g.stroke();
    }
  }
}

function frame() {
  const house = houses[state.house];
  const small = innerWidth < 600;
  const view = { apart: state.apart, size: small ? 1.5 : 2.7, room: small ? 1.38 : 1.5 };
  draw($("truth"), house, house.truth, view);
  draw($("guess"), house, house.guess[state.model], { ...view, errors: state.errors });
}

function text() {
  const house = houses[state.house];
  const guess = house.guess[state.model];
  const score = house.models[state.model];
  const model = state.model === "pointnet2" ? "PointNet++" : "PointNet";
  const name = T.house(T.types[house.type], house.number);
  const wrong = guess.reduce((n, g, i) => n + (g !== house.truth[i]), 0);
  $("acc").textContent = percent(score.accuracy);
  $("acc-text").textContent = T.score(name.toLowerCase(), model, wrong, N.toLocaleString(LOCALE));
  $("classes").replaceChildren(...data.classes.map((part) => {
    const row = document.createElement("tr");
    row.innerHTML = `<th scope="row"><i class="swatch" style="background:${COLORS[part]}"></i>${T.parts[part]}</th><td>${ratio(score.iou[part])}</td><td>${ratio(data.test[state.model].iou[part])}</td>`;
    return row;
  }));
  const pairs = {};
  guess.forEach((g, i) => { if (g !== house.truth[i]) pairs[`${house.truth[i]}-${g}`] = (pairs[`${house.truth[i]}-${g}`] ?? 0) + 1; });
  const [[pair, count]] = Object.entries(pairs).sort((a, b) => b[1] - a[1]);
  const [from, to] = pair.split("-").map((i) => data.classes[i]);
  $("confusion").textContent = T.confusion(count, T.from[from], T.parts[to].toLowerCase(), model);
  $("truth").setAttribute("aria-label", T.truth(name));
  $("guess").setAttribute("aria-label", T.guess(model, percent(score.accuracy)));
  $("lang").hash = `${state.house + 1}-${state.model}`;
  document.querySelectorAll("[data-model]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.model === state.model));
  [...$("houses").children].forEach((b, i) => {
    b.setAttribute("aria-pressed", i === state.house);
    b.lastElementChild.textContent = percent(houses[i].models[state.model].accuracy);
  });
}

houses.forEach((house, i) => {
  const button = document.createElement("button");
  button.type = "button";
  button.innerHTML = `<canvas aria-hidden="true"></canvas><b>${T.types[house.type]}</b><span></span>`;
  button.addEventListener("click", () => { state.house = i; text(); frame(); });
  $("houses").append(button);
});
const street = () => houses.forEach((house, i) => draw($("houses").children[i].firstElementChild, house, house.truth, { angle: 0.6, size: 0.9, room: 1.05 }));

document.querySelectorAll("[data-model]").forEach((b) => b.addEventListener("click", () => { state.model = b.dataset.model; text(); frame(); }));
let opening = !calm;
$("apart").addEventListener("input", (e) => { opening = false; state.apart = e.target.value / 100; frame(); });
$("errors").addEventListener("change", (e) => { state.errors = e.target.checked; frame(); });
const spinLabel = () => { $("spin").textContent = state.spin ? T.stop : T.spin; };
$("spin").addEventListener("click", () => { state.spin = !state.spin; spinLabel(); });
for (const canvas of [$("truth"), $("guess")]) {
  canvas.addEventListener("pointerdown", (e) => { state.drag = { x: e.clientX, angle: state.angle }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => { if (state.drag) { state.angle = state.drag.angle - (e.clientX - state.drag.x) * 0.008; frame(); } });
  for (const end of ["pointerup", "pointercancel"]) canvas.addEventListener(end, () => { state.drag = null; });
}
addEventListener("resize", () => { street(); frame(); });

let last = performance.now(), wait = 0.6;
function tick(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (opening && (wait -= dt) < 0) {
    state.apart = Math.min(1, state.apart + dt / 1.4);
    $("apart").value = 100 * state.apart;
    opening = state.apart < 1;
  }
  if (state.spin && !state.drag) state.angle += dt * 0.28;
  if (opening || (state.spin && !state.drag)) frame();
  requestAnimationFrame(tick);
}
if (!calm) $("apart").value = 0;
spinLabel(); text(); street(); frame();
requestAnimationFrame(tick);
