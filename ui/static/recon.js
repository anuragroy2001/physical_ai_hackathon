// 3D reconstruction page: the fused iPhone scan of the table and the SAM 3D object assets, rendered with three.js.
// Data lives in static/recon/ (web copies made from tooling/outputs and media/reconstruction_assets).
// Presenting: 1 / 2 jump to a section, ← / → switch object, space pauses the auto-rotation.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const R = "/static/recon/";
const loader = new GLTFLoader();
const $ = (s) => document.querySelector(s);

function viewer(el, { linear = false } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  // The scan's vertex colours are already display colours: pass them through untouched.
  if (linear) renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  el.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.8;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x30363d, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(1, 2, 1.5);
  scene.add(sun);
  let root = null;
  const v = {
    scene, camera, controls,
    set(obj, { dir = [1, 0.8, 1], fill = 1.4 } = {}) {
      if (root) scene.remove(root);
      root = obj;
      scene.add(obj);
      const box = new THREE.Box3().setFromObject(obj);
      const c = box.getCenter(new THREE.Vector3());
      const r = box.getSize(new THREE.Vector3()).length() / 2;
      controls.target.copy(c);
      camera.position.copy(c).add(new THREE.Vector3(...dir).normalize().multiplyScalar(r * fill / Math.tan((camera.fov * Math.PI) / 360)));
      camera.near = r / 100; camera.far = r * 20; camera.updateProjectionMatrix();
      el.querySelector(".loading")?.remove();
    },
  };
  const resize = () => {
    const { clientWidth: w, clientHeight: h } = el;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(el);
  resize();
  // Render only while on screen: keeps two WebGL views cheap on a presentation laptop.
  let visible = true;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(el);
  renderer.setAnimationLoop(() => { if (visible) { controls.update(); renderer.render(scene, camera); } });
  return v;
}

const load = (url) => new Promise((ok, bad) => loader.load(url, (g) => ok(g.scene), undefined, bad));

// ---- 1. scene ----
const sceneView = viewer($("#scene-view"), { linear: true });
const sceneCache = {};
async function showScene(name) {
  if (!sceneCache[name]) {
    const s = await load(`${R}${name}.glb`);
    s.traverse((o) => { if (o.isMesh) o.material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }); });
    const g = new THREE.Group();
    g.rotation.x = -Math.PI / 2; // MuJoCo frame is Z-up, three.js is Y-up
    g.add(s);
    sceneCache[name] = g;
  }
  sceneView.set(sceneCache[name], { dir: [0.9, 1.1, 0.7], fill: 0.72 });
}
showScene("table_latest");
segment("#scene-seg", "s", showScene);

const video = $("#scan-video");
segment("#vid-seg", "v", (v) => { video.src = `${R}scan_${v}.mp4`; video.play(); });

// ---- 2. assets ----
const OBJ = {
  wooden_cube: { prompt: "wooden cube", panel: true },
  plastic_bowl: { prompt: "plastic bowl", panel: true },
  metal_bowl: { prompt: "metal bowl" },
  tissue_ball: { prompt: "tissue ball" },
};
const meta = await fetch(`${R}assets/meta.json`).then((r) => r.json());
const meshView = viewer($("#mesh-view"));
meshView.controls.autoRotateSpeed = 2.2;
const meshCache = {};
const order = Object.keys(OBJ);
let current = null;

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
const prettyXml = (x) => esc(x.trim())
  .replace(/(&lt;\/?)([\w]+)/g, '$1<span class="t">$2</span>')
  .replace(/(\w+)=("[^"]*")/g, '$1=<span class="a">$2</span>');

async function showObject(key) {
  current = key;
  const o = OBJ[key], m = meta[key], d = `${R}assets/${key}/`;
  $("#prompt").textContent = o.prompt;
  $("#panel").innerHTML = o.panel
    ? `<img src="${d}panel.jpg" alt="raw, SAM 3 detection and depth for ${o.prompt}">`
    : `<img src="${d}raw.jpg" alt="raw Orbbec frame"><img src="${d}sam3.jpg" alt="SAM 3 mask">`;
  $("#panel-note").textContent = o.panel ? "raw · SAM 3 detection · depth" : "raw · SAM 3 mask";
  $("#mesh-note").textContent = `${m.faces.toLocaleString()} faces · textured`;
  const cm = m.size_m.map((s) => (s * 100).toFixed(1)).join(" × ");
  $("#stats").innerHTML = [
    ["SAM 3 score", m.score.toFixed(2)],
    ["size (cm)", cm],
    ["depth", `${Math.round(m.depth_mm)} mm`],
    ["SAM 3D time", `${Math.round(m.elapsed_s)} s`],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  $("#xml").innerHTML = prettyXml(m.xml);
  document.querySelectorAll("#objs button").forEach((b) => b.classList.toggle("on", b.dataset.o === key));
  if (!meshCache[key]) meshCache[key] = await load(`${d}mesh.glb`);
  if (current === key) meshView.set(meshCache[key], { dir: [1, 0.9, 1.2], fill: 1.15 });
}
showObject("wooden_cube");
segment("#objs", "o", showObject);
// preload the other meshes so switching during the talk is instant
order.slice(1).forEach((k) => load(`${R}assets/${k}/mesh.glb`).then((s) => (meshCache[k] ??= s)));

// ---- presenting ----
function segment(sel, key, fn) {
  $(sel).addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    $(sel).querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    fn(b.dataset[key]);
  });
}
const go = (id) => document.getElementById(id).scrollIntoView({ behavior: "smooth" });
document.querySelectorAll(".flow-strip li[data-go]").forEach((li) => li.addEventListener("click", () => go(li.dataset.go)));
addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea")) return;
  if (e.key === "1") go("scene");
  else if (e.key === "2") go("assets");
  else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    const i = (order.indexOf(current) + (e.key === "ArrowRight" ? 1 : order.length - 1)) % order.length;
    showObject(order[i]);
  } else if (e.key === " ") {
    e.preventDefault();
    for (const v of [sceneView, meshView]) v.controls.autoRotate = !v.controls.autoRotate;
  }
});
// light up the strip steps for the section on screen
const io = new IntersectionObserver((es) => es.forEach((e) => {
  if (e.isIntersecting) document.querySelectorAll(".flow-strip li").forEach((li) => li.classList.toggle("hot", li.dataset.go === e.target.id));
}), { threshold: 0.5 });
document.querySelectorAll(".stage").forEach((s) => io.observe(s));
