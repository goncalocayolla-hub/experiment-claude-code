// Interactive 360° viewer for the W17 replica (three.js, bundled into one HTML file).
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';

const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
const envTex = pmrem.fromScene(new RoomEnvironment(), 0.035).texture;
scene.environment = envTex;

const THEMES = {
  dark: { bg: 0x0d0e10, floor: 0x0c0d0f, fog: 0x0d0e10, env: 1.0, shadow: 0.85 },
  light: { bg: 0xeceef0, floor: 0xf4f5f6, fog: 0xeceef0, env: 0.9, shadow: 0.9 },
};
let theme = 'light';

const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 200);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 1.6;
controls.maxDistance = 16;
controls.maxPolarAngle = Math.PI / 2 - 0.03;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.9;
controls.target.set(0, 0.42, 0);

// lighting: soft key with shadows + hemisphere fill; reflections come from the room environment
const hemi = new THREE.HemisphereLight(0xffffff, 0x222222, 0.6);
scene.add(hemi);
const key = new THREE.DirectionalLight(0xffffff, 2.2);
key.position.set(3, 7, 4);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.camera.left = -4; key.shadow.camera.right = 4;
key.shadow.camera.top = 4; key.shadow.camera.bottom = -4;
key.shadow.bias = -0.0004;
key.shadow.radius = 6;
scene.add(key);

// seamless "infinite" studio floor: receives shadows only, background shows through
const floorMat = new THREE.ShadowMaterial({ opacity: 0.22 });
const floor = new THREE.Mesh(new THREE.CircleGeometry(40, 96), floorMat);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);
// soft contact shadow under the car
const shadowTex = (() => {
  const c = document.createElement('canvas'); c.width = c.height = 256;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(128, 128, 10, 128, 128, 128);
  grd.addColorStop(0, 'rgba(0,0,0,0.85)'); grd.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 256, 256);
  return new THREE.CanvasTexture(c);
})();
const contact = new THREE.Mesh(new THREE.PlaneGeometry(6.4, 2.6),
  new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false }));
contact.rotation.x = -Math.PI / 2;
contact.position.y = 0.002;
scene.add(contact);

function applyTheme(t) {
  theme = t;
  const th = THEMES[t];
  scene.background = new THREE.Color(th.bg);
  scene.fog = null;
  floorMat.opacity = t === 'light' ? 0.22 : 0.5;
  scene.environmentIntensity = th.env;
  document.body.dataset.theme = t;
}
applyTheme('light');

// ---- livery shader: the same signed-distance livery the Cycles renders use,
// evaluated per pixel so paint edges stay razor sharp at any zoom.
const LIVERY_GLSL = `
varying vec3 vLiv;
float gGap = 0.0;
float i10(float x, float X[10], float V[10]){
  if (x <= X[0]) return V[0];
  if (x >= X[9]) return V[9];
  float r = V[0];
  for (int i = 0; i < 9; i++) if (x >= X[i] && x < X[i+1]) r = mix(V[i], V[i+1], (x - X[i]) / (X[i+1] - X[i]));
  return r;
}
float i7(float x, float X[7], float V[7]){
  if (x <= X[0]) return V[0];
  if (x >= X[6]) return V[6];
  float r = V[0];
  for (int i = 0; i < 6; i++) if (x >= X[i] && x < X[i+1]) r = mix(V[i], V[i+1], (x - X[i]) / (X[i+1] - X[i]));
  return r;
}
bool inBox(vec3 p, vec3 c, vec3 h, float pad){ vec3 d = abs(p - c) - h - pad; return max(d.x, max(d.y, d.z)) <= 0.0; }
float aa(float d){ float w = max(fwidth(d), 1e-5); return smoothstep(-w, w, d); }
`;
// identical to sdf_body.livery_fields(): gloss black, teal swoosh + nose pin-lines,
// chrome fade at the nose tip, panel shut-lines.
const LIVERY_MAIN = `
{
  float TX[10] = float[10](-2.00,-1.70,-1.30,-0.85,-0.45,0.00,0.30,0.62,0.88,0.99);
  float TCZ[10] = float[10](0.340,0.360,0.370,0.370,0.370,0.330,0.260,0.190,0.138,0.118);
  float THW[10] = float[10](0.200,0.240,0.250,0.228,0.185,0.140,0.114,0.094,0.072,0.040);
  float THH[10] = float[10](0.260,0.282,0.292,0.290,0.225,0.140,0.100,0.066,0.040,0.024);
  float SX[7] = float[7](-3.05,-2.75,-2.30,-1.80,-1.30,-0.97,-0.96);
  float SZ[7] = float[7](0.250,0.300,0.398,0.478,0.546,0.560,0.560);
  float SW[7] = float[7](0.000,0.012,0.014,0.013,0.010,0.007,0.007);
  float PX[7] = float[7](-2.80,-2.30,-1.80,-1.30,-0.97,-0.96,-0.95);
  float PZ[7] = float[7](0.330,0.420,0.500,0.560,0.572,0.572,0.572);
  vec3 p = vec3(vLiv.x, abs(vLiv.y), vLiv.z);
  float x = p.x, y = p.y, z = p.z;
  float cz = i10(x, TX, TCZ), hw = i10(x, TX, THW), hh = i10(x, TX, THH);
  float dNose = x > -0.92 ? z - (cz + 0.20 * hh) : -1.0;
  float tp = i7(x, PX, PZ);
  bool inpod = y > 0.24 && x < -0.96 && x > -2.80;
  float dPod = inpod ? z - tp : -1.0;
  float dPanel = y > 0.45 ? min(min(x + 1.50, -0.99 - x), min(z - 0.470, 0.536 - z)) : -1.0;
  float dS = max(max(dNose, dPod), dPanel);
  if (inpod && x < -1.22 && x > -2.62 && dPod > 0.0) {
    float ph = mod(x - 0.9 * y, 0.16) - 0.08;
    float dStr = 0.0225 - abs(ph);
    if (dStr > -0.01) dS = min(dS, -dStr);
  }
  float zc = i7(x, SX, SZ), w = i7(x, SX, SW);
  float d1 = (x > -3.05 && x < -0.97 && y > 0.20) ? w - abs(z - zc) : -1.0;
  float d2 = (x > -0.92 && x < 0.95 && z > cz + 0.35 * hh) ? 0.0045 - abs(y - 0.62 * hw) : -1.0;
  float dT = max(d1, d2);
  float g1 = z > 0.18 ? abs(x - 0.02) : 9.0;
  float g2 = (z > 0.30 && x < -1.80) ? abs(x - (-2.06 + 0.45 * (z - 0.60))) : 9.0;
  float g3 = (x < -1.30 && x > -2.6 && y > 0.30) ? abs(z - (0.30 - 0.10 * (x + 1.3))) : 9.0;
  float dG = 0.0011 - min(g1, min(g2, g3));
  bool blk = inBox(p, vec3(-1.13, 0.44, 0.548), vec3(0.17, 0.14, 0.06), 0.012)
          || inBox(p, vec3(-1.27, 0.0, 0.86), vec3(0.355, 0.2, 0.33), 0.0)
          || inBox(p, vec3(-1.62, 0.0, 0.84), vec3(0.12, 0.074, 0.092), 0.012);
  if (blk) { dS = -0.05; dT = -0.05; dG = -0.05; }
  float ms = aa(dS), mt = aa(dT), mg = aa(dG);
  vec3 col = mix(uBlack, uSilver, ms);
  float met = mix(0.0, 1.0, ms), rough = mix(0.30, 0.20, ms);
  col = mix(col, uTeal, mt); met = mix(met, 0.25, mt); rough = mix(rough, 0.26, mt);
  col = mix(col, vec3(0.002), mg); met = mix(met, 0.0, mg); rough = mix(rough, 0.8, mg);
  gGap = mg;
  diffuseColor.rgb = col;
  diffuseColor.a = 1.0;
  metalnessFactor = met;
  roughnessFactor = rough;
}
`;
// deep gloss black under a thick clear coat (non-metallic base, mirror coat)
const _gb = {};
function glossBlack(name) {
  return _gb[name] || (_gb[name] = new THREE.MeshPhysicalMaterial({
    name, color: 0x060708, metalness: 0.0, roughness: 0.32, clearcoat: 1.0, clearcoatRoughness: 0.03 }));
}
let _cf = null;
function carbonMat() {
  return _cf || (_cf = new THREE.MeshPhysicalMaterial({
    name: 'carbon', color: 0x0b0c0e, metalness: 0.0, roughness: 0.38, clearcoat: 0.8, clearcoatRoughness: 0.06 }));
}
const carInv = { value: new THREE.Matrix4() };
function liveryMaterial() {
  const mat = new THREE.MeshPhysicalMaterial({ clearcoat: 1.0, clearcoatRoughness: 0.03, envMapIntensity: 1.2,
    vertexColors: true });
  mat.name = 'W17_livery_shader';
  mat.onBeforeCompile = (sh) => {
    sh.uniforms.uSilver = { value: new THREE.Color('#B9BCC0') };
    sh.uniforms.uBlack = { value: new THREE.Color('#08090B') };
    sh.uniforms.uTeal = { value: new THREE.Color('#00A19C') };
    sh.uniforms.uCarInv = carInv;
    // glTF is Y-up: blender (x, y, z) = three (x, -z, y)
    // positions may be quantized (meshopt), so go through the node transform:
    // world -> car-root space (= exported glTF space, metres)
    sh.vertexShader = 'varying vec3 vLiv;\nuniform mat4 uCarInv;\n' + sh.vertexShader.replace('#include <begin_vertex>',
      '#include <begin_vertex>\n vec4 lp = uCarInv * modelMatrix * vec4(transformed, 1.0);\n vLiv = vec3(lp.x, -lp.z, lp.y);');
    sh.fragmentShader = 'uniform vec3 uSilver; uniform vec3 uBlack; uniform vec3 uTeal;\n' + LIVERY_GLSL +
      sh.fragmentShader.replace('#include <metalnessmap_fragment>', '#include <metalnessmap_fragment>\n' + LIVERY_MAIN)
      .replace('#include <lights_physical_fragment>',
        '#include <lights_physical_fragment>\n material.clearcoat *= (1.0 - gGap);')
      // baked ray-traced AO lives in the vertex-colour alpha
      .replace('#include <aomap_fragment>',
        '#include <aomap_fragment>\n { float ao = mix(1.0, vColor.a, 0.9); reflectedLight.indirectDiffuse *= ao;' +
        ' reflectedLight.indirectSpecular *= mix(1.0, ao, 0.75); reflectedLight.directDiffuse *= mix(1.0, ao, 0.35); }');
  };
  return mat;
}

// ---- load the embedded model
const status = document.getElementById('status');
const bin = Uint8Array.from(atob(window.W17_GLB), (c) => c.charCodeAt(0)).buffer;
const loader = new GLTFLoader();
loader.setMeshoptDecoder(MeshoptDecoder);
loader.parse(bin, '', (gltf) => {
  const car = gltf.scene;
  const box = new THREE.Box3().setFromObject(car);
  const ctr = box.getCenter(new THREE.Vector3());
  car.position.x -= ctr.x;
  car.position.z -= ctr.z;
  car.position.y -= box.min.y - 0.0;
  car.updateMatrixWorld(true);
  carInv.value.copy(car.matrixWorld).invert();
  car.traverse((o) => {
    if (o.isMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
      const m = o.material;
      if (m && m.name && /^W17_paint/.test(m.name)) { o.material = liveryMaterial(); }
      else if (m && m.name && /^(gloss_black|halo)/.test(m.name)) { o.material = glossBlack(m.name); }
      else if (m && m.name && /^carbon(\.|$)/.test(m.name)) { o.material = carbonMat(); }
      else if (m && m.name && /silver/i.test(m.name)) { m.envMapIntensity = 1.35; }
    }
  });
  scene.add(car);
  status.classList.add('hidden');
  setView('three', true);
}, (err) => { status.textContent = 'Could not load model: ' + err; });

// ---- camera presets (car points along +x)
const VIEWS = {
  three: [3.7, 1.15, 4.2], front: [5.2, 0.62, 0.0], side: [0.0, 0.75, 6.4],
  rear: [-4.9, 1.2, -2.2], top: [0.01, 7.6, 0.0], cockpit: [1.2, 1.55, 1.6],
};
let anim = null;
function setView(name, instant = false) {
  const p = new THREE.Vector3(...VIEWS[name]);
  const tgt = new THREE.Vector3(name === 'cockpit' ? -0.3 : 0, name === 'cockpit' ? 0.6 : 0.42, 0);
  if (instant) { camera.position.copy(p); controls.target.copy(tgt); controls.update(); return; }
  anim = { p0: camera.position.clone(), p1: p, t0: controls.target.clone(), t1: tgt, start: performance.now(), dur: 900 };
  document.querySelectorAll('[data-view]').forEach((b) => b.classList.toggle('on', b.dataset.view === name));
}

document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => {
  setView(b.dataset.view);
}));
const rotBtn = document.getElementById('rotate');
function setRotate(on) { controls.autoRotate = on; rotBtn.classList.toggle('on', on); rotBtn.textContent = on ? 'Auto-rotate: on' : 'Auto-rotate: off'; }
rotBtn.addEventListener('click', () => setRotate(!controls.autoRotate));
setRotate(true);
document.getElementById('theme').addEventListener('click', () => applyTheme(theme === 'dark' ? 'light' : 'dark'));
document.getElementById('shot').addEventListener('click', () => {
  renderer.render(scene, camera);
  const a = document.createElement('a');
  a.href = canvas.toDataURL('image/png'); a.download = 'w17_view.png'; a.click();
});
controls.addEventListener('start', () => { anim = null; if (controls.autoRotate) setRotate(false); });

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.fov = w < h ? 55 : 35;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
renderer.setAnimationLoop(() => {
  if (anim) {
    const t = Math.min(1, (performance.now() - anim.start) / anim.dur);
    const k = ease(t);
    camera.position.lerpVectors(anim.p0, anim.p1, k);
    controls.target.lerpVectors(anim.t0, anim.t1, k);
    if (t >= 1) anim = null;
  }
  controls.update();
  renderer.render(scene, camera);
});
