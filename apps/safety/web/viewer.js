// 3D 캐릭터 패널 (S5-A): 서버가 보내는 2D 관절 17점을 3D 관절 인형으로 보여 준다.
// S5-B에서 3D 자세 추정 + 리깅 캐릭터(GLB)로 교체 예정. 패널 틀(카메라·시점 버튼·사람 고르기)은 그대로 쓴다.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { loadCharacter, poseCharacter, hideCharacter } from "./character.js";

const SKELETON = [[0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
const STATE_COLOR = { NORMAL: 0x22c55e, FALLING: 0xf59e0b, DOWN: 0xef4444, WAIT: 0x9aa3b2 };
const HEIGHT = 1.7;    // 사람 박스의 긴 변을 이 크기로 맞춘다
const SMOOTH = 0.5;    // 프레임 사이 보간 (클수록 빨리 따라감)
const VIEWS = { front: [0, 1.2, 4], top: [0, 5, 0.01], side: [4, 1.2, 0] };

const box = document.getElementById("char");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 4 / 3, 0.1, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.9, 0);
scene.add(new THREE.GridHelper(6, 12, 0x3a4150, 0x262b35));
scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 2));
const sun = new THREE.DirectionalLight(0xffffff, 1.2);
sun.position.set(2, 4, 3);
scene.add(sun);
loadCharacter(scene);

const joints = Array.from({ length: 17 }, () => {
  const m = new THREE.Mesh(new THREE.SphereGeometry(0.045, 12, 8), new THREE.MeshStandardMaterial({ color: 0xffffff }));
  scene.add(m);
  return m;
});
const boneGeo = new THREE.BufferGeometry();
boneGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(SKELETON.length * 6), 3));
const boneMat = new THREE.LineBasicMaterial({ color: STATE_COLOR.WAIT });
const stick = new THREE.LineSegments(boneGeo, boneMat);
scene.add(stick);
const targets = Array.from({ length: 17 }, () => new THREE.Vector3());
let visible = new Array(17).fill(false);
let has3d = false;          // 3D가 있으면 캐릭터, 없으면 막대 인형
let shownState = "WAIT";
let live = true;            // false면 검출이 끊겨 마지막 모습을 유지하는 중
let showStick = false;      // [뼈대] 버튼: 캐릭터 위에 막대 인형 겹쳐 보기 (디버그)

function setView(name) {
  camera.position.set(...VIEWS[name]);
  controls.update();
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === name));
}

function resize() {
  const w = box.clientWidth, h = box.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

function pickPerson(people) {
  return people.find((p) => p.event === "fall") || people.find((p) => p.state === "DOWN") || people[0];
}

function toWorld(p) {
  // 서 있으면 세로 평면에 세우고(가장 아래 관절을 바닥에), DOWN이면 바닥 평면에 눕힌다 (2D만으로 만드는 임시 규칙, S5-B에서 3D 추정으로 교체)
  const [x1, y1, x2, y2] = p.box;
  const scale = HEIGHT / Math.max(x2 - x1, y2 - y1, 1);
  const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
  const seen = p.kpts.filter((k) => k[2]);
  const bottom = seen.length ? Math.max(...seen.map((k) => k[1])) : y2;
  if (p.state === "DOWN") return p.kpts.map(([x, y]) => new THREE.Vector3((x - cx) * scale, 0.1, (y - cy) * scale));
  return p.kpts.map(([x, y]) => new THREE.Vector3((x - cx) * scale, (bottom - y) * scale, 0));
}

function from3d(p) {
  // 3D 변환기 결과: 골반 기준 3D 관절(m)을 골반 높이만큼 띄워 바닥에 맞춘다
  return p.kpts3d.map(([x, y, z]) => new THREE.Vector3(x, y + p.hip_h, z));
}

function update(people) {
  const p = people.length ? pickPerson(people) : null;
  has3d = Boolean(p && p.kpts3d);
  shownState = p ? p.state : "WAIT";
  live = p ? p.live !== false : true;
  document.getElementById("char-id").textContent = p ? `ID ${p.id} · ${p.state}${p.kpts3d ? " · 3D" : ""}` : "사람 없음";
  if (p && p.live === false) document.getElementById("char-id").textContent += " · 끊김";
  if (!p) {
    visible.fill(false);
    return;
  }
  (p.kpts3d ? from3d(p) : toWorld(p)).forEach((v, i) => targets[i].copy(v));
  visible = p.kpts3d ? new Array(17).fill(true) : p.kpts.map((k) => k[2]);
  boneMat.color.setHex(STATE_COLOR[p.state] ?? STATE_COLOR.WAIT);
}

function drawBones() {
  const pos = boneGeo.attributes.position;
  SKELETON.forEach(([a, b], i) => {
    const A = joints[a].position, B = visible[a] && visible[b] ? joints[b].position : A;
    pos.setXYZ(i * 2, A.x, A.y, A.z);
    pos.setXYZ(i * 2 + 1, B.x, B.y, B.z);
  });
  pos.needsUpdate = true;
}

function animate() {
  const stickOn = showStick || !has3d;
  joints.forEach((m, i) => {
    m.visible = visible[i] && stickOn;
    m.position.lerp(targets[i], SMOOTH);
  });
  stick.visible = stickOn;
  drawBones();
  if (has3d) poseCharacter(joints.map((m) => m.position), shownState, live);
  else hideCharacter();
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}

document.querySelectorAll("[data-view]").forEach((b) => (b.onclick = () => setView(b.dataset.view)));
const stickBtn = document.createElement("button");
stickBtn.textContent = "뼈대";
stickBtn.onclick = () => { showStick = !showStick; stickBtn.classList.toggle("on", showStick); };
document.querySelector("[data-view]").parentElement.appendChild(stickBtn);
new ResizeObserver(resize).observe(box);
setView("front");
resize();
animate();
window.viewer = { update };

// 화면 유지: 사람이 잠깐(0.5초) 안 잡혀도 마지막 모습을 유지 (판단과 무관, 깜빡임 방지)
const HOLD_MS = 500;
let heldPeople = [];
let heldAt = 0;
const rawUpdate = window.viewer.update;
window.viewer.update = (people) => {
  const now = performance.now();
  if (people && people.length) { heldPeople = people; heldAt = now; return rawUpdate(people); }
  if (now - heldAt < HOLD_MS) return rawUpdate(heldPeople.map((q) => ({ ...q, live: false })));
  return rawUpdate(people || []);
};
