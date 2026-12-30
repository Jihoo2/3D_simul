// 3D 캐릭터 패널 (S5-A): 서버가 보내는 2D 관절 17점을 3D 관절 인형으로 보여 준다.
// S5-B에서 3D 자세 추정 + 리깅 캐릭터(GLB)로 교체 예정. 패널 틀(카메라·시점 버튼·사람 고르기)은 그대로 쓴다.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { loadCharacter, poseCharacter, hideCharacter } from "./character.js";

const SKELETON = [[0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
const STATE_TEXT = { NORMAL: "정상", FALLING: "넘어지는 중", DOWN: "바닥", WAIT: "대기" };
const STATE_COLOR = { NORMAL: 0x22c55e, FALLING: 0xf59e0b, DOWN: 0xef4444, WAIT: 0x9aa3b2 };
const REF_DIST = 4.0;  // 실제 카메라에서 이 거리(m)에 선 사람이 3D 원점에 오게
const HEIGHT = 1.7;    // 사람 박스의 긴 변을 이 크기로 맞춘다
const SMOOTH = 0.5;        // 서버가 앞뒤 평균으로 떨림을 잡으므로 화면은 빨리 따라감
const SMOOTH_SLOW = 0.5;   // 천천히 따라가기 없앰 (서버 지연 버퍼가 끊김을 채움)
const MAX_SPEED = 6.0;     // 관절 최대 이동 속도(m/s): 자세가 갑자기 바뀌어도 넘어지듯 이어서 움직이게
let lastFrameAt = performance.now();
let lastRootSeen = null;   // 처음 나타날 때·1m 넘는 순간이동은 미끄러지지 않고 바로 옮김
let snap = false;
let lastState = "WAIT";
let lastStateAt = 0;   // 예측·끊김 중, 그리고 다시 잡힌 직후 0.6초: 천천히 이어 붙임
let slowUntil = 0;
let wasLive = true;    // 프레임 사이 보간 (클수록 빨리 따라감)
const VIEWS = { front: [0, 1.2, 4], top: [0, 5, 0.01], side: [4, 1.2, 0] };

const box = document.getElementById("char");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 4 / 3, 0.1, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.9, 0);
scene.add(new THREE.GridHelper(20, 40, 0x3a4150, 0x262b35));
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
const shadow = new THREE.Mesh(new THREE.CircleGeometry(0.35, 32),   // 발밑 그림자: 바닥과의 연결감
  new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.35, depthWrite: false }));
shadow.rotation.x = -Math.PI / 2;
scene.add(shadow);
const targets = Array.from({ length: 17 }, () => new THREE.Vector3());
let visible = new Array(17).fill(false);
let has3d = false;          // 3D가 있으면 캐릭터, 없으면 막대 인형
let shownState = "WAIT";
let live = true;            // false면 검출이 끊겨 마지막 모습을 유지하는 중
let showStick = false;      // [뼈대] 버튼: 캐릭터 위에 막대 인형 겹쳐 보기 (디버그)
let autoView = true;        // [자동] 시점: 누우면 몸의 긴 축에 수직인 방향에서 보기

function setView(name) {
  camera.position.set(...VIEWS[name]);
  controls.update();
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === name));
}

const AUTO_LERP = 0.05;      // 자동 시점 카메라가 따라가는 속도 (프레임당)
const autoPos = new THREE.Vector3();
const autoTarget = new THREE.Vector3();

function midpoint(a, b) {
  return joints[a].position.clone().add(joints[b].position).multiplyScalar(0.5);
}

const AUTO_POS = [2.5, 2.4, 4.8];      // [자동] 고정 시점: 바닥 전체를 비스듬히 위에서 (누운 몸도 방향과 상관없이 보임)
const AUTO_TARGET = [0, 0.5, -1.0];

function autoCamera() {
  // 카메라는 사람을 따라가지 않는다: 한 번 고정 시점으로 옮긴 뒤 그대로 (캐릭터만 움직임)
  autoPos.set(...AUTO_POS);
  autoTarget.set(...AUTO_TARGET);
  camera.position.lerp(autoPos, AUTO_LERP);
  controls.target.lerp(autoTarget, AUTO_LERP);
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
  // 사람 위치(root: 카메라 기준 좌우 X, 거리 Z)만큼 옮긴다. 가까울수록 앞(+z)으로
  const [rx, rz] = p.root || [0, REF_DIST];
  return p.kpts3d.map(([x, y, z]) => new THREE.Vector3(x + rx, y + p.hip_h, z + (REF_DIST - rz)));
}

function update(people) {
  const p = people.length ? pickPerson(people) : null;
  has3d = Boolean(p && p.kpts3d);
  const st = p ? p.state : "WAIT";
  if (st !== "WAIT") { lastState = st; lastStateAt = performance.now(); }
  // 넘어지는 도중 판단 보류(WAIT)가 잠깐 끼면 직전 색 유지 (화면 전용)
  shownState = st === "WAIT" && p && p.kpts3d && performance.now() - lastStateAt < 1500 ? lastState : st;
  live = !p || p.live !== false ? 1 : (p.pred ? 0.6 : 0.35);
  const nowLive = live === 1;
  if (nowLive && !wasLive) slowUntil = performance.now() + 600;   // 예측 → 관측: 툭 바뀌지 않게
  wasLive = nowLive;   // 투명도: 관측 1 / 예측 0.6 / 끊김 0.35
  document.getElementById("char-id").textContent = p ? `ID ${p.id} · ${STATE_TEXT[p.state]}${p.kpts3d ? " · 3D" : ""}` : "사람 없음";
  if (p && p.live === false) document.getElementById("char-id").textContent += p.pred ? " · 예측" : " · 끊김";
  if (!p) {
    visible.fill(false);
    lastRootSeen = null;
    return;
  }
  (p.kpts3d ? from3d(p) : toWorld(p)).forEach((v, i) => targets[i].copy(v));
  if (p.root) {
    const [rx, rz] = p.root;
    if (!lastRootSeen || Math.hypot(rx - lastRootSeen[0], rz - lastRootSeen[1]) > 1.0) snap = true;
    lastRootSeen = p.root;
  }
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

function stepJoint(pos, target, k, maxStep) {
  // 목표 쪽으로 비율 k만큼 다가가되, 한 번에 maxStep(m)보다 멀리 가지 않는다
  const move = target.clone().sub(pos).multiplyScalar(k);
  if (move.length() > maxStep) move.setLength(maxStep);
  pos.add(move);
}

function animate() {
  const now = performance.now();
  const maxStep = MAX_SPEED * Math.min((now - lastFrameAt) / 1000, 0.05);
  lastFrameAt = now;
  if (snap) {
    joints.forEach((m, i) => m.position.copy(targets[i]));
    snap = false;
  }
  const stickOn = showStick || (!has3d && shownState !== "WAIT");   // 3D 준비 전(등장 직후 판단 보류)에는 그리지 않음
  joints.forEach((m, i) => {
    m.visible = visible[i] && stickOn;
    const slow = live !== 1 || now < slowUntil || shownState === "DOWN";   // 누운 동안도 천천히
    stepJoint(m.position, targets[i], slow ? SMOOTH_SLOW : SMOOTH, maxStep);
  });
  stick.visible = stickOn;
  drawBones();
  if (autoView) autoCamera();
  const under = midpoint(11, 12);
  // 그림자: 골반 아래가 아니라 보이는 관절 전체의 평균 아래 (웅크리거나 기울어도 발밑에 붙어 보이게)
  const seen = joints.filter((m, i) => visible[i]);
  const body = seen.length ? seen : [{ position: under }];
  const cx = body.reduce((a, m) => a + m.position.x, 0) / body.length;
  const cz = body.reduce((a, m) => a + m.position.z, 0) / body.length;
  shadow.position.set(cx, 0.005, cz);
  shadow.scale.setScalar(shownState === "DOWN" ? 1.8 : 1);   // 누우면 넓게
  shadow.visible = visible.some(Boolean);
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
const autoBtn = document.createElement("button");
autoBtn.textContent = "자동";
function manualView() {
  autoView = false;
  autoBtn.classList.remove("on");
}
autoBtn.onclick = () => {
  autoView = true;
  autoBtn.classList.add("on");
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.remove("on"));
};
document.querySelector("[data-view]").parentElement.prepend(autoBtn);
document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", manualView));
controls.addEventListener("start", manualView);   // 마우스로 직접 돌리면 자동 끔
autoBtn.onclick();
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

// [크게] 버튼 (돋보기 +/−, 3D 화면 왼쪽 위): 영상과 같은 크기로. 크게 볼 때 3D 높이 = 영상 칸 높이
const monitorPane = document.getElementById("tab-monitor");
const videoWrap = document.querySelector(".video-wrap");
const ICON = (plus) => '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">' +
  '<circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21M8 10.5h5' + (plus ? "M10.5 8v5" : "") + '"/></svg>';
const bigBtn = document.createElement("button");
bigBtn.className = "zoom-btn";
box.appendChild(bigBtn);
function isBig() { return monitorPane.classList.contains("big3d"); }
const viewsRow = document.querySelector(".views");
function matchHeight() {
  // 3D 카드(3D 화면 + 시점 버튼 줄)의 아래 끝 = 영상 칸의 아래 끝
  if (!isBig()) { box.style.height = ""; return; }
  const h = videoWrap.getBoundingClientRect().bottom - box.getBoundingClientRect().top - viewsRow.offsetHeight;
  box.style.height = `${Math.max(200, Math.round(h))}px`;
}
window.addEventListener("resize", matchHeight);
function setBig(on) {
  monitorPane.classList.toggle("big3d", on);
  bigBtn.innerHTML = ICON(!on);
  bigBtn.title = on ? "작게 보기" : "크게 보기";
  bigBtn.setAttribute("aria-label", bigBtn.title);
  matchHeight();
  try { localStorage.setItem("big3d", on ? "1" : "0"); } catch (e) {}
}
bigBtn.onclick = () => setBig(!isBig());
new ResizeObserver(matchHeight).observe(videoWrap);
let bigSaved = false;
try { bigSaved = localStorage.getItem("big3d") === "1"; } catch (e) {}
setBig(bigSaved);
