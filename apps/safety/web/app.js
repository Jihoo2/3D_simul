// 산업안전 앱 화면: 버튼 하나당 함수 하나. 서버 주소는 docs/PIPELINES.md 기준.
const $ = (id) => document.getElementById(id);
const LABEL = { urgent: "긴급 · 못 일어남", fall: "긴급 · 낙상", floor: "확인 필요" };
const CHECK_SEC = 2;       // 낮은 자세가 이만큼 이어지면 사람 목록에 시간을 보여 줌 (fallguard.down)
const STATE_TEXT = { NORMAL: "정상", FALLING: "넘어지는 중", DOWN: "바닥", WAIT: "대기" };
const STATE_COLOR = { NORMAL: "green", FALLING: "amber", DOWN: "red", WAIT: "gray" };
const REPEAT_MS = 30000;   // 결정 5: 확인 안 하면 30초마다 소리
const URGENT_MS = 5000;    // 못 일어나는 긴급은 5초마다
const LOW_FPS = 10;        // 결정 4: 변환 중 이보다 느리면 경고만
let currentAlarm = null, beepTimer = null, selectedId = null;

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || res.statusText);
  return body;
}
const post = (path, data) => api(path, { method: "POST", body: JSON.stringify(data ?? {}) });

// ---------- 탭 ----------
function showTab(name) {
  document.querySelectorAll(".pane").forEach((p) => (p.hidden = p.id !== `tab-${name}`));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.dataset.tab === name));
  if (name === "alarms") loadAlarms();
}

// ---------- 머리글: 상태, ③ 고해상도 변환 ----------
async function refreshStatus() {
  const s = await api("/api/status").catch(() => null);
  const pill = $("status");
  pill.textContent = !s ? "서버 연결 안 됨" : s.error ? `알림: ${s.error}` : s.running ? "분석 중" : "대기 중";
  pill.className = "pill " + (!s || s.error ? "err" : s.running ? "on" : "");
}
function markSr(mode) {
  document.querySelectorAll("[data-sr]").forEach((b) => b.classList.toggle("on", b.dataset.sr === mode));
}
async function setSr(mode) {
  const s = await api("/api/settings", { method: "PUT", body: JSON.stringify({ sr_mode: mode }) });
  markSr(s.sr_mode);
}

// ---------- ① 입력, ② 시작·정지 ----------
async function uploadFile() {
  const f = $("in-file").files[0];
  if (!f) throw new Error("파일을 먼저 고르세요");
  const form = new FormData();
  form.append("file", f);
  const res = await fetch("/api/upload", { method: "POST", body: form });
  const body = await res.json();
  if (!res.ok) throw new Error(body.detail);
  return body.name;
}
function showSourceResult(kind, value, info) {
  document.querySelectorAll(".src").forEach((c) => c.classList.toggle("on", info.ok && c.dataset.kind === kind));
  $("src-msg").textContent = info.ok
    ? `사용 중: ${value} · ${info.width}×${info.height} · ${info.fps}fps · 고해상도 변환 ${info.sr === "off" ? "꺼짐" : "켜짐"}`
    : info.error;
  if (info.ok) {
    $("src-name").textContent = value;
    $("chip-res").textContent = `${info.width}×${info.height}`;
  }
}
async function useSource(kind) {
  try {
    $("src-msg").textContent = "확인 중…";
    const value = kind === "file" ? await uploadFile() : $(kind === "webcam" ? "in-webcam" : "in-ip").value;
    showSourceResult(kind, value, await post("/api/source", { kind, value }));
  } catch (e) {
    $("src-msg").textContent = e.message;
  }
}
async function startAnalysis() {
  try {
    await post("/api/start");
    showTab("monitor");
  } catch (e) {
    $("src-msg").textContent = e.message;
  }
}

// ---------- 모니터링: WebSocket ----------
function renderPeople(people) {
  $("people").innerHTML = people.map((p) =>
    `<li><b class="mono">ID ${p.id}</b><span class="badge ${STATE_COLOR[p.state]}">${STATE_TEXT[p.state]}</span>` +
    (p.event ? `<span class="badge ${p.event === "fall" ? "red" : "amber"}">${LABEL[p.event]}</span>` : "") +
    (p.down_sec >= CHECK_SEC ? `<span class="badge ${p.urgent ? "red" : "amber"}">낮은 자세 ${p.down_sec}초</span>` : "") + "</li>"
  ).join("") || '<li class="muted">사람 없음</li>';
}
function onFrame(m) {
  $("video").src = "data:image/jpeg;base64," + m.jpg;
  $("video-empty").hidden = true;
  $("video").hidden = false;
  $("t-fps").textContent = `${m.fps} fps`;
  $("chip-fps").textContent = `${m.fps} fps`;
  $("t-lat").textContent = `${m.latency_ms} ms`;
  $("t-people").textContent = `${m.people.length}명`;
  $("t-sr").textContent = m.sr === "off" ? "끔" : m.sr;
  $("fps-warn").hidden = !(m.sr !== "off" && m.fps < LOW_FPS);
  renderPeople(m.people);
  if (window.viewer && !window.viewerReplay) window.viewer.update(m.people);   // 다시 보기 중에는 실시간 3D 멈춤
}
function connectWs() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "frame") onFrame(m);
    if (m.type === "alarm") onAlarm(m);
    if (m.type === "recovered") onRecovered(m);
  };
  ws.onclose = () => setTimeout(connectWs, 2000);
}

// ---------- ④ 경보 배너·소리·확인 ----------
function beep() {
  try {
    const ctx = new AudioContext(), osc = ctx.createOscillator();
    osc.frequency.value = 880;
    osc.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.4);
  } catch (e) { /* 소리를 못 내는 환경 */ }
}
function onAlarm(m) {
  if (currentAlarm?.level === "urgent" && m.level !== "urgent") return loadRecent();   // 확인 안 한 긴급을 덮지 않음
  currentAlarm = m;
  $("banner-text").textContent = `${LABEL[m.level]} 감지 · ID ${m.person} · ${m.time}`;
  $("banner").className = "banner " + m.level;
  $("banner").hidden = false;
  beep();
  clearInterval(beepTimer);
  beepTimer = setInterval(beep, m.level === "urgent" ? URGENT_MS : REPEAT_MS);
  loadRecent();
}
function onRecovered(m) {
  if (currentAlarm && m.ids.includes(currentAlarm.id)) {   // 일어나면 소리를 끄고 배너를 초록으로 (확인은 그대로 받음)
    clearInterval(beepTimer);
    $("banner-text").textContent = `일어남 · ID ${m.person} · ${LABEL[currentAlarm.level]} ${currentAlarm.time}`;
    $("banner").className = "banner recovered";
    currentAlarm = { ...currentAlarm, level: "recovered" };
  }
  loadRecent();
}
function operatorName() {
  // 확인할 때마다 묻고, 지난 이름을 미리 채운다 (공용 PC에서 확인자가 바뀔 수 있음). 빈칸은 기억하지 않음
  const name = (prompt("확인자 이름", localStorage.getItem("operator") || "") || "").trim();
  if (name) localStorage.setItem("operator", name);
  return name || "이름 없음";
}
async function ackBanner() {
  if (!currentAlarm) return;
  await post(`/api/alarms/${currentAlarm.id}/ack`, { by: operatorName() });
  $("banner").hidden = true;
  clearInterval(beepTimer);
  currentAlarm = null;
  loadRecent();
}
async function loadRecent() {
  const list = (await api("/api/alarms")).slice(0, 5);
  $("recent").innerHTML = list.map((a) =>
    `<li><span class="mono muted">${a.time.slice(11)}</span><b class="${a.level === "floor" ? "amber" : "red"}">${LABEL[a.level]}</b><span>ID ${a.person}</span></li>`
  ).join("") || '<li class="muted">경보 없음</li>';
}

// ---------- 경보 기록: 표, ⑤ 클립, ⑥ 정탐/오탐 ----------
function verdictText(a) {
  return a.verdict === "tp" ? "정탐" : a.verdict === "fp" ? `오탐 · ${esc(a.reason)}${a.note ? " (" + esc(a.note) + ")" : ""}` : "판정 대기";
}
function renderStats(s) {
  $("s-urgent").textContent = s.urgent;
  $("s-fall").textContent = s.fall;
  $("s-floor").textContent = s.floor;
  $("s-pending").textContent = s.pending;
  $("s-prec").textContent = s.precision === null ? "-" : `${s.tp} / ${s.tp + s.fp} (${Math.round(s.precision * 100)}%)`;
}
function renderRows(list) {
  $("rows").innerHTML = list.map((a) =>
    `<tr data-id="${a.id}" class="${a.id === selectedId ? "sel" : ""}"><td class="mono">${a.id}</td>` +
    `<td class="mono">${a.time.replace("T", " ")}</td><td>${esc(a.source)}</td><td class="mono">ID ${a.person}</td>` +
    `<td><span class="badge ${a.level === "floor" ? "amber" : "red"}">${LABEL[a.level]}</span></td>` +
    `<td class="mono">${a.floor_sec}초${a.recovered_at ? " · 일어남" : ""}</td><td>${a.ack_by ? esc(a.ack_by) : "-"}</td><td>${verdictText(a)}</td></tr>`
  ).join("") || '<tr><td colspan="8" class="muted">경보 없음</td></tr>';
}
async function loadAlarms() {
  const q = new URLSearchParams();
  if ($("f-level").value) q.set("level", $("f-level").value);
  if ($("f-verdict").value) q.set("verdict", $("f-verdict").value);
  const [list, stats] = await Promise.all([api("/api/alarms?" + q), api("/api/stats")]);
  renderStats(stats);
  renderRows(list);
}
function scoreBar(label, value, total, cls) {
  return `<div>${label} <b class="mono">${value ?? "-"}</b></div>` +
    `<div class="bar"><i class="${cls}" style="width:${(100 * (value ?? 0)) / total}%"></i></div>`;
}
async function renderDetail(a) {
  const reasons = await api("/api/reasons");
  const total = (a.fall_score ?? 0) + (a.floor_score ?? 0) || 1;
  $("detail").innerHTML =
    `<div class="card-head"><span class="badge ${a.level === "floor" ? "amber" : "red"}">${LABEL[a.level]}</span>` +
    `<b>#${a.id} · ${a.time.replace("T", " ")} · ID ${a.person}</b></div>` +
    `<video src="/api/alarms/${a.id}/clip" controls playsinline></video>` +
    '<div id="replay3d"></div>' +
    `<div class="bars">${scoreBar("넘어짐 근거", a.fall_score, total, "red-bg")}${scoreBar("바닥(자발) 근거", a.floor_score, total, "amber-bg")}` +
    '<p class="muted small">넘어짐 근거가 바닥 근거의 0.5배 이상이면 낙상으로 판정해요.</p></div>' +
    '<div class="verdict"><button id="v-tp" class="primary">정탐</button>' +
    `<select id="v-reason" aria-label="오탐 사유">${reasons.map((r) => `<option>${esc(r)}</option>`).join("")}</select>` +
    '<input id="v-note" placeholder="기타 내용" aria-label="기타 내용"><button id="v-fp" class="ghost">오탐으로 표시</button></div>' +
    `<p id="v-msg" class="muted">${verdictText(a)}</p>`;
  $("v-tp").onclick = () => sendVerdict(a.id, { verdict: "tp" });
  $("v-fp").onclick = () => sendVerdict(a.id, { verdict: "fp", reason: $("v-reason").value, note: $("v-note").value || null });
  setupReplay(a.id);
}
async function selectAlarm(id) {
  selectedId = id;
  restoreChar();
  renderDetail(await api(`/api/alarms/${id}`));
  loadAlarms();
}
async function sendVerdict(id, body) {
  try {
    $("v-msg").textContent = verdictText(await post(`/api/alarms/${id}/verdict`, body));
    loadAlarms();
  } catch (e) {
    $("v-msg").textContent = e.message;
  }
}

// ---------- 경보 다시 보기: 클립과 3D를 같은 순간으로 맞춰 재생 ----------
// 3D 캐릭터는 하나뿐이라, 모니터링의 3D 카드를 상세 칸으로 잠깐 옮겨 쓰고 끝나면 되돌린다.
let replay = null;   // { frames, fps, video, home: [원래 부모, 다음 형제], raf }
function charCard() { return document.getElementById("char").closest(".card"); }
function restoreChar() {
  if (!replay) return;
  closeBig();
  cancelAnimationFrame(replay.raf);
  const [parent, next] = replay.home;
  parent.insertBefore(charCard(), next);
  window.viewerReplay = false;
  replay = null;
}
async function setupReplay(id) {
  const slot = $("replay3d");
  let rec = null;
  try { rec = await api(`/api/alarms/${id}/pose`); } catch (e) { rec = null; }
  if (selectedId !== id || !slot) return;
  if (!rec || !rec.frames) {
    slot.innerHTML = '<p class="muted small pad">3D 기록 없음 (다시 보기 기능 이전의 경보)</p>';
    return;
  }
  slot.innerHTML = '<button id="replay-big" class="ghost">크게 보기</button>';
  $("replay-big").onclick = openBig;
  const card = charCard();
  replay = { frames: rec.frames, fps: rec.fps, video: $("detail").querySelector("video"), home: [card.parentElement, card.nextSibling] };
  slot.appendChild(card);
  window.viewerReplay = true;
  const tick = () => {
    if (!replay) return;
    if ($("tab-alarms").hidden) { restoreChar(); return; }   // 다른 탭으로 가면 되돌림
    const i = Math.min(replay.frames.length - 1, Math.floor(replay.video.currentTime * replay.fps));
    if (window.viewer) window.viewer.update(replay.frames[i] || []);
    replay.raf = requestAnimationFrame(tick);
  };
  tick();
}

// 크게 보기: 클립 영상과 3D 카드를 가운데 큰 창으로 옮겨 나란히 (닫으면 원래 자리로)
function openBig() {
  if (!replay || $("replay-modal")) return;
  const m = document.createElement("div");
  m.id = "replay-modal";
  m.className = "modal";
  m.setAttribute("role", "dialog");
  m.setAttribute("aria-label", "경보 다시 보기");
  m.innerHTML = '<div class="modal-box"><div class="card-head"><b>경보 다시 보기</b><span class="grow"></span>' +
    '<button id="replay-close" class="ghost">닫기</button></div>' +
    '<div class="modal-body"><div id="m-video"></div><div id="m-3d"></div></div></div>';
  document.body.appendChild(m);
  $("m-video").appendChild(replay.video);
  $("m-3d").appendChild(charCard());
  $("replay-close").onclick = closeBig;
  m.onclick = (e) => { if (e.target === m) closeBig(); };   // 바깥을 누르면 닫기
}
function closeBig() {
  const m = $("replay-modal");
  if (!m) return;
  const slot = $("replay3d");
  if (replay && slot) {
    slot.parentElement.insertBefore(replay.video, slot);   // 영상은 3D 칸 바로 위로
    slot.appendChild(charCard());
  }
  m.remove();
}
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeBig(); });

// ---------- 시작 ----------
function bind() {
  document.querySelectorAll("[data-tab]").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
  document.querySelectorAll("[data-sr]").forEach((b) => (b.onclick = () => setSr(b.dataset.sr)));
  document.querySelectorAll("[data-use]").forEach((b) => (b.onclick = () => useSource(b.dataset.use)));
  $("btn-start").onclick = startAnalysis;
  $("btn-stop").onclick = () => post("/api/stop");
  $("banner-ack").onclick = ackBanner;
  $("rows").onclick = (e) => {
    const tr = e.target.closest("tr[data-id]");
    if (tr) selectAlarm(Number(tr.dataset.id));
  };
  ["f-level", "f-verdict"].forEach((id) => ($(id).onchange = loadAlarms));
}
async function init() {
  bind();
  markSr((await api("/api/settings")).sr_mode);
  connectWs();
  loadRecent();
  refreshStatus();
  setInterval(refreshStatus, 2000);
}
init();
