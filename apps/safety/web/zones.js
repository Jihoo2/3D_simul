// 제외 구역: 영상 위에 사각형을 그려 유리창·거울처럼 사람이 아닌 것이 잡히는 곳을 무시한다.
const zoneBox = $("zones"), zoneBtn = $("btn-zones");
let zones = [], drag = null;

function placeZones() {   // 영상은 상자 안에 비율을 지켜 들어가므로, 실제 그림이 있는 자리에 겹친다
  const img = $("video"), wrap = img.parentElement;
  if (!img.naturalWidth) return;
  const s = Math.min(wrap.clientWidth / img.naturalWidth, wrap.clientHeight / img.naturalHeight);
  const w = img.naturalWidth * s, h = img.naturalHeight * s;
  Object.assign(zoneBox.style, { width: `${w}px`, height: `${h}px`, left: `${(wrap.clientWidth - w) / 2}px`, top: `${(wrap.clientHeight - h) / 2}px` });
}
function zoneDiv([x1, y1, x2, y2], i) {
  const style = `left:${x1 * 100}%;top:${y1 * 100}%;width:${(x2 - x1) * 100}%;height:${(y2 - y1) * 100}%`;
  return `<div class="zone" style="${style}">${i === null ? "" : `<button data-del="${i}" aria-label="제외 구역 ${i + 1} 지우기">✕</button>`}</div>`;
}
function drawZones() {
  zoneBox.innerHTML = zones.map(zoneDiv).join("") + (drag ? zoneDiv(drag.rect, null) : "");
}
async function loadZones() {
  zones = (await api("/api/zones").catch(() => ({ zones: [] }))).zones;
  drawZones();
}
async function saveZones(next) {
  try {
    zones = (await api("/api/zones", { method: "PUT", body: JSON.stringify({ zones: next }) })).zones;
  } catch (e) {
    $("zone-hint").textContent = e.message;
  }
  drawZones();
}
function toggleZones() {
  const on = zoneBox.classList.toggle("edit");
  zoneBtn.classList.toggle("on", on);
  zoneBtn.textContent = on ? "그리기 끝" : "제외 구역";
  $("zone-hint").textContent = "유리창·거울 위를 끌어서 사각형을 그리세요. ✕를 누르면 지워져요. 몸이 거의 다 안에 들어간 사람만 무시해요.";
  $("zone-hint").hidden = !on;
  placeZones();
}
function point(e) {
  const r = zoneBox.getBoundingClientRect(), clip = (v) => Math.min(1, Math.max(0, v));
  return [clip((e.clientX - r.left) / r.width), clip((e.clientY - r.top) / r.height)];
}
function startDrag(e) {
  if (!zoneBox.classList.contains("edit") || e.target.dataset.del) return;
  e.preventDefault();
  drag = { from: point(e), rect: [...point(e), ...point(e)] };
  zoneBox.setPointerCapture(e.pointerId);
}
function moveDrag(e) {
  if (!drag) return;
  const [a, b] = drag.from, [x, y] = point(e);
  drag.rect = [Math.min(a, x), Math.min(b, y), Math.max(a, x), Math.max(b, y)];
  drawZones();
}
function endDrag() {
  if (!drag) return;
  const [x1, y1, x2, y2] = drag.rect;
  drag = null;
  x2 - x1 >= 0.02 && y2 - y1 >= 0.02 ? saveZones([...zones, [x1, y1, x2, y2]]) : drawZones();
}

zoneBtn.addEventListener("click", toggleZones);
zoneBox.addEventListener("pointerdown", startDrag);
zoneBox.addEventListener("pointermove", moveDrag);
zoneBox.addEventListener("pointerup", endDrag);
zoneBox.addEventListener("pointercancel", () => { drag = null; drawZones(); });
zoneBox.addEventListener("click", (e) => e.target.dataset.del && saveZones(zones.filter((_, i) => i !== Number(e.target.dataset.del))));
addEventListener("resize", placeZones);
$("video").addEventListener("load", placeZones);
setInterval(() => { if (!drag) loadZones(); }, 5000);   // 입력을 바꾸거나 다른 화면에서 고친 것도 반영
loadZones();
