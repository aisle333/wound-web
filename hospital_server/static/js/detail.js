import { getJSON, fmtDate, shortDate, daysBetween, pct, signed, esc, nf, lineChart, sectionChart, depthChange, changeHTML } from "/static/js/common.js";
import { Viewer3D } from "/static/js/viewer3d.js";
import { drawDepth, loadMeta, autoVmax } from "/static/js/depthview.js";

const pid = decodeURIComponent(location.pathname.split("/").pop());
const $ = (id) => document.getElementById(id);
const [cfg, data] = await Promise.all([getJSON("/api/config"), getJSON("/api/patients/" + encodeURIComponent(pid))]);
const P = data.patient, M = data.measurements, HL = data.healing, AL = data.alerts || [];
const SC = cfg.symptom_check || {};
const symText = Object.fromEntries([...(SC.watch || []), ...(SC.urgent || [])].map((q) => [q.id, q.text]));
const symHTML = (s) => !s ? '<span class="sub">기록 없음</span>'
  : (!s.watch?.length && !s.urgent?.length) ? "해당 없음"
  : [...(s.urgent || []).map((i) => `<span class="symtag bad">${esc(symText[i] || i)}</span>`),
     ...(s.watch || []).map((i) => `<span class="symtag">${esc(symText[i] || i)}</span>`)].join("");
const TOL = cfg.depth_tol_mm ?? 1.0;
const Q = cfg.quality || {};

$("notice").textContent = cfg.notice_final;
$("title").textContent = P.id;
$("meta").textContent = [P.wound, P.site, P.diagnosed && `진단일 ${P.diagnosed}`,
  M.length ? `첫 측정 ${fmtDate(M[0].time)} · 측정 ${M.length}회` : "측정 기록 없음"].filter(Boolean).join(" · ");

const val = (m, k) => m?.metrics?.[k];

// 면적 변화: 숫자와 %만 (면적 오차 기준은 팀원 도구에 아직 없음)
function areaChange(cur, ref) {
  const a = val(cur, "area_cm2"), b = val(ref, "area_cm2");
  if (a == null || b == null) return '<span class="sub">-</span>';
  const d = a - b;
  return `<span class="chg">${d > 0 ? "+" : ""}${nf(d)} cm² (${signed(pct(a, b))})</span>`;
}

// ---------- 그래프 ----------
function charts() {
  const first = val(M[0], "area_cm2");
  lineChart($("cArea"), M, M.map((m) => val(m, "area_cm2")), "#1f6feb", "면적", select);
  lineChart($("cDepth"), M, M.map((m) => val(m, "max_depth_mm")), "#d9822b", "최대 깊이", select, { err: TOL });
  lineChart($("cPar"), M, M.map((m) => m.par ?? null), "#7a5af8", "면적 감소율", select,
            { zeroLine: true, unit: "%", ref: HL ? { y: HL.ref_par, label: `참고 ${HL.ref_par}% (4주)` } : null });
}

// ---------- 면적 감소율 (핵심 지표) ----------
function parCard() {
  if (!HL || M.length < 2) {
    $("parKpi").innerHTML = '<div class="sub">측정이 두 번 이상 쌓이면 첫 측정 대비 면적 감소율을 보여 줍니다.</div>';
    return;
  }
  const kpi = (label, v, sub) => `<div class="kpi"><div class="label">${label}</div><div class="value">${v}</div>${sub ? `<div class="delta sub">${sub}</div>` : ""}</div>`;
  const p = (v) => v == null ? "-" : `${nf(v, 1)}<small>%</small>`;
  const w4 = HL.week4;
  const today = new Date().toISOString().slice(0, 10);
  $("parKpi").innerHTML =
    kpi("최근 면적 감소율", p(HL.latest_par), `첫 측정 ${shortDate(HL.baseline_time)} 이후 ${HL.latest_days}일 · 첫 면적 ${nf(HL.baseline_area_cm2)} cm²`) +
    kpi("4주 시점 감소율", w4 ? p(w4.par) : "-",
        w4 ? `${w4.days}일째 측정` : (today < HL.week4_date ? `4주 시점 ${HL.week4_date} 전후 측정 필요` : "21~35일 사이 측정 없음")) +
    kpi("참고 기준", `${HL.ref_par}<small>%</small>`, "4주에 이만큼 줄었는지");
  $("parNote").textContent = "감소율 = (첫 측정 면적 − 이번 면적) ÷ 첫 측정 면적. 음수는 면적이 늘었다는 뜻입니다. " +
    "참고: 당뇨발 궤양 연구에서 4주에 면적이 50% 이상 줄지 않은 경우 12주 안에 아무는 비율이 낮아 치료 계획 재검토의 참고로 쓰입니다. 판단은 의료진이 합니다.";
}

// ---------- 바로 병원 내원 안내 기록 ----------
function alertCard() {
  if (!AL.length) return;
  $("alertCard").classList.remove("hide"); $("alertSp").classList.remove("hide");
  $("alertList").innerHTML = AL.map((a, i) => ({ a, i })).reverse().map(({ a, i }) => `<div style="padding:8px 0;border-top:1px solid var(--line)">
      <b>${fmtDate(a.time, true)}</b> ${symHTML(a.symptoms)}
      <div class="row" style="margin-top:4px">${a.acknowledged ? `<span class="sub">확인 ${fmtDate(a.acknowledged, true)}</span>`
        : `<button class="primary" data-ack="${i}">확인</button>`}</div></div>`).join("");
  $("alertList").querySelectorAll("button[data-ack]").forEach((b) => b.onclick = async () => {
    const i = +b.dataset.ack;
    const r = await fetch(`/api/patients/${encodeURIComponent(pid)}/alerts/${i}/ack`, { method: "POST" });
    if (r.ok) { AL[i].acknowledged = new Date().toISOString(); alertCard(); }
  });
}

// ---------- 측정 하나 보기 ----------
const viewer = new Viewer3D($("viewer"));
document.querySelectorAll("#viewer .tools button").forEach((b) => b.onclick = () => viewer.setZScale(+b.dataset.z));
let cur = -1, secCharts = [];

async function sections(m, prev) {
  secCharts.forEach((c) => c.destroy());
  secCharts = [];
  const [mc, mp] = await Promise.all([m.files.meta ? loadMeta(m.files.meta) : null,
                                      prev?.files?.meta ? loadMeta(prev.files.meta) : null]);
  for (const [cv, key, axis] of [["secH", "section_h", "가로 위치"], ["secV", "section_v", "세로 위치"]]) {
    const lines = [];
    if (mp) lines.push({ label: `지난 측정 ${shortDate(prev.time)}`, ...mp[key], color: "#5b8def", dash: true });
    if (mc) lines.push({ label: `이번 측정 ${shortDate(m.time)}`, ...mc[key], color: "#d9822b" });
    secCharts.push(sectionChart($(cv), lines, axis));
  }
}

function select(i) {
  cur = i;
  const m = M[i], prev = M[i - 1], first = M[0];
  timeline();
  $("selTitle").textContent = `사진 위 깊이 · ${fmtDate(m.time, true)}`;
  drawDepth($("selDepth"), m, autoVmax(val(m, "max_depth_mm")));
  viewer.load(m.files.ply).catch(() => viewer.clear("3D 파일을 읽지 못했습니다"));
  sections(m, prev);

  $("selKpi").innerHTML =
    `<div class="kpi"><div class="label">면적</div><div class="value">${nf(val(m, "area_cm2"))}<small>cm²</small></div></div>` +
    `<div class="kpi"><div class="label">최대 깊이</div><div class="value">${nf(val(m, "max_depth_mm"))}<small>mm</small></div></div>`;
  const dc = (ref) => changeHTML(depthChange(val(m, "max_depth_mm"), val(ref, "max_depth_mm"), TOL));
  $("selMetrics").innerHTML =
    (prev ? `<dt>지난 측정 대비</dt><dd>면적 ${areaChange(m, prev)}<br>최대 깊이 ${dc(prev)}</dd>` : `<dt>지난 측정 대비</dt><dd class="sub">첫 측정</dd>`) +
    (i > 0 ? `<dt>첫 측정 대비</dt><dd>면적 ${areaChange(m, first)}<br>최대 깊이 ${dc(first)}</dd>` : "") +
    `<dt>평균 깊이</dt><dd>${nf(val(m, "mean_depth_mm"))} mm</dd>` +
    `<dt>(참고) 부피</dt><dd>${nf(val(m, "volume_ml"))} mL</dd>`;
  $("selSym").innerHTML = symHTML(m.symptoms);

  const r = m.reliability || {};
  const mark = (ok) => ok === false ? ' <span class="badtxt">기준 밖</span>' : "";
  const dr = Q.distance_mm || [300, 500];
  $("selQuality").innerHTML =
    `<dt>촬영 거리</dt><dd>${r.distance_mm != null ? nf(r.distance_mm / 10, 1) + " cm" : "-"}${mark(r.distance_mm == null ? null : r.distance_mm >= dr[0] && r.distance_mm <= dr[1])}</dd>` +
    `<dt>촬영 기울기</dt><dd>${r.tilt_deg != null ? nf(r.tilt_deg, 1) + "°" : '<span class="sub">기록 없음</span>'}</dd>` +
    `<dt>기준면 잔차</dt><dd>${nf(r.plane_rms_mm)} mm${mark(r.plane_rms_mm == null ? null : r.plane_rms_mm <= (Q.plane_rms_mm ?? 1.5))}</dd>` +
    `<dt>깊이 보간 비율</dt><dd>${r.filled_ratio != null ? nf(r.filled_ratio * 100, 1) + "%" : "-"}${mark(r.filled_ratio == null ? null : r.filled_ratio <= (Q.filled_ratio ?? 0.2))}</dd>` +
    `<dt>상처 크기</dt><dd>${nf(r.extent_mm, 1)} mm</dd>` +
    `<dt>품질 기준</dt><dd>${m.passed ? "통과"
      : `<span class="badtxt">경고 ${m.warnings.length}건</span><br><span class="sub">${m.warnings.map(esc).join("<br>")}</span>`}</dd>`;

  const st = m.status || {};
  $("ackBtn").disabled = !!st.acknowledged;
  $("ackBtn").textContent = st.acknowledged ? "확인 완료" : "수신 확인";
  $("ackInfo").textContent = `받은 시각 ${fmtDate(st.sent, true)}` + (st.acknowledged ? ` · 확인 ${fmtDate(st.acknowledged, true)}` : "");
  opinionView(m);
}

// ---------- 소견 보내기 (환자 화면에 알림으로 뜬다) ----------
function opinionView(m) {
  const op = m.status?.opinion;
  $("opText").value = op?.text || "";
  $("opNext").value = op?.next_date || "";
  $("opSend").textContent = op ? "다시 보내기" : "보내기";
  $("opInfo").textContent = op ? `보낸 시각 ${fmtDate(op.at, true)}` + (op.read ? ` · 환자 확인 ${fmtDate(op.read, true)}` : "") : "";
}

$("opSend").onclick = async () => {
  const m = M[cur];
  const text = $("opText").value.trim();
  if (!text) { $("opText").focus(); return; }
  $("opSend").disabled = true;
  const r = await fetch(`/api/patients/${encodeURIComponent(pid)}/measurements/${m.id}/opinion`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, next_date: $("opNext").value || null }) });
  $("opSend").disabled = false;
  const j = await r.json();
  if (!r.ok) { alert(j.error || "보내지 못했습니다"); return; }
  m.status = { ...m.status, opinion: j.opinion, acknowledged: j.acknowledged };
  select(cur);
}

$("ackBtn").onclick = async () => {
  const m = M[cur];
  const r = await fetch(`/api/patients/${encodeURIComponent(pid)}/measurements/${m.id}/ack`, { method: "POST" });
  if (r.ok) { m.status = { ...m.status, acknowledged: (await r.json()).acknowledged }; select(cur); }
};

function timeline() {
  $("timeline").innerHTML = M.map((m, i) => `<button data-i="${i}" class="${i === cur ? "on" : ""}">
    <span class="d">${shortDate(m.time)}</span>
    <span class="s">${m.status?.acknowledged ? "확인함" : "새 결과"}${m.status?.opinion ? " · 소견" : ""}${m.passed ? "" : " · 경고"}${m.symptoms?.watch?.length ? " · 체크 " + m.symptoms.watch.length : ""}</span></button>`).join("");
  $("timeline").querySelectorAll("button").forEach((b) => b.onclick = () => select(+b.dataset.i));
}

// ---------- 두 측정 비교 ----------
// 두 측정 중 더 넓게 잘린 쪽(큰 상처) 크기로 둘 다 다시 잘라 온다 → 같은 실제 크기, 빈칸 없음
async function sameScaleView(m, side) {
  const r = await fetch(`/api/patients/${encodeURIComponent(pid)}/measurements/${m.id}/view?side=${side.toFixed(3)}`);
  return r.ok ? r.json() : null;
}

function compare() {
  const opts = M.map((m, i) => `<option value="${i}">${fmtDate(m.time, true)}</option>`).join("");
  $("cmpA").innerHTML = opts; $("cmpB").innerHTML = opts;
  $("cmpA").value = Math.max(M.length - 2, 0); $("cmpB").value = M.length - 1;
  const draw = async () => {
    const a = M[+$("cmpA").value], b = M[+$("cmpB").value];
    $("cmpALabel").textContent = "기준 · " + fmtDate(a.time, true);
    $("cmpBLabel").textContent = "비교 · " + fmtDate(b.time, true) + ` (${daysBetween(a.time, b.time)}일 차이)`;
    const vmax = autoVmax(val(a, "max_depth_mm"), val(b, "max_depth_mm"));
    const metas = await Promise.all([a, b].map((m) => m.files.meta ? loadMeta(m.files.meta) : null));
    const maxSide = Math.max(...metas.filter(Boolean).map((x) => x.side_mm), 1);
    const views = await Promise.all([a, b].map((m, i) =>
      metas[i] && metas[i].side_mm < maxSide - 0.01 ? sameScaleView(m, maxSide) : null));
    await Promise.all([drawDepth($("cmpACv"), a, vmax, views[0]), drawDepth($("cmpBCv"), b, vmax, views[1])]);
    const row = (name, k, unit, chg) => {
      const va = val(a, k), vb = val(b, k);
      return `<tr><td>${name}</td><td>${nf(va)} ${unit}</td><td>${nf(vb)} ${unit}</td><td>${chg}</td></tr>`;
    };
    $("cmpTable").innerHTML = `<thead><tr><th>항목</th><th>기준</th><th>비교</th><th>변화</th></tr></thead><tbody>` +
      row("면적", "area_cm2", "cm²", areaChange(b, a)) +
      row("최대 깊이", "max_depth_mm", "mm", changeHTML(depthChange(val(b, "max_depth_mm"), val(a, "max_depth_mm"), TOL))) +
      row("평균 깊이", "mean_depth_mm", "mm", `<span class="chg">${val(a, "mean_depth_mm") != null && val(b, "mean_depth_mm") != null ? (val(b, "mean_depth_mm") - val(a, "mean_depth_mm") > 0 ? "+" : "") + nf(val(b, "mean_depth_mm") - val(a, "mean_depth_mm")) + " mm" : "-"}</span>`) +
      row("(참고) 부피", "volume_ml", "mL", `<span class="chg">${signed(pct(val(b, "volume_ml"), val(a, "volume_ml")))}</span>`) +
      "</tbody>";
  };
  $("cmpA").onchange = draw; $("cmpB").onchange = draw;
  draw();
}

parCard();
alertCard();
if (M.length) {
  charts();
  select(M.length - 1);
  compare();
} else {
  viewer.clear("측정 기록 없음");
}

