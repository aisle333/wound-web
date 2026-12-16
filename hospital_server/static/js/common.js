// 공통 함수
export async function getJSON(url) {
  const r = await fetch(url);
  if (r.status === 401) { location.href = "/login"; throw new Error("로그인 필요"); }
  if (!r.ok) throw new Error(`${url} 응답 ${r.status}`);
  return r.json();
}

export function fmtDate(iso, withTime = false) {
  if (!iso) return "-";
  const d = new Date(iso);
  const p = (n) => String(n).padStart(2, "0");
  const s = `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
  return withTime ? `${s} ${p(d.getHours())}:${p(d.getMinutes())}` : s;
}

export function shortDate(iso) {
  const d = new Date(iso);
  return `${d.getMonth() + 1}/${d.getDate()}`;
}

export function daysBetween(a, b) {
  return Math.round((new Date(b) - new Date(a)) / 86400000);
}

export function pct(a, b) {
  if (a == null || !b) return null;
  return Math.round(((a - b) / b) * 1000) / 10;
}

export function signed(p) {
  if (p == null) return "-";
  return (p > 0 ? "+" : "") + p.toFixed(1) + "%";
}

// 숫자 표시 (소수 둘째 자리까지)
export function nf(v, d = 2) {
  if (v == null || isNaN(v)) return "-";
  return String(Math.round(v * 10 ** d) / 10 ** d);
}

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// 최대 깊이 변화 표시 (팀원 측정 도구와 같은 규칙). 오차 범위 안이면 "변화 불명확"
export function depthChange(cur, ref, tol) {
  if (cur == null || ref == null) return null;
  const d = cur - ref;
  if (Math.abs(d) <= tol) return { sym: "━", text: `변화 불명확 (${d > 0 ? "+" : ""}${d.toFixed(1)} mm)`, note: "", cls: "same" };
  if (d < 0) return { sym: "▼", text: `${Math.abs(d).toFixed(1)} mm 얕아짐`, note: "", cls: "down" };
  return { sym: "▲", text: `${d.toFixed(1)} mm 깊어짐`, note: "", cls: "up" };
}

export function changeHTML(c) {
  if (!c) return '<span class="sub">-</span>';
  return `<span class="chg ${c.cls}">${c.sym} ${c.text}</span>${c.note ? ` <span class="sub">${c.note}</span>` : ""}`;
}

// 추이 그래프 (Chart.js 전역 사용). opts.zeroLine: 0 기준선, opts.err: 점마다 ± 오차 막대
export function lineChart(canvas, ms, ys, color, label, onPick, opts = {}) {
  const errPlugin = {
    id: "err",
    afterDatasetsDraw(chart) {
      if (!opts.err) return;
      const { ctx, scales: { y } } = chart;
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.2;
      chart.getDatasetMeta(0).data.forEach((pt, i) => {
        if (ys[i] == null) return;
        const y0 = y.getPixelForValue(ys[i] - opts.err), y1 = y.getPixelForValue(ys[i] + opts.err);
        ctx.beginPath();
        ctx.moveTo(pt.x, y0); ctx.lineTo(pt.x, y1);
        ctx.moveTo(pt.x - 4, y0); ctx.lineTo(pt.x + 4, y0);
        ctx.moveTo(pt.x - 4, y1); ctx.lineTo(pt.x + 4, y1);
        ctx.stroke();
      });
      ctx.restore();
    },
  };
  const z = opts.zeroLine;
  return new Chart(canvas, {
    type: "line",
    data: { labels: ms.map((m) => shortDate(m.time)),
            datasets: [{ label, data: ys, borderColor: color, backgroundColor: color, tension: 0.25, pointRadius: 4 }] },
    options: {
      maintainAspectRatio: false,
      plugins: { legend: { display: false },
        tooltip: { callbacks: { title: (it) => fmtDate(ms[it[0].dataIndex].time, true),
                                label: (it) => `${label} ${nf(it.parsed.y)}${opts.err ? ` (±${opts.err})` : ""}` } } },
      scales: { y: { beginAtZero: !z, suggestedMax: opts.err ? Math.max(...ys.filter((v) => v != null)) + opts.err : undefined,
                     grid: { color: z ? (c) => (c.tick.value === 0 ? "#8a96a3" : "#eef1f4") : "#eef1f4" } },
                x: { grid: { display: false } } },
      onClick: (_, els) => { if (els.length && onPick) onPick(els[0].index); },
    },
    plugins: [errPlugin],
  });
}

// 가로/세로 단면 그래프. lines: [{label, x[], d[], color, dash}]
export function sectionChart(canvas, lines, axisLabel) {
  return new Chart(canvas, {
    type: "line",
    data: { datasets: lines.map((l) => ({
      label: l.label, data: l.x.map((x, i) => ({ x, y: l.d[i] })), borderColor: l.color,
      backgroundColor: l.color + (l.dash ? "18" : "40"), borderDash: l.dash ? [6, 4] : [],
      borderWidth: l.dash ? 1.8 : 2.4, pointRadius: 0, fill: "origin", tension: 0.2 })) },
    options: {
      maintainAspectRatio: false, animation: false, parsing: false,
      interaction: { mode: "nearest", axis: "x", intersect: false },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 14 } },
        tooltip: { callbacks: { title: (it) => `${axisLabel} ${it[0].parsed.x} mm`, label: (it) => `${it.dataset.label}: ${nf(it.parsed.y, 1)} mm` } } },
      scales: {
        x: { type: "linear", title: { display: true, text: `${axisLabel} (mm)` }, grid: { color: "#eef1f4" } },
        y: { reverse: true, title: { display: true, text: "깊이 (mm) ↓" }, grid: { color: (c) => (c.tick.value === 0 ? "#8a96a3" : "#eef1f4") } },
      },
    },
  });
}

// 환자용 지난번 대비 문구 (팀원 측정 도구 patient_status 와 같은 규칙, 판단하는 말 없이)
export function patientStatus(cur, prev, tol) {
  if (!prev) return { head: "첫 촬영이에요", cls: "first" };
  const d = cur - prev;
  if (Math.abs(d) <= tol) return { head: "지난 촬영과 비슷해요", cls: "same" };
  return d < 0 ? { head: "지난 촬영보다 얕아졌어요", cls: "down" } : { head: "지난 촬영보다 깊어졌어요", cls: "up" };
}
