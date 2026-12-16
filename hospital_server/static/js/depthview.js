// 사진 위 깊이 색칠 (팀원 측정 도구의 overlay 와 같은 방식)
// 상처 안을 깊이 색(TURBO)으로 칠하고, 흰 경계선, 가장 깊은 곳 십자, 오른쪽 색 막대, 1 cm 눈금을 그린다.
import { TURBO } from "/static/js/turbo.js";

const cache = new Map();
export function loadMeta(url) {
  if (!cache.has(url)) cache.set(url, fetch(url).then((r) => { if (!r.ok) throw new Error("meta"); return r.json(); }));
  return cache.get(url);
}

function loadImg(url) {
  return new Promise((ok, bad) => { const im = new Image(); im.onload = () => ok(im); im.onerror = bad; im.src = url; });
}

// 색 막대 눈금 최댓값: 팀원 코드처럼 2 mm 단위로 올림
export function autoVmax(...depths) {
  const m = Math.max(...depths.filter((v) => v != null), 0);
  return Math.max(Math.ceil(m / 2) * 2, 2);
}

// view: 비교 화면에서 같은 실제 크기로 다시 자른 자료 ({...meta, crop: data URL}). 없으면 저장된 web/ 파일을 쓴다
export async function drawDepth(canvas, m, vmax, view = null) {
  const ctx = canvas.getContext("2d");
  if (!view && (!m?.files?.meta || !m?.files?.crop)) {
    canvas.width = canvas.height = 400;
    ctx.fillStyle = "#0f1720"; ctx.fillRect(0, 0, 400, 400);
    ctx.fillStyle = "#9aa7b4"; ctx.font = "15px sans-serif"; ctx.textAlign = "center";
    ctx.fillText("깊이 자료 없음", 200, 200);
    return null;
  }
  const [meta, img] = view ? [view, await loadImg(view.crop)]
                           : await Promise.all([loadMeta(m.files.meta), loadImg(m.files.crop)]);
  const S = img.width, n = meta.n, k = S / n;
  canvas.width = S; canvas.height = S;
  ctx.drawImage(img, 0, 0);
  const id = ctx.getImageData(0, 0, S, S), px = id.data;
  const inM = (gx, gy) => gx >= 0 && gy >= 0 && gx < n && gy < n && meta.mask[gy * n + gx] === "1";
  for (let y = 0; y < S; y++) {
    const gy = Math.floor(y / k);
    for (let x = 0; x < S; x++) {
      const gx = Math.floor(x / k);
      if (!inM(gx, gy)) continue;
      const o = (y * S + x) * 4;
      const edge = !inM(gx - 1, gy) || !inM(gx + 1, gy) || !inM(gx, gy - 1) || !inM(gx, gy + 1);
      if (edge) { px[o] = px[o + 1] = px[o + 2] = 255; continue; }
      const t = Math.min(Math.max(meta.depth01[gy * n + gx] / 10 / vmax, 0), 1);
      const c = TURBO[Math.round(t * 255)];
      px[o] = px[o] * 0.45 + c[0] * 0.55;
      px[o + 1] = px[o + 1] * 0.45 + c[1] * 0.55;
      px[o + 2] = px[o + 2] * 0.45 + c[2] * 0.55;
    }
  }
  ctx.putImageData(id, 0, 0);

  // 가장 깊은 곳
  const [dx, dy] = [(meta.deep[0] + 0.5) * k, (meta.deep[1] + 0.5) * k];
  ctx.lineWidth = 3; ctx.strokeStyle = "#000";
  ctx.beginPath(); ctx.arc(dx, dy, 7, 0, 7); ctx.stroke();
  ctx.lineWidth = 1; ctx.strokeStyle = "#fff";
  ctx.beginPath(); ctx.arc(dx, dy, 7, 0, 7);
  ctx.moveTo(dx - 11, dy); ctx.lineTo(dx + 11, dy); ctx.moveTo(dx, dy - 11); ctx.lineTo(dx, dy + 11); ctx.stroke();

  // 색 막대
  const bx = S - 24, by0 = 40, by1 = S - 40;
  for (let y = by0; y < by1; y++) {
    const c = TURBO[Math.round((1 - (y - by0) / (by1 - by0)) * 255)];
    ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; ctx.fillRect(bx, y, 12, 1);
  }
  ctx.strokeStyle = "#fff"; ctx.strokeRect(bx + 0.5, by0 + 0.5, 12, by1 - by0);
  const label = (t, x, y, align) => {
    ctx.font = "bold 13px sans-serif"; ctx.textAlign = align; ctx.textBaseline = "middle";
    ctx.lineWidth = 3; ctx.strokeStyle = "#000"; ctx.strokeText(t, x, y); ctx.fillStyle = "#fff"; ctx.fillText(t, x, y);
  };
  label(`${vmax} mm`, bx - 5, by0, "right");
  label("0", bx - 5, by1, "right");

  // 1 cm 눈금
  const cm = 10 / (meta.side_mm / S);
  if (cm > 8 && cm < S * 0.6) {
    ctx.lineWidth = 3; ctx.strokeStyle = "#fff";
    ctx.beginPath(); ctx.moveTo(14, S - 18); ctx.lineTo(14 + cm, S - 18); ctx.stroke();
    label("1 cm", 14, S - 32, "left");
  }
  return meta;
}
