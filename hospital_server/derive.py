"""팀원 측정 도구(wound_tool.py)의 결과 폴더를 웹 화면용 파일로 바꾼다.

입력 (history/<환자ID>/<촬영시각>/ 와 같은 구성)
  record.json   측정값(metrics), 경고(warnings)
  rgb.png       원본 컬러 사진
  mask.png      상처 영역 (흰색 = 상처)
  depth_mm.npy  기준면에서 상처 안쪽으로의 깊이 [mm], 상처 밖은 0

출력 (같은 폴더의 web/)
  crop.jpg      상처 중심으로 자른 사진 (실제 크기 = side_mm 정사각형)
  meta.json     잘라낸 범위의 깊이 격자, 상처 영역, 가장 깊은 점, 가로/세로 단면
  surface.ply   3D 표면 메쉬 (단위 mm, 사진 색)

자르는 방식은 팀원 코드의 crop_same_scale 과 같다 (중심 = 상처 무게중심, 한 변 = 상처 크기 x 1.7).
"""
import json
import os

import cv2
import cvio
import numpy as np

N = 200          # 깊이 격자 한 변 (meta.json)
PHOTO = 400      # crop.jpg 한 변 (px)
MESH = 120       # 3D 메쉬 격자 한 변
SIDE_FACTOR = 1.7
SECTION_SIGMA = 2.0 * N / 480    # 팀원 코드: 480px 패널에서 sigma 2
SECTION_MAX_MM = 50.0            # 측정할 모형 깊이는 5 cm 이하 (wound_tool.MAX_WOUND_DEPTH_MM 과 같게)


def _affine(metrics, side_mm, size):
    cx, cy = metrics["centroid_px"]
    s = size / (side_mm / metrics["mm_per_px"])
    return np.array([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]], np.float64)


def _crop(img, metrics, side_mm, size, interp, border=0):
    return cv2.warpAffine(img, _affine(metrics, side_mm, size), (size, size), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def _write_ply(path, rgb, depth, side_mm):
    n = depth.shape[0]
    s = side_mm / n
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    x = (j - n / 2 + 0.5) * s
    y = -(i - n / 2 + 0.5) * s           # 사진 위쪽 = +y
    z = -depth                            # 상처 안쪽 = 아래
    col = rgb[:, :, ::-1]                 # BGR -> RGB
    vert = np.zeros(n * n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                  ("r", "u1"), ("g", "u1"), ("b", "u1")])
    vert["x"], vert["y"], vert["z"] = x.ravel(), y.ravel(), z.ravel()
    vert["r"], vert["g"], vert["b"] = col[:, :, 0].ravel(), col[:, :, 1].ravel(), col[:, :, 2].ravel()
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tri = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    face = np.zeros(len(tri), dtype=[("n", "u1"), ("v", "<i4", 3)])
    face["n"], face["v"] = 3, tri
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {len(vert)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 f"element face {len(face)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        f.write(vert.tobytes())
        f.write(face.tobytes())


def _load(folder):
    with open(os.path.join(folder, "record.json"), encoding="utf-8") as f:
        rec = json.load(f)
    rgb = cvio.imread(os.path.join(folder, "rgb.png"))
    mask = cvio.imread(os.path.join(folder, "mask.png"), 0)
    depth = np.load(os.path.join(folder, "depth_mm.npy"), allow_pickle=False).astype(np.float32)
    if rgb is None or mask is None:
        raise ValueError("rgb.png 또는 mask.png 를 읽지 못했습니다")
    if depth.shape != mask.shape or rgb.shape[:2] != mask.shape:
        raise ValueError("rgb, mask, depth 크기가 서로 다릅니다")
    return rec["metrics"], rgb, mask, depth


def _view(m, rgb, mask, depth, side):
    """한 변이 side [mm] 인 정사각형으로 잘라 (사진 jpg bytes, meta) 를 만든다."""
    photo = _crop(rgb, m, side, PHOTO, cv2.INTER_LINEAR, (40, 40, 40))
    jpg = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    mk = _crop(mask, m, side, N, cv2.INTER_NEAREST) > 127
    dp = np.where(mk, _crop(depth, m, side, N, cv2.INTER_LINEAR), 0.0)
    if mk.any():
        py, px = np.unravel_index(int(np.argmax(np.where(mk, dp, -1e9))), dp.shape)
    else:
        py, px = N // 2, N // 2
    blur = np.clip(cv2.GaussianBlur(dp, (0, 0), SECTION_SIGMA), 0.0, SECTION_MAX_MM)
    pos = [round((k - N / 2) * side / N, 2) for k in range(N)]
    meta = {
        "side_mm": round(side, 3),
        "n": N,
        "depth01": np.round(np.clip(dp, -100, 1000) * 10).astype(int).ravel().tolist(),   # 0.1 mm 단위
        "mask": "".join("1" if v else "0" for v in mk.ravel()),
        "deep": [int(px), int(py)],
        "section_h": {"x": pos, "d": [round(float(v), 2) for v in blur[N // 2, :]]},
        "section_v": {"x": pos, "d": [round(float(v), 2) for v in blur[:, N // 2]]},
    }
    return jpg, meta


def view(folder, side):
    """비교 화면용: 원본 사진에서 한 변 side [mm] 로 다시 잘라 돌려준다 (두 측정을 같은 실제 크기로 맞출 때)."""
    m, rgb, mask, depth = _load(folder)
    return _view(m, rgb, mask, depth, float(side))


def derive(folder):
    """folder 안에 web/ 을 만든다. 성공하면 meta(dict)를 돌려준다."""
    m, rgb, mask, depth = _load(folder)
    side = SIDE_FACTOR * float(m["extent_mm"])
    out = os.path.join(folder, "web")
    os.makedirs(out, exist_ok=True)
    jpg, meta = _view(m, rgb, mask, depth, side)
    with open(os.path.join(out, "crop.jpg"), "wb") as f:
        f.write(jpg)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, separators=(",", ":"))

    mrgb = _crop(rgb, m, side, MESH, cv2.INTER_AREA, (40, 40, 40))
    mmk = _crop(mask, m, side, MESH, cv2.INTER_NEAREST) > 127
    mdp = np.where(mmk, _crop(depth, m, side, MESH, cv2.INTER_LINEAR), 0.0)
    _write_ply(os.path.join(out, "surface.ply"), mrgb, mdp, side)
    return meta


if __name__ == "__main__":
    import sys
    for d in sys.argv[1:]:
        derive(d)
        print("웹 파일 생성:", os.path.join(d, "web"))
