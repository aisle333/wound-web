"""피부 기준면 맞추기 (RANSAC + SVD). wound_tool.py 의 fit_plane_ransac 과 같은 방식.
촬영 앱(실시간 거리·기울기)과 서버(깊이 기반 경계)가 같이 쓴다."""
import numpy as np


def fit_plane(pts, iters=150, thresh=0.002, max_pts=3000, rng=None, near=None):
    """pts: (N,3) [m]. 돌려주는 값: (n, c, 인라이어 비율, 인라이어 잔차 RMS [m]) 또는 None.
    n 은 카메라 쪽을 향하는 단위 법선, c 는 인라이어 점들의 중심.
    near [m] 를 주면 카메라에 가장 가까운 면(가장 가까운 점에서 near 이내)으로 먼저 평면을 찾고,
    그 평면에 맞는 점을 전체에서 다시 모아 다듬는다. 고리에 책상·바닥이 같이 보여도 피부(몰드 윗면)를 잡게."""
    if near is not None and len(pts) > 0:
        r = _fit_near(pts, iters, thresh, max_pts, rng, near)
        # 키가 낮은 몰드: 몰드 윗면과 책상이 near 안에 같이 들어오면 넓은 책상이 기준면으로 잡힌다.
        # 기준면보다 6 mm 넘게 카메라 쪽으로 솟은 평평한 면이 충분히 있으면 그쪽(= 몰드 윗면 = 피부)으로 다시 맞춘다.
        for _ in range(3):
            if r is None:
                break
            n, c = r[0], r[1]
            up = pts[((pts - c) @ n) > 3 * thresh]
            if len(up) < max(100, 0.05 * len(pts)):
                break
            r2 = fit_plane(up, iters, thresh, max_pts, rng)
            if r2 is None or r2[2] < 0.5:            # 솟은 점들이 평평한 면이 아니면(손가락 등) 무시
                break
            r = _refine(pts, r2, thresh)
        return r
    rng = rng or np.random.default_rng(0)
    if len(pts) > max_pts:
        pts = pts[rng.choice(len(pts), max_pts, replace=False)]
    return _ransac(pts, iters, thresh, rng)


def _refine(pts, r, thresh):
    """평면 r 에 맞는 점을 전체에서 다시 모아 SVD 로 다듬는다."""
    n, c = r[0], r[1]
    inl = np.abs((pts - c) @ n) < thresh
    if inl.sum() < 100:
        return r
    P = pts[inl]
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    if n[2] > 0:
        n = -n
    return n, c, float(inl.mean()), float(np.sqrt(np.mean(((P - c) @ n) ** 2)))


def _fit_near(pts, iters, thresh, max_pts, rng, near):
    if True:
        z0 = np.percentile(pts[:, 2], 2)
        sub = pts[pts[:, 2] <= z0 + near]
        r = fit_plane(sub, iters, thresh, max_pts, rng) if len(sub) >= 100 else None
        if r is None:
            return fit_plane(pts, iters, thresh, max_pts, rng)
        return _refine(pts, r, thresh)


def _ransac(pts, iters, thresh, rng):
    best, best_in = -1, None
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        inl = np.abs((pts - s[0]) @ n) < thresh
        if inl.sum() > best:
            best, best_in = inl.sum(), inl
    if best_in is None or best < 100:
        return None
    P = pts[best_in]
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    if n[2] > 0:
        n = -n
    rms = float(np.sqrt(np.mean(((P - c) @ n) ** 2)))
    return n, c, float(best_in.mean()), rms
