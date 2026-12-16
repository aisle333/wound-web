"""피부 기준면 맞추기 (RANSAC + SVD). wound_tool.py 의 fit_plane_ransac 과 같은 방식.
촬영 앱(실시간 거리·기울기)과 서버(깊이 기반 경계)가 같이 쓴다."""
import numpy as np


def fit_plane(pts, iters=150, thresh=0.002, max_pts=3000, rng=None, near=None):
    """pts: (N,3) [m]. 돌려주는 값: (n, c, 인라이어 비율, 인라이어 잔차 RMS [m]) 또는 None.
    n 은 카메라 쪽을 향하는 단위 법선, c 는 인라이어 점들의 중심.
    near [m] 를 주면 카메라에 가장 가까운 면(가장 가까운 점에서 near 이내)으로 먼저 평면을 찾고,
    그 평면에 맞는 점을 전체에서 다시 모아 다듬는다. 고리에 책상·바닥이 같이 보여도 피부(몰드 윗면)를 잡게."""
    if near is not None and len(pts) > 0:
        z0 = np.percentile(pts[:, 2], 2)
        sub = pts[pts[:, 2] <= z0 + near]
        r = fit_plane(sub, iters, thresh, max_pts, rng) if len(sub) >= 100 else None
        if r is None:
            return fit_plane(pts, iters, thresh, max_pts, rng)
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
    rng = rng or np.random.default_rng(0)
    if len(pts) > max_pts:
        pts = pts[rng.choice(len(pts), max_pts, replace=False)]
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
