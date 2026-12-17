"""한글 등 비ASCII 경로에서도 이미지를 읽고 쓰기 위한 도우미.

Windows의 cv2.imread / cv2.imwrite 는 경로에 한글(예: '바탕 화면')이 있으면
오류 없이 None을 돌려주거나 저장에 실패한다. 파일은 numpy로 읽고 쓰고,
이미지 변환만 OpenCV(imdecode / imencode)에 맡겨 이 문제를 피한다.
"""
import os

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread 대체. 파일이 없거나 읽을 수 없으면 None."""
    try:
        data = np.fromfile(os.fspath(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite(path, img, params=None):
    """cv2.imwrite 대체. 확장자(.png, .jpg 등)로 형식을 정한다. 성공하면 True."""
    path = os.fspath(path)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        return False
    try:
        buf.tofile(path)
    except OSError:
        return False
    return True
