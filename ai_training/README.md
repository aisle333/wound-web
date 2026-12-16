# 상처 경계 AI 학습·시험

공개 발궤양 데이터 FUSeg 로 학습한 작은 U-Net. 결과는 TR(상처 경계 AI) 참고.

```
git clone --depth 1 --filter=blob:none --sparse https://github.com/uwm-bigdata/wound-segmentation ws
cd ws && git sparse-checkout set "data/Foot Ulcer Segmentation Challenge" && cd ..
pip install torch onnx opencv-python matplotlib
python train_seg.py "ws/data/Foot Ulcer Segmentation Challenge" out 20
python evaluate_seg.py "ws/data/Foot Ulcer Segmentation Challenge" out
```
- 학습 710장 / 검증 100장(에폭 선택) / 시험 200장(공식 validation, 최종 평가에만 사용)
- 끝나면 out/wound_seg.onnx 를 웹 서버의 models/ 에 복사
- results/ : 이번 학습 결과 (학습 곡선, 시험 결과, 그림, 모델 가중치)
- 시험셋 사진별 평균 Dice 0.6543 (잠정 기준 0.70 미달). 작은 상처에서 약함. 개선: 사전학습 인코더, 긴 학습, 큰 입력
