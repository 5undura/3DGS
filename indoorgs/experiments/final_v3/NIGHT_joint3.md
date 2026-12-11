# 밤 실험 3 (12-12 새벽): opacity 정리(merge47~49) + 시작점 opacity 자르기(joint9) → merge50/51

채택본 `merged`(merge41)·후보 `merged_m45` 는 건드리지 않음. 모두 새 폴더.

## 결론
- **NaN 원인 확인**: joint7 의 NaN·+inf 는 시작점(merge34)의 opacity logit > 16 스플랫 때문.
  시작점 logit 을 15 로 자르기만 한 joint9 는 **모든 export 에서 NaN 0, inf 0**.
  화질은 joint7 과 같음 (PSNR 28.30 vs 28.36, Fable: 24뷰 상호 31~37 dB, 회귀 없음).
- **merge50 = joint9 + merge45 와 같은 이식 상자** → merge45 와 같은 모습인데 파일에 NaN/inf 없음.
  Fable: "merge45 대신 merge50 권장".
- **opacity 정리**: merge45 에서 opacity<0.1 을 지운 merge48 (1072만, −29%) 은 정지 화면에서 거의 같음.
  <0.05 (merge47) 는 사실상 동일하지만 −12% 뿐, <0.2 (merge49, 704만) 는 바닥 반점·벽 얼룩이 생겨 탈락.
  같은 정리를 merge50 에 한 **merge51 (1076만)** 도 merge50 대비 차이 merge48 수준 (평균 0.85~2.05/255).
- 추천 (교체는 사용자 판단): **merge50** (화질 그대로, 파일 깨끗) 또는 VR 부담이 크면 **merge51**.
  merge51/48 은 머리 움직일 때 반짝임·fps 를 헤드셋에서 직접 봐야 함.

## 표
| run | 바꾼 것 | 스플랫 | NaN / inf | 반투명 | 학습 시점 PSNR (899장) |
|---|---|---|---|---|---|
| joint7 (참고) | - | 15,000,000 | 101k / ~32k | 87.9% | 28.36 |
| joint9 | 시작점 opacity logit ≤ 15 (42,053개 자름) | 15,000,000 | 0 / 0 | 87.9% | 28.30 |
| merge45 (참고) | joint7_nonan + 이식 상자 | 15,019,813 | 0 / 0 (graft 때 +inf→20) | 87.4% | 28.04 |
| merge47 | merge45 − opacity<0.05 | 13,145,468 | 0 / 0 | 85.7% | 28.17 |
| merge48 | merge45 − opacity<0.1 | 10,716,726 | 0 / 0 | 82.5% | 28.06 |
| merge49 | merge45 − opacity<0.2 | 7,044,107 | 0 / 0 | 73.3% | 26.51 (방 −1~3.5 dB) |
| merge50 | merge45 상자 그대로, 바탕 joint7_nonan → joint9 | 15,121,370 | 0 / 0 | 87.7% | 27.99 |
| merge51 | merge50 − opacity<0.1 | 10,762,018 | 0 / 0 | 82.7% | 28.05 |

PSNR 은 `joint5/run_eval.ps1` (이름순 8장마다 1장, 899장). joint9·merge 모두 이 사진을 학습에 썼으므로 학습 시점 PSNR.

## joint9 NaN 표
`joint9/nan_joint9.md`: 5000~30000 전부 NaN 0, ±inf 0. 반투명 85.1 → 90.9 → 87.9%.

## 드라이브
`5차_최종_v3/merge48`, `merge50`, `merge51` 업로드 (upload_drive_1209.log).

## 파일
- `joint9/`: clamp_init.py, run_joint9.ps1, nan_joint9.md, joint9_train.log (26분), cmp_j7_j9_*.png (merge41 | joint7n | joint9)
- `merge47/`: prune_opacity.py, cmp4548_*.png (merge45 | 47 | 48); `merge48/`, `merge49/` (cmp4549: 45 | 48 | 49)
- `merge50/`: graft.py (merge45 와 같고 BASE 만 joint9), graft.log, cmp4550_*.png (45 | 50)
- `merge51/`: prune.log, cmp5051_*.png (48 | 50 | 51)

## 남은 것
- 헤드셋에서 merge50 / merge51 fps·반짝임 확인.
- 반투명 87% 는 그대로 — 별도 실험 필요 (opacity 정규화, 학습 중 prune 등).
