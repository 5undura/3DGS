# 사진 폴더 입력 결과 (P19)

## 순서 없는 사진 폴더를 처음 쓰는 사람처럼 (12-17)

`C:\3DGS\exp_photo`: room4 영상 프레임 992장 중 5장마다 1장(199장, 3840×2160 아닌 원본 그대로)을 `IMG_<무작위 4자리>.jpg` 로
이름을 섞어 복사 → `indoorgs init proj --images photos` → `check` → `run proj`. 설정은 하나도 안 고침(init 이 적은
`register: {matcher: sequential}`, 새 기본값 detect auto + flat_seed).

| 단계 | 결과 |
|---|---|
| init·check | 도구·LingBot 자동 발견, `all required items ok`. 경고 없음 |
| extract | 199장 그대로 복사, 17초 |
| register | **198/199 등록**, 4분 20초 (sequential_matcher, 이름이 섞였는데도 통함) |
| diagnose | "photo input: 2 rotation jumps between consecutive names, not dropped" 경고만, 버린 사진 0 (P14-3 대로) |
| walls | 벽 2·바닥(천장 못 찾음), 1 단위 = **0.3624 m** (같은 방 영상 런 0.3667 m, −1.2%), 시드 3,590 |
| train | 1,258,698 스플랫, 반투명 96.7%, 6분 23초 (eval 없음: 기본 `eval_split: false`) |
| cleanup | −3.3% (< 5%) |
| fill·finetune·merge·qa·report | 정상. qa 경고 "semi-transparent 95.5% > 92%" 1개 (방 런은 모두 96~98% 라 이 건물의 평상치) |
| 전체 | **12분 8초, rc 0, 손으로 고친 것 없음** |

- 결론: 사진 폴더 경로는 처음 쓰는 사람 기준으로 막힘 없이 **끝까지 간다(완주만 검증, eval 없어 PSNR 없음)**.
- **Fable 검수로 찾은 버그 (고침, 12-17)**: walls 의 1 단위 = 0.3624 m 는 맞았지만 **최종 PLY 는 merge 가 바닥을 다시 재서
  ×0.3110 (14% 작게)** 놓았다(카메라 높이 1.19 m 로 나옴). 영상 런(`exp_e2e/nofloor`)도 같았다: corridor12 ×1.156 대 1.391,
  room5 ×0.310 대 0.366. 도면 없는 모든 프로젝트가 14~17% 작게 나오고 planes·시드와 크기가 어긋났던 것. → merge 자동 배치가
  같은 모델로 만든 planes.json `frame`(검출 바닥 평면에 다시 맞춘 것)을 쓰게 함(`colmap/auto_place.walls_frame`,
  `stages/merge._walls_frame`). 세 구간 모두 카메라 높이 1.19/1.16 → 1.40 m.
- sequential 이 섞인 이름에 통한 이유: plain 경로는 `overlap 20 + loop_detection` 이라 199장에선 앞뒤 20장이 전체 쌍의 약 20% 를
  무작위로 덮고 vocab tree 가 나머지를 이었다. 1000장이면 약 4% 로 줄어 위험(init 은 사진에도 sequential 을 적고, `config.py:46`
  주석은 "순서 없는 사진은 exhaustive" — 어긋남).
- 천장 못 찾음: 천장 후보가 바닥 칸의 10% 만 덮어(흰 천장, 기준 30%) 기각. 벽도 4면 중 2면. fill 은 천장을 카메라 높이 × 1.83
  (약 2.56 m)로 가정했는데 detect 가 본 높이는 2.23~2.40 m.
- qa: `qa.json` `ok: false`(반투명 문턱) 인데 run 은 `result: ok`. 벽 비침 새 시점 17.0%, VR 38.6%.
- 한계: 영상에서 뽑은 프레임이라 이웃 사진 겹침이 폰으로 따로 찍은 사진보다 훨씬 크고, 카메라·노출·높이가 모두 같다.
  "순서 없음" 만 시험했고 "겹침 적음·카메라 섞임·높이 다름" 은 아직이다. sequential 이 통한 것도 이 겹침 덕일 수 있다.

## 겹침 적은 사진 62장 (12-17, Fable 제안, 바꾼 것: 간격 5 → 16)

`C:\3DGS\exp_photo16`: 같은 room4 프레임을 16장마다 1장(62장), 이름 섞음(`mapping.csv` 에 원본 이름), 설정 그대로.

| 항목 | 결과 | Fable 기준 |
|---|---|---|
| 등록 | **61/62**, 한 조각(`pieces_10` 1), 매칭 43초·mapper 18초 | ≥ 56, 한 조각 → 통과 |
| 벽 검출 | **벽 0**(후보 3 기각), 바닥만, 천장 못 찾음 → 시드 2,620 은 바닥에만 | — |
| 스케일 | 1 단위 = 0.3430 m (영상 0.3667, **−6.5%**), 첫 추정 카메라 1.18 m → 바닥 평면으로 ×1.185 | ±5% → **경계 밖**(실패 기준 10% 안) |
| 학습 | 883,303, 반투명 94.0%, cleanup −4.2% | ≤ 97% → 통과 |
| 전체 | 7분 30초, rc 0, 손댄 것 없음 | rc 0 → 통과 |

- 사진 수가 1/3 이 되어도 등록·완주는 그대로다. 약한 곳은 **검출**(벽 0)과 **스케일**(−6.5%). 둘은 별개: 스케일은 벽 수와 상관없이
  바닥 평면 + 카메라 높이 중앙값으로만 정해지고(199장 런도 같은 방식), −6.5% 는 61대 카메라 높이 표본(p10 0.89 ~ p90 1.40 m) 탓.
  정확한 크기는 `scale.known_length`(줄자 한 번) 쪽이 답.
- 벽 후보 기각 이유(Fable, `planes.json detect.rejected`): x+ −0.75 m "too low spread (0.35 of 2.28 m)"(261점), y+ −2.12 m "too short
  (0.76 m)"(186점), y− 3.60 m "too short (0.86 m)"(300점). 점 수는 모두 기준 이상. CPU 시험: `min_points` 30·20, `k`, `planarity`, `max_gap`
  은 효과 없음, `min_len` 0.7 만 벽 1개를 살리지만 게이트 없이 주면 corridor12 가 7 → 9 로 벽을 지어냄 → 효과가 작아 보류(큐).
- 이 런에서 merge 재실행 버그 하나를 더 찾음(고침): 자동 배치(`auto_frame` 등)가 `layout.json` 에서 "사용자 값" 으로 다시 읽혀 스케일을
  고친 뒤에도 옛 배치가 남았다 → 자동 배치는 room_hint 처럼 매번 다시 계산, 손으로 고친 값은 `"source": "manual"`.
  고친 merge 로 다시 돌린 결과: walls frame ×0.3430 사용.
