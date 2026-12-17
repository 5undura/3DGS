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

- 결론: 사진 폴더 경로는 처음 쓰는 사람 기준으로 막힘 없이 끝까지 간다. 스케일 가정(카메라 높이 1.4 m)도 이 촬영엔 맞았다.
- 한계: 영상에서 뽑은 프레임이라 이웃 사진 겹침이 폰으로 따로 찍은 사진보다 훨씬 크고, 카메라·노출·높이가 모두 같다.
  "순서 없음" 만 시험했고 "겹침 적음·카메라 섞임·높이 다름" 은 아직이다. sequential 이 통한 것도 이 겹침 덕일 수 있다.
