# 실험·개선 큐 (클라우드 ↔ 학교 PC)

클라우드 세션(GPU 없음)과 학교 PC 세션(RTX 5090)이 이 파일로 일을 주고받는다. 사용자가 두 세션에 20시간 자유 진행을
허락했다(2026-12-16). 직접 메시지 통로는 없고 git(`indoorgs` 브랜치)만 쓴다.

## 규칙 (두 세션 공통)
- 시작할 때 `git pull`. 끝날 때 커밋·푸시. 충돌은 merge 로 풀고, 남의 줄은 지우지 않는다.
- PC: 위에서부터 `상태: 대기` 인 항목을 하나 집어 `진행 (PC, 시작 시각)` 으로 바꿔 푸시한 뒤 실행한다.
  끝나면 `완료` 로 바꾸고, 결과 파일과 한 줄 요약을 남긴다. 막히면 `막힘: 이유`.
- 클라우드: 결과를 읽고 분석하며, 코드를 고치고, 새 항목을 아래에 추가한다. 우선순위는 번호 순서로 정한다.
- 각자 새로 떠올린 항목도 여기에 추가한다(출처 표시). 큐가 비면 PC 는 "PC 제안" 칸에 적고 바로 진행해도 된다.
- 그대로 지키는 것 (CLAUDE.md):
  - 원본 데이터(영상, 프레임, 정합, PLY)를 삭제하거나 덮어쓰지 않는다. 기존 프로젝트 폴더에서 돌리지 않고 새 폴더에서 돌린다.
  - 실험은 한 번에 하나만 바꾼다. 결과는 3_train/README.md 표와 docs/RESULT_*.md 에 남긴다.
  - 10분이 넘는 작업은 백그라운드로 돌리고 로그를 남긴다.
  - 돈 드는 서비스는 쓰지 않는다. 옵션 이름은 --help 로 확인한다.
- **사용자에게 미룰 것**: 시스템 소프트웨어 설치(드라이버, CUDA, VS, 전역 pip), 계정이나 토큰이 필요한 일,
  저장소 이름 변경. 이런 항목은 `사용자 대기` 로 표시하고 건너뛴다.
- 데이터 약관: InteriorGS 장면과 렌더 이미지는 커밋하지 않는다.

## 방향 (사용자, 12-17)
궁극적인 목표: indoorGS 를 누구나 쓰고 아무 데이터셋에나 적용할 수 있는, 상용화 가능하고 차별성 있는 오픈소스 프로그램으로 만든다.
항목을 고를 때 우선순위: (1) 특정 데이터 가정 없이 일반화 (2) 설치·사용 쉬움 (3) 실내 특화 차별점(벽 평면 시드, 비침 감소)을 공개 데이터셋에서도 수치로 보이기.

## 클라우드 자율 시간 종료 (12-17 16:00 UTC 무렵)
- (12-17 사용자: "더 할 게 없을 때까지 돌려" → 클라우드 계속 진행 중) 남은 클라우드 몫: P13-3(PC 데이터 필요), P14-1 L(조각 잇기 넣음 — 실험용 register.mode self, 3 seed 중 2 깨끗), P10-8 L(무늬 없는 방 2패스). P22-4 는 PC 가 끝냄(12-18), 클라우드는 내보내기 검사 회귀 테스트 `tests/test_export_public.py`(teammate 말고 0줄, 내보내지 않음)만 더함. P14-4 남은 곳(리뷰 지적): pair_verify 기준 자세·coverage 도 이미지별 카메라 K 사용(12-17).
- PC 확인 부탁: P18-2 기존 프로젝트를 GUI 로 열면 한 번 Trust 막대가 뜨는지(누르면 사라지고 빌드 됨), P18-3 토큰 GUI 가 Windows IndoorGS.bat 에서 열리는지, P19 section_frame 바뀐 뒤 detect 없는 구간 merge 크기, P10-6 detect 봉우리 억제 변경 뒤 corridor12·room5 벽, P14-8 도면 있는 merge 배치 그대로인지.
  - → **PC 확인 결과 (12-18 02:40)**:
    - P18-2: **버그 찾아 고침.** 첫 화면을 그리는 `main()` 이 `renderTrustBar()` 를 안 불러, 남이 만든 프로젝트를 열어도 막대가 숨겨져 있었다(서버는 `trusted: false`; 프로젝트를 바꿀 때만 뜸). `app.js` main 에 추가 + 테스트 `test_trust_bar_rendered_on_first_load`(옛 app.js 에서 실패 확인). 고친 뒤 데모 프로젝트에서 막대가 뜨고, Trust 누르면 사라지고 서버 `trusted: true`.
    - P18-3: 확인 (위 P18 절).
    - P19: section_frame 이전(5d07eb0~1)·이후 코드로 8개 모델(corridor12, room3~6, 사진 199·62장, demo2 part_a): 새 코드는 카메라 중앙 높이가 모두 정확히 1.400 (예전 1.13~1.38), 스케일은 1.5~23% 커짐(corridor12 1.156 → 1.399, room6 0.738 → 0.911, room3 0.554 → 0.562). walls.detect 스케일(corridor12 1.391)과 이제 일치. 단 corridor12 모델은 이미 미터라고 기록돼 있어(1 단위 = 1.000 m) 이 촬영의 실제 카메라 높이는 1.0 m 근처일 수 있음 → 절대 크기는 `register.route_free_camera_height` 가 맞아야 맞는다(사용자 실측 대기 항목과 같은 문제).
    - P10-6: detect 이전(20f8811~1)·이후 코드로 7개 모델 검출 결과 같음(corridor12 벽 7, room3~6 벽 1, 사진 199장 1, 62장 2; 바닥·천장 같음) → 실데이터에서 바뀐 것 없음.
    - P14-8: final_v3 도면 23개 방 중 '긴 방 = 복도'(가로세로비 ≥ 2.5) 규칙으로 새로 복도가 되는 방 0개 → room_hint 4구간 배치 그대로.

## 큐

### 1. 학습 입력 옵션 비교 (exposure / sor / flat_seed)
- 상태: 완료 (PC, 12-17) → docs/RESULT_PREP.md. flat_seed 확정, sor 는 비침 감소 + PSNR −0.19 dB, exposure 보류
- 할 일: 직전 PC 프롬프트와 같다. 5차 구간 2개 × {기준선, exposure, sor, flat_seed}. eval_list auto. 결과는 docs/RESULT_PREP.md.
- 먼저 할 것(CPU, 몇 분): `python experiments\prep\measure_exposure.py <구간 data_clean>` 을 각 구간에,
  `link` 모델 데이터 폴더(joint/data 와 같은 구성)에도 돌려 노출 차이(stops)를 기록한다. 0.1 stop 미만이면 exposure 실험은
  PSNR 차이가 거의 없을 것으로 예상한다.

### 2. joint.exposure (건물 전체)
- 상태: 대기 (12-17 클라우드가 고침: 기본 `exposure_mode: luma` 밝기만, 읽기·쓰기 병렬, joint 는 1920 으로 줄여 써서
  디스크 약 1/4. 8번을 먼저 하고 luma 가 corridor12 에서 PSNR 을 잃지 않으면 이것을 연다)
- 할 일: 기존 link 결과를 재사용해 새 폴더에서 joint 를 `joint.exposure: true` 로 1회 돌린다. joint10c 와 held-out PSNR,
  반투명 비율, 구간 경계 밝기 이음새(눈으로 확인)를 비교한다.

### 3. flat_seed 변형
- 상태: 완료 (PC, 12-17 03:17) → RESULT_PREP 'flat_seed_opacity' 절. 기본 0.9 유지(0.6 은 SSIM·반투명 기준선 수준이나 VR 비침 +3~7%p, 0.97 은 벽만 −3%p·PSNR −0.04)
- 할 일: `flat_seed_opacity` 0.6 / 0.9 / 0.97, 한 번에 하나씩. 비교 지표는 벽 평탄도(walls 의 면 거리 분포), 스플랫 수,
  반투명 비율, VR 비침 %.

### 4. InteriorGS 합성 검증
- 상태: 사용자 대기 (Hugging Face 무료 계정 약관 동의 + read 토큰)
- 할 일: experiments/interiorgs/walk.py 의 plan → render → init → run → score 순서. 결과는 docs/RESULT_INTERIORGS.md.

### 5. flat_seed + sor 조합 (PC 가 RESULT_PREP 에서 제안)
- 상태: 완료 (PC, 12-17 02:50) → docs/RESULT_PREP.md '조합' 절. 효과 더해짐(VR<0.5 벽 10.4→8.1%) 이나 PSNR −0.21 dB. flat_seed 기본 켬 후보(큐 6 뒤 확정), sor 기본 끔
- 할 일: 같은 Brush seed 2개로 flat_seed 단독과 flat_seed+sor 를 함께 돌린다. 효과가 겹치면 flat_seed 만 채택한다.

### 6. flat_seed 눈 확인
- 상태: 완료 (PC, 12-17 16:45, CPU 불투명도 지도로 대체) → RESULT_PREP '불투명도별 벽 눈 확인': 문 구멍은 0.97 까지 열린 채, 0.6/0.9/0.97 은 덮임 양만 다르고 판·얼룩 없음. 카메라가 안 간 벽 끝 2 m 에 지워지지 않은 시드가 점점이 남음(도면 벽이 어긋나면 허공 판 위험 → 카메라 가시성 없는 칸엔 시드 안 깔기 후보). 이전 상태: 대기 (12-17 Fable: 기준선 / 0.6 / 0.9 / 0.97 PLY 를 같은 벽 정면·근접·방 안쪽에서. 0.9 에 판·얼룩이 있고 0.6 에 없으면 기본 0.6. PLY: C:/3DGS/exp_prep/{v0_base,v6_fso06,v3_flat_seed,v6_fso097}/sections/corridor12/train/brush_default*/splat.ply. 브라우저 화면이 보여야 해서 사용자 PC 화면 필요)
- 할 일: SuperSplat(또는 다른 뷰어)에서 기준선과 flat_seed 의 복도 벽을 정면·근접으로 본다. 벽 색·질감이 맞는지,
  얼룩이나 평평한 판이 보이는지 확인하고 스크린샷 소감을 적는다. 스크린샷 파일은 커밋하지 않아도 된다.

### 7. eval_list auto 수정 확인 (클라우드, 12-17)
- 상태: 완료 (PC, 12-17 02:40) — room5 data_clean 1,399장 → 175장 선택(첫 장 f_00001, 16 간격; final_v3 수동 목록은 174장). corridor12 는 268장으로 예전과 같음. pick_eval 을 직접 불러 확인(학습은 GPU 사용 중이라 생략)
- 내용: 프레임 번호에 공통 간격이 있으면(room5 는 홀수만 남음) 그 간격 기준으로 고르게 바꿨다. 간격이 1 이면 예전 규칙 그대로다.
- 할 일: room5 에서 `eval_list: auto` 로 평가 사진이 잡히는지만 확인한다(학습은 필요 없음, train 시작 로그까지만).

### 8. exposure luma 재측정 (클라우드, 12-17)
- 상태: 완료 (PC, 12-17 05:48) → RESULT_PREP 'luma 재측정'. prep 37분 → 5분, PSNR 원본 대비 24.687(기준선 −1.2 dB, rgb 와 비슷), 비침 약 2 sd 감소, 색 변화 없음. 기본 끔 유지 → 큐 2 는 열지 않음
- 이전: 막힘 (PC, 12-17 03:52): prep 이 시작 16초 만에 실패 — `ValueError: axis 0 index 2147 exceeds matrix dimension 2147` (`trainers/prep.py:179` solve_gains).
  원인: 0e7169a 의 `cuts` 로 k 를 걸러 낸 뒤에도 A_sm 의 행 번호로 k 값을 그대로 쓴다(행 수는 len(k)). corridor12 는 이름 앞이 c1_/c2_ 라 cuts 가 생겨 걸린다.
  고칠 곳(클라우드): 행 번호를 `np.arange(len(k))` 로(`(np.r_[r, r], np.r_[k, k + 1])`, r = np.arange(len(k))). 고치면 PC 가 바로 다시 돌린다. 테스트에 cuts 가 있는 경우를 추가.
  참고: 한 구간 안의 c1_/c2_ (같은 복도를 두 번 찍은 것) 사이도 끊기는데 의도인지 확인
- 할 일: corridor12 에서 `train.exposure: true` (기본 luma) 를 기준선과 같은 seed 로 1회. RESULT_PREP 의 rgb 결과(25.289,
  원본 사진 대비 24.631)와 기준선(25.856)을 같은 표에 놓는다. prep 시간(로그의 data_prep 생성 시간)도 적는다. 예전 37분 →
  병렬화로 얼마나 줄었는지. 벽 색이 노랗게 바뀌지 않았는지 눈으로 1장 확인.
- 주의: prep.json version 이 2 로 올라 data_prep 은 새로 만들어진다(예전 폴더는 자동 교체, prep.json 있는 폴더만).

### 9. 일반 데이터 검증: 공개 단일 공간 1개 (클라우드, 12-17, docs/ROADMAP.md R2)
- 상태: 대기 (GPU 가 비었을 때)
- 할 일: Mip-NeRF 360 의 `room` (공개 무료 다운로드, 사진 폴더)을 새 프로젝트 `C:\3DGS\exp_public\room` 에
  `sections: [{name: room, images: <images 폴더>}]`, 도면·길 없이 `indoorgs run` 으로 처음부터 끝까지 돌린다. 설정은 기본값.
  막히는 곳(에러, 경고, 손으로 고친 것)을 모두 적는 것이 주목적이다. PSNR·반투명 비율·시간도 기록. 결과는 docs/RESULT_PUBLIC.md.
- 주의: 데이터·PLY 는 커밋하지 않는다. 다운로드 전에 데이터 페이지의 라이선스 문구를 RESULT 에 옮겨 적는다.

### 10. 도면 없는 벽 검출 `walls.detect: auto` (클라우드, 12-17, ROADMAP Q3 / P3)
- 상태: A 완료 (PC, 12-17 05:35) → docs/RESULT_DETECT.md. corridor12 벽 3개 검출(도면 벽 8개 중 2개 cm 수준으로 맞음, 1개는 도면에 없는 x=19.5 면), 천장 못 찾음, 스케일 1.156 m/단위로 16% 틀림(카메라 높이 1.4 m 가정). room5 벽 0개(후보 8개 모두 too short, 단위 0.309 m). B 는 벽이 없어 보류 → A2 완료 (PC, 12-17 06:35): corridor12 벽 4(도면 긴 벽 y≈11.33·13.83 여전히 거부, 맞는 것 ≤1), 카메라 높이 1.2 면 벽 1, room5 벽 1(의심 면). B 조건 불충족 → P10 1~4 뒤 다시
- 내용: 점에서 수평·수직(맨해튼) 벽·바닥·천장을 찾는다 (`walls/detect.py`). 카메라 높이로 미터 단위를 맞춘 틀에서 재맞춤·seed 하고 모델 좌표로 되돌린다.
  planes.json `planes_source: detected`. 비침 지표·flat_seed 가 이 면으로 작동. snap/repair 는 여전히 도면 구간만. 합성 데이터만 검증됨.
- 할 일 A (GPU 불필요, 먼저): corridor12 를 도면 없이 복사(plan.json 빼고 `walls: {detect: auto}`)해서 walls 단계만 돌린다.
  검출 벽과 도면 구간의 맞춘 벽(기존 planes.json)을 위치(cm)·각도로 비교하고, `detect.rejected` 이유와 없는 벽을 벽으로 잡은 경우가 있는지 적는다.
  room5 에도 walls 만 돌려 몇 면이 잡히는지 기록.
- 할 일 B (A 가 괜찮을 때): room5 를 기준선 대 `walls.seed` + `train.flat_seed` 로 학습(같은 Brush seed). `experiments/seethrough/measure.py` 로
  같은 검출 면에 대해 새 시점 비침 벽/바닥, VR <0.5, PSNR, SSIM, 반투명, 시간. 목표는 corridor12 의 19.4 → 3.1% 같은 감소.
- 결과: docs/RESULT_DETECT.md.
- 클라우드 수정 (12-17, A 결과 반영): (1) 단위 추정: 카메라 간격 추정(0.08 m/프레임)으로 잰 카메라 높이가 가정값의 1.6배 밖이면
  점 높이 범위(=2.8 m)·간격×1/4·×4 로도 재서 가장 맞는 것을 고르고 한 번 다듬는다(사진 폴더·제자리 회전 대비). 틀 기록에
  `unit_guess_from`, `cam_height_chunks` 추가. (2) `min_height_frac` 0.5 → 0.35 (corridor12 의 "too low spread" 11개).
- 할 일 A2 (GPU 불필요): 새 코드로 A 를 다시(corridor12, room5). 표는 A 와 같게 + 각 구간 planes.json/로그의 `frame.unit_guess_from`,
  `cam_height_model`, `cam_height_chunks`, `floor` 를 그대로 붙여 준다. room5 는 문 폭(보통 0.9 m)이나 아는 길이 하나를 모델에서 재서
  단위 0.309 m 가 맞는지 판정. 그리고 corridor12 를 `register.route_free_camera_height: 1.2` 로 한 번 더(벽 수·위치만).
  벽이 3개 넘게 맞으면 B 진행.

## PC 제안 (PC 가 추가)

### P1. sor 완화: flat_seed + sor_beta 2.0 (Fable, 12-17)
- 상태: 완료 (PC, 12-17 03:42) → PSNR 25.595 (규칙 25.80 불통과). sor 는 기본 끔으로 닫음
- 할 일: corridor12, seed 1. 판정: PSNR ≥ 25.80 이고 VR <0.5 벽 ≤ 9% 면 flat_seed 와 함께 기본 켬 후보, 아니면 sor 는 끔으로 닫는다.

### P2. 공짜 진단 (Fable, 12-17, GPU 불필요)
- 상태: 일부 완료 (PC, 12-17 04:20) — 이미지별 PSNR: sor 손실은 넓게 퍼짐(27.5% 가 −0.5 dB 넘게, 최악 10% 가 손실의 61%). 제거 점 위치와 fog-behind 표는 남음
- 할 일: sor 의 이미지별 PSNR 차이(어느 사진에서 잃는지), 제거된 5,654점의 위치(벽 평면·카메라 경로까지 거리). vr_seethrough 의 fog-behind %·offset_m·최악 평면을 결과 표에 추가.

### P3. prep.flat_seed 일반화 (Fable, 12-17, 클라우드 코드 작업 제안)
- 상태: 대기 (로드맵 Q3 와 함께)
- 할 일: thin·spacing 을 장면 스케일 상대값으로, 법선은 seed 8이웃 PCA 대신 walls 평면 법선을 직접. 도면 없는 방에서도 SfM 좌표에서 평면 검출(카메라 up + RANSAC). 고친 뒤 PC 가 room5 기준선 2회 + flat_seed 2회.

### P5. 모양 대조군: flat_seed 불투명도 0.9, thin = spacing (Fable, 12-17)
- 상태: 완료 (PC, 12-17 07:19, 평가 사진 버그 고친 뒤 재실행) → RESULT_PREP '모양 대조군'. VR <0.5 벽 12.51% (경계 12% 바로 위): 비침 감소 대부분은 둥근 seed 로도 남지만 PSNR −0.20·SSIM −.0064·반투명 +7%p → 납작 유지, 법선은 walls 평면 법선 직접 쓰기
- 판정: VR <0.5 벽 ≤ 12% 면 납작함·PCA 법선 불필요 → P3 일반화가 단순해짐. ≥ 20% 면 모양이 핵심 → walls 평면 법선 직접 사용. 사이면 seed 1 로 1회 더.

### P6. 0.97 seed 1 재현 (Fable, 12-17)
- 상태: 대기 (큐 6 에서 0.97 만 깨끗할 때만)
- 판정: VR <0.9 벽 ≤ 20.9%, PSNR ≥ 25.80, SSIM ≥ .8836 모두 만족하면 0.97 후보.

### P7. 공짜 진단 추가 (Fable, 12-17)
- 상태: 완료 (PC, 12-17 04:10) → RESULT_PREP '벽 seed 자리' 표. seed 불투명도↑ → 벽 3 cm 안 가우시안 수↓, 그중 <0.5 비율 64→71%↑ (덧칠 가설과 같은 방향)
- 할 일: 최종 PLY 에서 seed 38,021개 자리(평면 ±5 cm)에 남은 가우시안 수와 불투명도 분포를 0.6 / 0.9 / 0.97 로 비교(덧칠 가설 확인).

### P8. 저장소 검토 2회차: 성능 (Fable, 12-17 04:00, 읽기 전용)
시간은 거의 전부 COLMAP 에서 나간다. 복도 정합 3~4시간 중 2차 pose_prior_mapper 2~3시간, link 8시간 중 전체 BA 2회 4시간 35분·초기 정렬 3시간. 파이썬 단계는 각 30초 안팎.
- 상태: ★S 수정 완료 (PC, 12-17 04:10, 결과 불변): link 초기 정렬 마지막 라운드의 버려지는 삼각측량 생략(12-14 로그 기준 약 48분), near() 의 자세 계산을 사진마다가 아니라 한 번만, 등록 장수만 셀 때 points3D 안 읽음(`cm.read_images`). 테스트 703 통과(아래 test_cli 1개는 별건)
- 1 [M] (완료 (PC, 12-17 11:35) → docs/RESULT_SPEED.md: ratio 1.3 mapper 6,640 초 대 7,470 초(−11%, 둘 다 CPU 경합, 같은 설정 2회 차이 7%), 등록 1,049 대 1,050, 자세 중앙 3.5 mm 차이 → 기본값 안 바꿈. 이전: `register.mapper_args` 추가(ba58572, 기본 없음). C:/3DGS/exp_map 에서 복도 1 프레임 1,053장 사진 입력으로 base 대 ba_global_frames/points_ratio 1.3, --until register) 2차 mapper 가 COLMAP 기본값 — `stages/register.py:1019,221`. `register.mapper_args` 통과 옵션(기본 빈 목록) 추가 후 `--Mapper.ba_global_frames_ratio 1.3 --Mapper.ba_global_points_ratio 1.3`, `ba_global_max_refinements 2` 를 같은 db_verified 사본에서 pose_prior_mapper 만 다시 돌려 시간·등록 수·접힘·자세 차 비교. 기대 −40~60%(가설).
- 2 [S, 결과 바뀜] link 전체 BA 두 번 다 100회 상한까지(BA1 8,849초 0.704→0.695 px, BA2 7,543초 0.702→0.701 px, NO_CONVERGENCE) — `colmap/sfm_link.py:514-527`. `--BundleAdjustmentCeres.function_tolerance 1e-6` 또는 BA2 10회. link.keep_work 로 tri1 남기고 bundle_adjuster 만 비교.
- 4 [M] 초기 정렬 1라운드에서 judge_fit 통과하면 멈추기, 계속할 때 `--clear_points 0` — `sfm_link.py:600-640`. 기대 1~1.5시간.
- 5 [S 설정 실험] 특징 `max_image_size 2000`, `max_num_features 4096` (link 는 2000 px 로 잘 돎). 흰 벽 등록 수 감소 위험. → **완료 (PC, 12-18 07:00) → docs/RESULT_SPEED.md P8-5: 2000 px −18%(n=1)·점 −16%, 4096 은 점 −44%·재투영 1.04 → 기본값 안 바꿈(Fable). 발견: 같은 설정도 해가 두 갈래(무리 간 위치 차 범위의 7~9%) — 복도 루프 닫힘이 실행마다 갈림. 다음: 같은 설정 반복 3회 + 도면·체크포인트 같은 독립 기준, lookalike 짝 거르기.** 후속(12-18): 갈래 = 덩어리 하나가 복도 한 주기(4.4~4.6 m) 평행이동(experiments/period_shift). diagnose `paired_jumps` 보고 추가(5개 런 되돌림 2~9 cm). 남음: 실제 복구(Fable 권장: 경계 Sim3 + 가짜 짝 삭제 + point_triangulator + BA). 이전: 진행 (PC, 12-18 02:55): C:/3DGS/exp_map 복도 1 사진 1,053장(3791 px), 한 번에 하나씩 `img2000`(`--FeatureExtraction.max_image_size 2000`) → `feat4096`(`--SiftExtraction.max_num_features 4096`), `--until register`. 비교: base 8,258 초·1,050/1,053장(당시 CPU 경합).
- 6 [S/M] 후보 매칭 25~30분, 검증 짝 43,599 중 25,599 버림 → 이미 있는 `candidates: strata` 실측(SPEED.md TODO(PC)) 또는 시선 차 90° 넘는 후보 제외.
- 7 [S~M] 재방문 보정: 복도 2 8라운드 57분에 1.0→0.98 px 로 효과 없음 → BA function_tolerance, "중앙 1 px 이하·10 px 짝 3% 이하"면 건너뜀 — `register.py:1306-1317,1564`.
- 8 [M~L] 다음 구간 extract·register 를 앞 구간 train 과 겹치기 — `stages/base.py:164-170`. 먼저 mapper 중 CPU 사용률 측정.
- 10 [S, 결과 불변, 남음] `prep.py:198` apply_gain → cv2.LUT(34→2 ms), `prep.py:137,153-158` np.isin 일괄화, `stages/bounds_masks.py:17-26,139+` 순수 파이썬 PNG 쓰기 → cv2.imencode+스레드(2,149장 3분 37초, split_bounds_finetune 켰을 때만).

### P9. test_cli::test_init_with_inputs_and_run_needs_tools 가 도구 깔린 PC 에서 실패 (PC, 12-17 04:10)
- 상태: 완료 (클라우드, 12-17: no_machine_tools 적용)
- 내용: `run` 이 2(도구 없음)로 멈추길 기대하는데 이 PC 에서는 init 이 C:/tools 의 COLMAP·Brush 를 찾아 넣어 추출까지 가서 1 로 끝남. P4 ★2 와 같은 종류. tests/test_g_tools_detect.py 의 `no_machine_tools(monkeypatch)` 를 쓰면 된다.

### P10. walls.detect 고칠 곳 (Fable 검수, 12-17 06:00, RESULT_DETECT 'Fable 검수' 절) — 클라우드 코드 작업
- 상태: 1~4 완료 (클라우드, 12-17). A3 완료 (PC) → 복도 B 진행. 5~8 남음.
  - A3 후속 (클라우드, 12-17): 천장은 가장 높은 봉우리부터 면적 기준을 못 넘으면 그 아래 봉우리로 다시 찾는다(최대 4번; 1.68 의 3.84 m 7% 봉우리 문제). `cam_height_frame` 은 planes.json 의 `detect` 안에 있다(최상위 아님).
  - P12 원인 후보 (클라우드, 확인 안 됨): A3 의 1.4 결과에 y 13.77 · 13.86 · 13.87 처럼 10 cm 안의 평행 면이 여럿이다. 같은 벽에 seed 층이 두세 겹 생기면 앞쪽 층이 비침·반투명을 늘린다.
    v10 planes.json `detect.walls` 의 side·pos_m·b0/b1 를 보고 10~15 cm 안에서 겹치는 면 쌍이 있는지, 그 면들에 seed 가 몇 개인지 적어 주면 병합 규칙을 넣는다.
- A3 완료 (PC, 12-17 07:37) → RESULT_DETECT 'P10 실험 A3'. 복도 벽 7~9, 필수 벽 3개·천장 단위(1.79/6.67) 세 높이 일치, x 벽 30~60 cm 흔들림·1.68 의심 면·복도 1.68 천장 실패 → 부분 통과. room5 벽 1~2. 실험 B 진행 (PC, v10_detect_fs, 재측정 3개 뒤 자동 시작)
  - 1: `detect._ceiling` — 수평 맞춘 뒤 절대 높이 봉우리(1.2~4 × 카메라 높이 창, 가장 높은 것), ≥ 1.4 × 카메라 중앙 높이이고 바닥 0.25 m 칸의 30% 이상을 덮어야 채택, 못 하면 measure_floor 의 카메라 상대 봉우리를 같은 기준으로. `min_room_height` 삭제. report `ceiling.tried`.
  - 2: spread/top 의 z 통계 = 면 ±tol 띠 전체 점. H = 천장 높이, 없으면 벽 높이대 점 p95. `min_height_frac 0.3`, top ≥ max(0.5 H, top_cam × 카메라 중앙 높이).
    **top_cam 은 1.3 (Fable 안 1.15 아님)**: 천장을 못 찾은 합성 방에서 1.15 면 1.8 m 옷장이 벽이 됐다(test_clutter_only_invents_nothing). 천장을 찾으면 0.8 H 로 상한(2.0 m 천장 방 시험 통과). `min_top` 삭제.
  - 3: 바닥을 찾은 뒤 카메라 중앙 높이 = 가정값이 되게 틀을 다시 비율 조정(0.5~2 배 안). report `cam_height_frame` {median, p10, p90, rescale}. merge 쪽은 그대로.
  - 4: `walls.detect_opts: {이름: 값}` → DetectOpts (모르는 이름·음수는 설정 오류), 로그 "detect thresholds changed".
- 실험 A3 (CPU, 1분 × 8): corridor12·room5 × `route_free_camera_height` 1.21 / 1.4 / 1.68, 그리고 1.4 에서 `walls: {detect_opts: {top_cam: 1.15}}` 두 구간.
  표는 A2 와 같게 + `ceiling`(tried 포함), `cam_height_frame`, `height_m`. 통과 기준은 아래 'PC 실험 A' 그대로.
- 1 [S] 바닥·천장을 수평 맞춘 뒤 절대 z 히스토그램 봉우리로(`walls/detect.py:599-621`; `scale_cue._peak(z, 1.5, 5.6, False)` 로 두 구간 2.06 확인). 천장 수용은 `min_room_height 2.1` 대신 ≥ 1.4 × 카메라 중앙 높이 + 면적 ≥ 바닥의 30%.
- 2 [S] spread/top 판정 상대값(`detect.py:68-70,298-307,627`): z 통계는 법선 필터 점이 아니라 평면 ±tol 띠 전체(311 줄 `near` 와 같은 집합), 분모는 찾은 천장 → 없으면 벽 높이대 점 p95. 후보 기본값 `min_height_frac 0.3`, top ≥ max(0.5 H, 1.15 × 카메라 중앙 높이). 실측 벽 3 → 7.
- 3 [S] 카메라 높이를 중앙값으로(`colmap/scale_cue.py:117`, `colmap/auto_place.py:45-48`): `median(C z) − floor_z`, p10~p90 을 report 에. merge room_hint 도 같은 함수를 써서 detect 전용 함수로 먼저.
- 4 [S] 문턱 옵션 노출: `stages/walls.py:351` 이 detect_planes 에 opts 를 안 넘김 → `walls.detect_opts` dict → `DetectOpts`.
- 5 일부 완료 (클라우드, 12-17): 천장 높이 / 가정 카메라 높이가 1.45~2.4 밖이면 경고(planes.json `detect.warnings`, 로그). 상수의 카메라 높이 배수화는 안 함(틀이 이미 카메라 중앙 높이 = 가정값으로 맞춰져 있어 상수와 같은 비율로 움직임)
- 5 [M] 미터 상수(MAX_R, GRID, DOOR_SCAN, min_len, min_top, max_gap, front_max, snap_end, hole_min; `detect.py:50-52,66-79`)를 카메라 높이 배수로 + 천장/h 비(정상 1.6~2.1) 교차 검사 경고.
- 6 → 완료 (클라우드, 12-17): `_peaks(along=, gap=max_gap)` — 봉우리가 지우는 점을 그 봉우리 inlier 가 있는 구간(± max_gap)으로 한정. 합성 복도 남쪽 벽이 중간에서 15 cm 물러나면 예전엔 한쪽만(테스트 실패 확인), 지금 둘 다. 기존 detect 테스트(옷장·책상·U 복도·잡음) 그대로 통과. **PC 확인 필요(기본 경로 변경)**: corridor12·room5 walls 다시(`--rerun walls`) → 벽 수·`rejected`·비침이 늘거나 이상한 면이 생기는지. 나쁘면 되돌림
- 6 [M] NMS 가 검증 전에 점을 지움(`detect.py:233`) → 실패 후보는 자기 구간 inlier 만.
- 7 → 확인 (클라우드, 12-17): 재현 안 됨. 합성 U 복도 칸막이 6·10 cm 는 양면 모두 벽(`test_thin_partition_faces_not_seen_from_behind`, 회귀 테스트로 둠). 2·4 cm 는 후보조차 안 생김(법선 단계) — 판자 수준이라 보류.
- 7 [M] 얇은 칸막이: `near` 가 면 방향 구분 없이 ±tol 전부(`detect.py:311-318`) → 10 cm 이하 벽은 양면 모두 "seen from behind".
- 8 [L] 무늬 없는 방(room5): SfM 점 대신 기준선 학습 스플랫의 불투명 가우시안으로 검출하는 2패스, 또는 바닥·천장 경계에 맨해튼 선. 1~4 뒤에도 room5 가 2벽 이하면.
- PC 실험 A (수정 뒤, CPU 1분 × 6): corridor12·room5 에 `register.route_free_camera_height` 1.21 / 1.4 / 1.68 로 walls 만. 통과: 세 값에서 벽 집합 같음(±5 cm, 길이 합 ±10%), corridor12 에 y≈11.33(15 m+)·13.83(8 m+)·15.53, 천장 corridor12 ≈1.79·room5 ≈6.67 단위.
- PC 실험 B (A 통과 뒤, GPU 1회): corridor12 를 검출 면으로 walls.seed + flat_seed 학습, 비침은 final_v3 도면 면으로 측정. 벽 비침 ≤ 6% 이고 PSNR 손실 ≤ 0.1 dB 면 도면 없는 경로 채택 → room5 로.
- 사용자 실측 1개(대기): 복도 천장 높이나 문 높이. 천장 2.3 m 이상이면 final_v3 도면 좌표가 미터가 아니다(1 단위 ≥ 1.29 m).

- P16 후속 (Fable 12-17, 전환을 막지 않음): (a) 다른 건물·폰 사진 세트 A/B (공개 데이터셋 = 큐 9, 사용자 다운로드 허락 대기), (b) LichtFeld + 검출 시드(일반 점) 1회, (c) room3·room6 A/B **완료 (PC, 14:40)**: room3 PSNR +0.26·새 시점 벽 14.6 → 4.2, room6 PSNR −0.09·VR9 벽 72 → 34 — room3 통과, room6 seed 1 쌍 **완료 (PC, 15:05)**: PSNR −0.076 (seed 42 −0.086) = 실제 약 −0.08 dB 손해지만 규칙 안 → 통과, SSIM·비침은 두 번 모두 좋아짐. (g) Fable 원인 가르기: room6 기본값에서 `train.flat_seed: false` 한 줄만(시드 점은 그대로, 초기화만 Brush 기본) — **완료 (PC, 15:45)**: PSNR 30.531 = 무시드(30.534) → 손해는 flat 초기화 탓, 시드 점 탓 아님. 대신 VR9 벽 54% (flat 34%). 기본값 유지(VR 비침 20%p 가 0.08 dB 보다 큼), 불투명도 0.3 시험 **완료 (PC, 16:05, v20)**: PSNR −0.063 (절반만 회복), VR9 벽 48% (0.6: 34%, 끔: 54%) → 중간값에 좋은 자리 없음, 0.6 유지. PSNR 이 30.53 근처로 돌아오면 '납작·불투명 초기화' 대가, 30.45 에 머물면 시드 점 자체(시드 22,968 중 약 2.2만이 바닥·천장, SfM 점 18.6만인 바닥에 중복) → 다음 수는 SfM 점이 이미 촘촘한 칸에 시드 빼기(`seed.skip_near_existing` 이 설정에 안 연결됨, `stages/walls.py` 439행). → **완료 (PC, 12-17 19:43, v21)**: `walls.seed_skip_near` 0.04 m 로 시드 22,968 → 14,204 에도 PSNR 30.424(무시드 30.534 로 안 돌아옴), VR 은 기본값과 같음 → 시드 중복 가설은 지지되지 않음. 설정은 기본 0 으로 남김. Fable: 바꾼 시드 설정이 옛 data_seed 로 조용히 재사용되던 구멍 → 고침(walls 가 seed 기록의 spacing·skip_near 와 다르면 다시 돎, seed_usable 거부) + 값 검증. v22 **완료 (PC, 20:00)**: PSNR 30.453(≤ 30.47) VR9 벽 59.5 → 납작·불투명 탓 아님, init.ply 다시 쓰기 쪽 → v23 대조군 **완료 (PC, 20:17)**: 30.489 = 정확히 중간(v19 −0.042, 기본값 +0.041, 둘 다 잡음 안) → seed 1 반복 **완료 (PC, 20:49)**: v19_s1 30.459, v23_s1 30.328 → 두 seed 평균 v23 − v19 = −0.086 → room6 손해는 prep 의 init.ply 다시 쓰기(SfM 점 Brush 흉내) 탓, 납작 시드는 +0.03 회복. Fable 검수: 미확정(init.ply 경로는 난수 흐름이 달라 seed 짝 아님, 런 sd 0.05~0.11), Brush 소스와 prep 공식 같음 → v25·v19_s2·v23_s2 **완료 (PC, 21:31)**: v25 30.388, v19 세 seed 평균 30.450(sd 0.086), v23 30.432(sd 0.090) → init.ply 경로·납작 시드 무죄, 앞 결론 철회. room6 런 sd ≈ 0.09 → 무시드 seed 2 **완료 (PC, 21:43)**: 30.306 → 무시드 세 seed 평균 30.451 = 기본값 30.442 → **room6 손해는 잡음, 기본값 PSNR 대가 없음**, VR 비침 이득만 남음. room6 조사 종료. v25 판정: ≥ 30.50 → 손해는 prep 이 쓴 값·난수 흐름, ≤ 30.45 → PLY 경로 자체이거나 잡음. v23 계획(v19 + 일반 점처럼 만든 init.ply; ≈ 30.45 면 init.ply 경로가 room6 손해, ≈ 30.53 이면 시드 점을 init.ply 에 넣는 방식 문제). 이전 계획: `flat_seed_thin: 0.08` + `flat_seed_opacity: 0.18` (시드만 Brush 기본처럼 둥글고 옅게, init.ply 경로는 그대로). 판정: PSNR ≥ 30.50 → 납작·불투명 탓 확정, 맞바꿈 받아들이고 room6 종료; ≤ 30.47 → init.ply 다시 쓰기 자체가 손해(SfM 점 복제 버그 조사); 사이 → seed 1. 문서 문구: '가장 큰 방에서 PSNR 약 −0.08 dB(seed 2회 같은 방향)', '화질 대가 없음' 이라고 쓰지 말 것. (f) Fable 다음 실험: **이 건물이 아닌 곳을 폰으로 찍은 영상 1개**를 기본값 그대로 무시드와 A/B 로 처음부터 끝까지(스케일 가정·검출 문턱·불투명도 0.6 이 모두 이 건물·Osmo 데이터에서 골라짐) — 사용자 촬영 필요, (d) SuperSplat 눈 확인(지금은 CPU 지도로 대체), (e) 판정 규칙 수정: 새 시점 ≤ 무시드 + seed 잡음 폭, 평행 면 규칙은 같은 법선만.
- **완료 (클라우드, 12-17)**: 선택지에 "off" 가 있는 모든 문자열 설정(_ENUMS)이 맨 `off`(false)를 "off" 로 받음 — `merge.layout_to_plan: off` 가 설정 오류 나던 것 재현·수정. "off" 없는 선택지(matcher 등)는 여전히 거부. 원래: [견고성·S, 클라우드] YAML 이 `off`/`on`/`no`/`yes` 를 불리언으로 읽는다: 문자열 선택지를 받는 다른 설정(`gpu_profile`, `merge.far_action` 등)도 같은지 확인해 `walls.detect` 처럼 받아 주기 (`config.py:945`).

### P32. `indoorgs get-tools` 실제 다운로드 확인 (클라우드, 12-18, ROADMAP R4)
- 상태: **PC 확인 부탁** (작음, GPU 불필요, 인터넷 약 575 MB).
- **클라우드 확인 (12-20)**: 실제 내려받기. Windows zip 두 개: 크기·SHA256 이 TOOLS_PIN 과 그대로 같음(COLMAP 414,666,626 B `e9c5cbd8…`, 압축 뿌리에 `COLMAP.bat`; Brush 158,791,348 B `b68e3e9c…`, `brush_app.exe`). Linux 에서 `get-tools` 끝까지: Brush tar.xz SHA256 ok → 풂 → `brush_app --version` = brush-cli 0.3.0 → `init --search` 가 찾고 `check` 가 version ok, 두 번째 실행은 'already exists (kept)'. 고친 것: Linux 에서 COLMAP 못 찾으면 init 이 get-tools 를 권하던 것 → 직접 빌드 안내로. **PC 에 남은 것**: Windows 에서 풀린 경로로 `check` 의 COLMAP 버전 ok 만.
- 965ba73: TOOLS_PIN 의 COLMAP 4.2.1·Brush 0.3.0 zip 을 받아 SHA256 확인 뒤 풂. 클라우드는 가짜 다운로드로만 시험함.
- 할 일: 새 빈 폴더로 `indoorgs get-tools --dest D:\tmp\tools_test` (C:\tools 는 건드리지 않게). 확인할 것: (1) 두 zip 의 SHA256 ok 줄, (2) 출력 경로가 `colmap-4.2.1\...\COLMAP.bat`·`brush-0.3.0\...\brush_app.exe`, (3) 그 경로로 `indoorgs check` 가 버전 ok, (4) 한 번 더 실행하면 "already exists (kept)" 만 나오고 다시 받지 않음. 끝나면 D:\tmp\tools_test 는 지워도 됨(이 확인용으로 새로 만든 것).

### P40. 저장소 검토 21회차: 이름 바꾼 공개본을 처음 쓰는 사람처럼 (클라우드 Fable 서브에이전트, 12-20, 읽기 전용, mid 4·low 6)
- 잘 된 것: 공개본 pytest 1040 통과, CLI·init·check·GUI 가 floorsplat 이름, 옛 이름 파일·환경 변수 대체 동작.
- 고침 (클라우드, 12-20): QUICKSTART·TECH_REPORT 의 "indoorgs 브랜치" 문장, "IndoorGS (CVPR" 인용도 그대로 둠, "an FloorSplat" → "a", 한국어 조사(는→은·로→으로 등, 뒤에 글자가 붙으면 안 바꿈), `--name` 검사, 심볼릭 링크 건너뜀·이름 덮어쓰기 거부, `INDOORGS_TOOLS` 를 Windows bat 만이 아니라 init 이 어디서나 읽음(옛 이름 대체 포함), legacy.py 의 내부 문서 언급 뺌. 팀원 표기: 코드 주석은 "team member", README 에 Team(@5undura·@sungjae127·@wwoo7). README 첫 화면 새로(배너·배지·소개·표·mermaid 흐름도).
- **PC 할 일**: GUI 스크린샷 3장(`docs/img/gui_*.png`)에 옛 이름 "IndoorGS" 가 찍혀 있음 → 공개본(FloorSplat)으로 다시 찍기(합성 도면 "hall", 영어 UI 가 있으면 영어로).
- 안 고침: localStorage 배경 설정 키 바뀜(사용자 한 명 설정 초기화뿐), UTF-16 문서(없음), "Indoorgs" 같은 다른 대소문자(없음, 남으면 보고됨).

### P39. 저장소 검토 20회차: Caspar 재개·이름 바꾸기 목록 (709bafe, 3a8eeeb) (클라우드 Fable 서브에이전트, 12-20, 읽기 전용, high 1·mid 2·low 3, high 는 fake_colmap 으로 3가지 재현)
- 고침 (클라우드, 12-20): (high) 거절된 Caspar 결과가 `full/ba2` 에 남고, 그 뒤 Ceres 가 실패·취소되면 다음 실행이 BA 없이 그것을 씀 → Caspar 는 `<단계>_caspar` 에 쓰고 검사 통과한 것만 ba2 로 옮김; (mid) 재투영 오차가 그대로인 결과(조용히 건너뜀)도 받던 것 → 자세가 하나도 안 바뀌면 거절; (mid) 입력 오차를 못 읽으면 아무 결과나 받던 것 → 둘 다 읽혀야 받음, 아니면 Ceres. `analyzer_reproj` 는 실패·취소·nan·inf 를 None/취소로, `1e-05` 도 읽음; (low) 재개하면 "이후 Ceres" 를 잊던 것 → `full/ba_progress.json`; (low) ARM 기계에서 init 이 get-tools 를 권하던 것 → x86-64 일 때만. 회귀 테스트 6개(옛 코드에서 5개 실패 확인).
- **이름 바꾸기 목록 (FloorSplat, R1)**: 내보낸 파일 안에 `indoorgs` 1,039·`IndoorGS` 114·`INDOORGS` 33 곳. 권고: 이 저장소는 `indoorgs` 로 두고 **export_public.py 안에서 기계적으로 바꿈**(검토자 시험: 169 파일, 공개본 pytest 1026 통과·3 실패 = .bat 의 CRLF 를 텍스트 쓰기로 잃은 시험 코드 탓 → 바이트로 바꿔야). 바꾸면 안 되는 것: "IndoorGS, CVPR 2025" 인용(trainers/prep.py, CHANGELOG). 공개 전 이 저장소에 넣을 호환: 옛 `indoorgs_poses.json`·`indoorgs_depth.npz` 를 읽기(LingBot 몇 시간 재실행 방지), `~/.indoorgs` 대체 경로, `INDOORGS_VRAM_GB`·`INDOORGS_TOOLS`·`INDOORGS_HOME` 대체 이름. 쿠키·헤더·localStorage·import 이름은 호환 필요 없음(공개한 적 없음). 이 옛 이름 글자는 기계 치환에 안 걸리게 써야 함.
  - **호환 넣음 (클라우드, 12-20)**: `src/indoorgs/legacy.py` (옛 이름 글자는 `"indoor" + "gs"` 로 쪼개 씀). LingBot 완료 표시·깊이 파일은 새 이름이 없으면 옛 이름을 읽음(쓰기는 늘 새 이름), `~/.indoorgs` 는 새 폴더가 없을 때만, `*_VRAM_GB`·`*_HOME` 은 새 이름 먼저. 바꾸기 전에는 두 이름이 같아 동작 그대로. export_public.py 이름 바꾸기 넣음 (12-20, `--name floorsplat` 기본): 바이트로 바꿔 .bat CRLF 유지, "IndoorGS, CVPR" 인용 제외, 파일·폴더 이름도(`src/floorsplat`, `windows/FloorSplat.bat`), 남은 이름 줄 수 출력. 시험: 171 파일 바뀜·남은 0, **바꾼 공개본 pytest 1040 통과·8 건너뜀**(실패 0). `windows/new_project.bat` 의 `INDOORGS_TOOLS` 는 대체 안 함(새 이름으로 다시 설정).

### P38. 저장소 검토 19회차: Caspar·NOTICE (365f74f, 7cea795 등) (클라우드 Fable 서브에이전트, 12-19, 읽기 전용, COLMAP 4.2.1 소스로 확인, mid 1·low 6)
- 확인된 것: `--BundleAdjustment.backend CASPAR` 이름·값(대문자) 맞음, Caspar 없는 빌드는 옵션을 받고 LOG(FATAL_THROW) → 0 아닌 종료 → 폴백 걸림(출력 폴더는 비어 있어 재시도 문제 없음), 내부값 고정 조합 허용, NOTICE 사실 모두 원본과 일치.
- 고침 (클라우드, 12-19, 7건 모두): (mid) Caspar 는 PINHOLE·SIMPLE_RADIAL 만 최적화하고 나머지(가져온 SIMPLE_PINHOLE 구간 등)는 **exit 0 으로 조용히 건너뜀** → 카메라 모델을 먼저 보고 아니면 Ceres; Caspar 가 exit 0 으로 끝나도 재투영 오차가 5% 넘게 나빠지면 Ceres 로 다시; 재개해도 `ba_backend` 기록 유지(full/ba_backend.json); 취소는 실패가 아니라 취소로(잘못된 "Ceres 로 다시" 로그 없앰); `create_app` docstring 살림; 설정 설명에 "바꿔도 다시 안 돎, `--rerun link`"; NOTICE 문구(상표 문장, opencv 패키징 MIT·LICENSE-3RD-PARTY).
- PC 확인 (P37 에 더함): Windows 에서 Caspar 없는 빌드가 abort 할 때 종료 코드와 오류 창(WER)이 뜨는지.

### P37. link 를 GPU BA(Caspar)로 — PC 확인 요청 (클라우드, 12-19, 코드 들어감, 기본 끔)
- 배경: link 8시간의 대부분이 CPU bundle_adjuster. COLMAP 4.1+ 에 GPU BA 백엔드 **Caspar** (`--BundleAdjustment.backend CASPAR`)가 들어왔고 공식 문서는 Ceres CUDA 보다 10~100배 빠르다고 함. 제한(PINHOLE·SIMPLE_RADIAL 만, 위치 제약 없음, refine_focal = refine_extra)이 link 의 BA(왜곡 편 PINHOLE, 내부값 고정)와 정확히 맞음.
- 문제: **공식 4.2.1 Windows zip 은 CASPAR_ENABLED 꺼진 빌드**(build-windows.yml 에 옵션 없음, CMake 기본 OFF). 받을 수 있는 곳: 제3자 빌드 lyehe/build_gpu_colmap (Windows CUDA+Caspar zip, SHA256SUMS 있음) 또는 vcpkg `colmap[cuda,caspar]` 직접 빌드. 둘 다 **사용자 허락 필요**(시스템 소프트웨어·비공식 바이너리).
- 코드: `link.ba_backend: caspar` (기본 ceres). CASPAR 로 실패하면 그 단계를 Ceres 로 다시, 이후 Ceres 만. link.json `ba_backend` 에 실제 쓴 것. 결과 설정이 아니라서 바꿔도 끝난 link 를 다시 돌리지 않음.
- **사용자 허락 받음 (12-19)**: 제3자 빌드 lyehe/build_gpu_colmap 사용 가능. 받은 zip 은 SHA256SUMS 로 확인하고, 기존 COLMAP 은 덮지 말고 별도 폴더에 풀어 `tools.colmap` 대신 그 경로로만 씀(실험 프로젝트 설정에서만).
- PC 할 일: (1) Caspar 빌드에서 `colmap bundle_adjuster -h` 에 `--BundleAdjustment.backend` 있는지, (2) 5차 link 의 full BA 만 같은 입력으로 Ceres vs Caspar: 시간, model_analyzer 재투영 오차, 구간 배치 차이(m·도), f32 정밀도라 차이가 cm 이하인지.

### P36. 저장소 검토 18회차: three.js·합성 layout·NOTICE·번역 (2c0bbf6, a8331d3, 1f885db, d88621b) (클라우드 Fable 서브에이전트, 12-19, 읽기 전용, low 8건)
- 판정: high/mid 없음. three.js 는 npm 원본과 바이트 동일, import map·export·wheel 정상.
- 고침 (클라우드, 12-19, 8건 모두): `synthetic_v4` 가 너무 쉬움(기울기·y 이동·반올림 없음) → 작은 x 기울기, y 이동, 행렬 6자리·scale 5자리 반올림; `up_axis` 두 문구를 따로 검사; docstring "+y"; NOTICE·README 에 LingBot-Map **2.0** CC BY-NC 4.0, LichtFeld GPL-3.0, COLMAP 바이너리의 묶음 라이브러리 구절; shim "결과는 같아야 함" 뜻 살림; `.gitattributes` 로 vendor 파일 CRLF 변환 막고 테스트에 sha256 고정; GUI 가 `.js` 를 text/javascript 로 등록(일부 Windows 레지스트리가 text/plain → 모듈 스크립트 거부, 재현은 못 함).
- 남은 것: export 의 "teammate" 5줄(P22-3, 사용자 결정).

### P35. 저장소 검토 17회차: 공개본 준비 상태 (클라우드 Fable 서브에이전트, 12-19, export_public 결과물을 처음 쓰는 사람처럼, 공개본에서 pytest 1006 통과/23 건너뜀)
- 판정: 코드 경로는 멀쩡, 문서·흔적 때문에 "아직". 라이선스는 일관됨.
- 고침 (클라우드, 12-19): QUICKSTART 닫는 ``` 뒤 문장 때문에 5절부터 끝까지 코드 블록으로 보이던 것, 설치 순서(get-tools 가 설치 전에 나옴) → 1 IndoorGS 설치, 2 get-tools; README 빠른 시작·install.bat 끝 안내·init "not found" 에 get-tools; Linux 는 experimental 로 표시; install.bat 이 상위 폴더 .venv 를 쓰는 조건을 "그 안에 indoorgs.exe 가 있을 때"로 좁힘(새 clone 옆 남의 venv 에 설치하던 위험); 만든 project.yaml 머리말 CONTRACT_EN.md; TROUBLESHOOTING `pip install -e .`; SETTINGS 에 FABLE_QUEUE 문구; "default since 12-17"; README 테스트 수; CONTRACT_EN 첫 문단; CONTRACT.md 깨진 링크.
- 남은 것 (클라우드, 다음 주기): (a) ~~한국어 USAGE.md·TECH_REPORT.md 가 공개본에 없는 파일을 가리킴~~ → 완료 (12-19): 링크가 아니라 근거 표시라 두 문서 머리에 '개발 저장소 기록, 공개본엔 없음' 한 줄. 덤: USAGE.md·USAGE_EN.md 설치 절에 `get-tools` 가 빠져 있었음 → 추가, (b) ~~코드 주석이 내보내지 않는 파일 언급~~ → 완료 (12-19): src 43곳은 근거 표시라 그대로 두고 CONTRIBUTING 에 '개발 저장소 기록, 공개 안 됨' 한 줄; CLAUDE.md·Fable 언급 3곳만 고침, (c) `lingbot.py:242` 가 `<drive>/3DGS/lingbot` 를 찾음("시험 PC 와 같게"), (d) ~~experiments 스크립트 import 실패·한국어 --help~~ → 완료 (12-19): 공개본 `experiments/README.md`(연구 스크립트, 지원 안 함, 한국어 많음, seethrough/run.py 는 wall_ab·mini3dgs 필요). 다시 재 보니 depth_synth 는 이제 됨, run.py 만 실패; room_place 6개는 --help 대신 위치 인자를 받아 오류로 끝남(동작엔 문제 없음), (e) ~~`_vendor/flashinfer_shim` 한국어 오류 문구, pyproject 주석, examples/demo 한국어~~ → 완료 (12-19): 영어로, (f) ~~test_y_import_layout 15개가 공개본에선 layout_v4.json 이 없어 전부 건너뜀~~ → 완료 (12-19): `synth.synthetic_v4()` 가 지어낸 배치(같은 형식)를 만들고, 실제 파일은 안 읽음, (g) ~~GUI 가 three.js 를 jsdelivr CDN 에서 받음~~ → 완료 (12-19): three.js 0.160.0 을 npm 원본(sha512 확인) 그대로 `gui/static/vendor/three` 에 싣고 NOTICE·licenses 에 MIT, (c) 는 주석만 일반화(찾는 위치는 그대로), (h) ~~learned_reloc.py 의 romatch 라이선스 표기~~ → 완료 (12-19): RoMa 코드 MIT·DINOv2 Apache-2.0 (RoMa README 'License' 확인), NOTICE 에 '포함 안 된 선택 도구' 절(COLMAP·Brush·LichtFeld·LingBot·RoMa) + 스크립트 docstring.
- **사용자 결정**: "teammate/팀원" 12곳(P22-3), ~~splat-repair 라이선스 출처~~ → 완료 (12-19): 원본 LICENSE·README 로 Apache-2.0 확인, 가져온 커밋 cef0d2c(11-26) 고정, 원본 NOTICE 문구 옮김, pip 의존 패키지 라이선스(opencv 의 FFmpeg LGPL 포함) NOTICE 에, ~~공개 저장소 이름(R1)~~ → **FloorSplat** (12-19, 사용자; InteriorGS 는 쓰는 데이터셋 이름과 같아서, BuildingGS 는 외관 재구성으로 읽혀서 뺌), 공개 저장소 주소(R6). 팀원 표기는 GitHub ID 만 (실명 안 씀, ID 받으면 바꿈).

### P34. 저장소 검토 16회차: status `done*`·사진 폴더 경고 (bc7236d, 55bb161) (클라우드 Fable 서브에이전트, 12-18, 읽기 전용, 6건, 5건 재현)
- 상태: **완료 (클라우드, 12-18)**. 심각한 것 없음. 고친 것: (1) `--rerun` 안내가 구간마다 여러 줄(뒤 단계를 또 돌림)·공백 경로 따옴표 없음·`--section` 뒤 건물 단계 안 돎 → 구간당 가장 앞 단계 1줄, 따옴표, "그 뒤 indoorgs run 으로 건물 다시" 안내. (2) 영상 파일 이름만 바꿔도 extract done* → done.json 에 크기·시각 기록, 같으면 같은 입력, 문구 "영상이 바뀐 경우에만". (3) 하위 폴더가 따로 구간이면 경고 → 다른 구간 폴더 제외. (4) RAW+JPG 짝에 "변환하라" → 같은 이름 JPG 있으면 안 셈, iPhone 안내는 HEIC 일 때만. (5) macOS `._` 파일 → 숨김 파일 무시(list_photos 도). (6) GUI 단계 표에 `Done*`·이유 툴팁. 사소: check 가 HEIC 만 있는 폴더 이름 댐, AVIF·BMP 추가.

### P33. 저장소 검토 15회차: `get-tools` (965ba73) (클라우드 Fable 서브에이전트, 12-18, 읽기 전용, 9건, 8건 재현)
- 상태: **완료 (클라우드, 12-18)**, tests/test_get_tools.py 에 11개 추가. 보안 문제(zip-slip·tar 링크) 없음, 실패 복구 쪽 문제였음.
- 고친 것: (1) 끊긴 풀기가 C:/tools 안 `.unpacking` 에 반쪽 colmap.exe 를 남겨 init 이 그걸 고름 → `_downloads` 안에서 풀고 tool 검색이 `_downloads` 를 건너뜀, 실패하면 지움(우리 중간 산출물). (2) 연결이 끊겨 짧게 받으면 "변조" 로 알리고 415 MB `_bad_` 파일이 쌓임 → Content-Length 와 비교해 "cut off, 다시 실행". (3) 깨진 압축·풀기 OSError 가 "unexpected error" 로 → GetToolsError, Windows 이름 바꾸기 PermissionError 는 2초씩 5번 재시도. (4) get-tools 는 COLMAP.bat, init 은 수정 시각 탓에 bin/colmap.exe → find_tools 가 같은 설치(bin 은 부모로) 안에서는 TOOL_FILES 순서. (5) IncompleteRead·Ctrl-C 에 .part 남음 → 지움. (6) 거부한 압축이 빈 `.unpacking` 을 남김 → 검사 먼저. (7) Linux `--only colmap` 이 빌드 안내 없이 "no release" → 안내 먼저. (8) 빈 도구 폴더를 조용히 "kept" → 오류. (9) 기본 폴더 %SystemDrive%/tools, x86-64 아닌 기계 거부.

### P31. 저장소 검토 14회차: `register.period_repair` (3716f1b) (클라우드 Fable 서브에이전트, 12-18, 읽기 전용, 9건, 6건 재현)
- 상태: **PC 할 일** (PC 가 만든 코드라 클라우드는 6 의 revisit.py 쪽만 고침: `revisit.ro_uri`). 재현 스크립트는 클라우드 scratchpad 에만 있음 — 아래 설명으로 충분하게 적음.
- 1 [높음] 수용 문이 옳은 모델을 틀리게 옮겨도 통과. 합성: 사진 폴더에서 실제로 4.6 m 앞에 가서 30장 찍고 돌아옴(올바른 모델) → find_paired_jumps 가 왕복 점프를 밀린 덩어리로 봄 → 옮기면 두 층을 잇던 정상 트랙이 끊겨 점 4,594 → 6,021, 걸친 점 2,432 → 7, 재투영 0.364 → 0.361 → 적용(30장이 실제보다 4.6 m 어긋남). 관측 수는 181,863 → 164,412 (−10%). 옮기기 전 걸친 점 비율 53% (실측 런 0.6~1.8%). 제안: (a) 옮기기 전 걸친 점 비율 상한(수 %), (b) 총 관측 수가 줄면 거부, (c) 점 증가를 "같은 DB 로 원래 자세 재삼각측량" 대조군과 비교(재삼각측량만으로 실측 +7%), (d) 헛양성 대조 테스트. RESULTS.md 의 '헛양성 대조군' 미해결 항목과 같은 문제.
- 2 [중간] `period_repair: true` 로 바꿔도 register 가 "이미 끝남", stale 경고도 없음(`stale_settings` 가 이 키를 안 봄). diagnose 안내대로 `--rerun register` 하면 db.db·sparse 가 `_prev_` 로 가서 특징·매칭·mapper 를 처음부터(수 시간), mapper 가 비결정적이라 경고 난 그 모델은 못 고침. 제안: 설정만 바뀐 경우 data/ 만 옮기고 mapper.done 다음부터 이어 가는 길(realign 방식) + 안내 문구.
- 3 [중간] `register.py:1673` 이 `db_verified.db` 있으면 그것, 없으면 `db.db` → external/self/anchored 는 거르기 전 db.db, refine 적용 뒤엔 db_refine.db 가 아니라 db_verified.db, plain 모드엔 예전 pair_verify 실행이 남긴 db_verified.db(프레임 바뀌면 image_id 어긋남). 6경우 중 5경우 불일치. 제안: `self._model_db(p, info)`.
- 4 [중간] `period_repair.py:80-81` 가 이전 `sparse_period_fix` 를 rmtree, `prev_targets` 에 없음 → 재실행·`--rerun` 이면 `data_prev_*`·`register_prev_*.json` 이 가리키던 모델이 사라짐 (삭제 금지 규칙). 제안: `move_aside(work, "prev")` + prev_targets 에 추가.
- 5 [중간] "가장 많은 상태가 옳다": 밀린 덩어리가 과반이면 옳은 쪽을 옮김 → 도면·prior 좌표 모델에서 전체가 한 주기 어긋난 채 walls/merge 로 (합성 90장 중 55장 밀림 → 복구 뒤 90장 모두 4.6 m 어긋남). 제안: prior 가 있으면 층마다 prior 잔차로 옳은 층 선택, 없거나 애매하면 과반 덩어리일 때 거부.
- 6 [낮음] `period_repair.py:86` `file:{path}?mode=ro` — 경로에 `#` 면 URI 가 잘려 폴더 밖에 빈 파일을 만들고 빈 DB 로 삼각측량, `%25` 는 못 엶. revisit.py 의 같은 줄은 클라우드가 고침(`revisit.ro_uri`, 12-18) → period_repair 도 `from .revisit import ro_uri` 로.
- 7 [낮음] `register.py:932-933, 978` 적용 뒤 `registered.images`·결과 메시지가 복구 전 n (unsure 사진은 모델에서 빠짐 → `after["images"]`).
- 8 [낮음] 20장 이상 덩어리가 하나라도 있으면 20장 미만 덩어리(원래 teleport/excursion 으로 보던 것)까지 전부 옮김. unsure 사진은 수 제한 없이 버림, "images lost" 검사는 point_triangulator 가 사진을 안 빼서 늘 통과. 제안: unsure 상한(예 3%), 짧은 덩어리는 제자리/unsure.
- 9 [낮음] 켜져 있고 거부·실패했어도 diagnose 가 "register.period_repair true moves it back" 을 반복 → `reg["period_repair"]["reason"]` 을 보여 주기. import 모드에선 설정이 조용히 무시됨.
- 빠진 테스트: 헛양성 대조군, 모드별 DB, stale_settings, 재실행 시 이전 결과 보존, 과반 덩어리, `#`·`%` 경로, unsure 가 있을 때 registered 수. 문제없던 것: 프레임 이름(extract 가 늘 f_), 10장 미만·빈 모델 거부, 다중 카메라, 한글 경로.

### P30. 저장소 검토 13회차: 학습 뒤 단계 (클라우드 Fable 서브에이전트, 12-18, 읽기 전용, 12건, 8건 재현)
- 상태: 12건 모두 손봄 (클라우드, 12-18, tests/test_z_review13.py 13개). 10 은 경고만(4·6 GB 프로필은 실측 없음, joint 가 찾은 GPU 를 쓰는 건 옛 8gb 설정 프로젝트 보호용 설계라 유지). 5 는 결과 파일에 설정 기록이 있을 때만(옛 결과는 경고 없음).
- 고친 내용: 1 diagnose.json·stats.json `input_model`(images.bin sha1), 다르면 다시(학습은 새 번호 폴더). 2 `backdrop.ceiling_height`: 카메라 높이 4배 위 점이 5% 이상이면 10배까지. 3 `final_ply()` joint 적용+merged 보다 새 것만, Joint `invalidate_when_skipped`. 4 `source_ply` 프로젝트 기준 상대경로(옛 절대경로도 끝부분 일치면 같음). 5 `settings` 기록: train·link·joint 는 경고(프로젝트 단계도), fill 은 다시. 6 `train.override_args` (`--x v`·`--x=v` 둘 다, joint 도). 7 2구간 이상에서 이름 `__`·끝 `_` 거부, init 이 `_` 합침. 8 check 가 joint 용 Brush 확인, link 실패면 joint 건너뜀. 9 report 에 '최종 결과·QA' 블록, 실패한 실행 뒤에도 report 다시. 10 check 가 8 GB 미만 경고. 11 plyio 읽기를 결과 배열에 바로(최대 메모리 ≈1배), 헤더 비 ASCII → '?', 실패 시 .tmp 지움. 12 bounds_ft 를 rmtree 대신 `_prev_`.
- **PC 할 일 (작음)**: 아무 구간에서 `indoorgs run --rerun register` 를 extract 직후 취소 → 다시 `indoorgs run --until train` 이 diagnose·train 을 다시 하는지(로그 'older registration', 새 train 폴더), data_clean/images 정션이 새로 잘 생기는지. (Windows CI 러너에서는 테스트용 가짜 폴더 정션이 실패해 테스트는 diagnose 를 가짜로 바꿈.)
- 1 [높음] `--rerun register` 가 중간에 끊기면 다음 실행에서 diagnose·train 이 "이미 끝남" → 옛 좌표의 splat.ply 가 새 정합과 섞임. 고칠 것: diagnose.json·stats.json 에 입력 모델 식별값, 다르면 not done.
- 2 [높음] fill: 천장이 카메라 높이 4배보다 높으면 천장 배경막이 허공(예: 5.6 m)에 불투명 판으로 생김. 고칠 것: 위쪽 자르기 대신 점이 받쳐주면 그 높이, 자르기에 걸리면 천장막 생략.
- 3 [중간] 꺼진 joint 의 옛 joint/building.ply 가 계속 "최종 PLY". 고칠 것: joint 가 적용되고 merged 보다 새 것일 때만.
- 4 [중간] 프로젝트 폴더를 옮기면 source_ply 절대경로가 달라 merge·link·joint 재실행. 고칠 것: 프로젝트 기준 상대경로.
- 5 [중간] train·fill·link·joint 설정을 바꿔도 "이미 끝남"(경고 없음). 고칠 것: 설정 지문 기록, train·joint 는 경고, fill 은 다시 실행.
- 6 [중간] `train.extra_args` 가 Brush 기본값(`--x v` 꼴)을 못 덮음(두 번 들어감). 고칠 것: 같은 옵션의 기본값과 값 빼기.
- 7 [중간] 구간 이름에 `__` 가 있으면 link·joint 가 터짐(init 이 `hall_ 1.mp4` → `hall__1`). 고칠 것: config 에서 거부, init 에서 `_` 합치기.
- 8 [중간] joint 는 항상 Brush 가 필요한데 미리 검사 안 함(lichtfeld 사용자는 몇 시간 뒤 실패). link 실패 뒤에도 joint 학습.
- 9 [중간-낮음] report.html 에 qa·link·joint 결과 없음, 구간 실패 뒤엔 다시 안 만듦.
- 10 [낮음] 8 GB 미만 GPU 프로필 없음, joint 가 명시한 작은 프로필 무시.
- 11 [낮음] plyio 읽기 최대 메모리 ≈ 파일의 3배, 헤더 주석에 비 ASCII 가 있으면 쓰기 실패하고 .tmp 남음.
- 12 [낮음] merge.split_bounds_finetune 가 이전 결과를 rmtree(옮겨두기 규칙 위반).

### P29. 한 주기 밀린 덩어리 기준 없이 되돌리기 (클라우드, 12-18, period_shift 후속)
- `src/indoorgs/colmap/period_shift.py` `find_shift(C, R)`: 촬영 순서 카메라 중심에서 점프(중앙 보폭 20배)를 찾고, 걷는 보폭을 뺀 점프 벡터 중 가장 많이 맞는 ±v 로 묶음. 점프마다 +1/−1 을 누적해(위상 펼치기처럼) 사진마다 "몇 주기 밀렸나" 를 매기고, 가장 많은 사진의 값을 기준으로 나머지를 level × v 만큼 되돌림. 경계에서 오가는 사진도 같은 방식으로 풀림. 시선이 20° 넘게 바뀌는 점프·±v 아닌 점프·한 방향뿐인 점프(접힘·끊김)는 손대지 않음(found false). 합성 궤적 테스트 5개(`tests/test_period_shift.py`). 아직 파이프라인엔 안 넣음(점 다시 삼각측량 필요).
- **PC 할 일**: `python experiments/period_shift/p85_fix.py base ratio13 base2 img2000 feat4096` → 런마다 found·shift(m)·최종 모델 대비 중앙/p95/0.5 m 넘는 장수 전후. 기대: img2000 1.19 → 0.05 m 근처, base·ratio13(경계 오감)도 나빠지지 않기. 결과를 RESULTS.md 에.
- **PC 결과 (12-18): `find_shift` 는 5개 런 모두 실패** — base·ratio13 "jumps all go the same way", base2 "no jump keeps the viewing direction"(경계 383→387 사이 3장 미등록), img2000 1.19 → 1.23 m·feat4096 1.81 → 2.15 m(점프 8~10개 남음). 같은 날 PC 가 `stages/diagnose.py` `find_paired_jumps`(40098da)를 따로 만들었고 5개 모두 성공(되돌림 중앙 0.02~0.09 m, `experiments/period_shift/pj_eval.py`, 3_train/README 마지막 절). 차이: 회전 검사 없음, 점프 벡터는 둘레 ±10 보통 걸음 중앙값을 빼고 **양쪽 이웃이 보통 걸음인(고립된) 점프만**으로 추정, k배(2배) 점프 허용, 한 장 갔다 오기·10장 안의 설명 안 되는 점프 무리는 무리 전체 이동량으로 판정, 프레임 간격 3배 조건.
  **복구 시제품 (PC, 12-18)**: `experiments/period_shift/p85_repair.py` — 5개 런 모두 최종 모델 대비 중앙 0.017~0.085 m·점프 0·등록 ≥ 99%·1~2분(RESULTS.md). 지울 가짜 짝은 0(경계 이웃끼리 한 주기 옆을 짝지은 것). 다음: diagnose 다음 선택 단계로 넣기(기본 꺼짐) + 학습 스플랫 SuperSplat 확인.
  **제안(클라우드): 구현을 하나로** — `colmap/period_shift.find_shift` 를 지우거나 `find_paired_jumps` 를 감싸게 하고 test_period_shift 를 그 기준으로. PC 는 복구(아래)를 `find_paired_jumps` 위에 만든다.
  → **합침 (클라우드, 12-18)**: `colmap/period_shift.py`·`p85_fix.py` 지움. `tests/test_period_shift.py` 는 같은 합성 궤적 5개(한 덩어리, 경계 오감, 점프 하나·꼬리 덩어리, 관계없는 점프, 깨끗)를 `find_paired_jumps` 로 확인 — 모두 통과(되돌림 오차 ≤ 6 cm).
- 좋으면 다음(클라우드): diagnose 에 "한 주기 밀림 의심: N장, x m" 보고 → 옵션으로 포즈 고정 point_triangulator + BA 로 고치기.

### P28. 저장소 검토 12회차: 처음 쓰는 사람 경로 (클라우드 Fable 서브에이전트, 12-17, 읽기 전용, 15건)
- init·check: 경로 따옴표(#·": " 깨짐), 한글 폴더 → photos1/video2, 없는 경로·폴더를 video 로·HEIC 만 있는 폴더 경고, 빈 video·폴더 video 는 check 실패, YAML 오류는 줄 번호와 함께(백슬래시·탭), gui 패키지 없으면 설치 안내.
- GUI: 빌드 전에 도구·디스크 검사(CLI 와 같게), 포트가 쓰이면 브라우저 안 열고 오류, link·joint·qa 이름표(실패 알림 보임), 정합 시간은 프레임·사진 수에 비례, 새 프로젝트에 사진 폴더 추가 시 exhaustive.
- 한 프로젝트 동시 실행 금지(logs/run.lock, 죽은 프로세스 잠금은 넘겨받음), 취소가 프레임 추출 루프 안에서도 먹힘, preflight 는 사진 폴더 전부를 셈(1,100 상한 아님), PATH 의 이름만 적은 도구는 절대 경로로, --search 상대 경로는 절대로.
- export_public: 설치 줄을 공개 저장소 주소로(--repo-url), AVT·student hall/union·5undura/3DGS 도 검사, 안 내보낸 파일로 가는 상대 링크 목록. 원본 문서·코드의 student_hall 예시와 AVT 언급은 일반 표현으로.
- 상태: 클라우드가 고침, 테스트 `tests/test_z_review12.py`. **PC 확인(Windows)**: 한글 이름 영상 cv2 로 열리는지, `windows/new_project.bat` 이 한글 계정 이름일 때(기본 경로에 한글) 경고 뜨는지, run.lock 의 Windows 프로세스 확인(OpenProcess)이 GUI+터미널 동시 실행을 막는지.

### P27. 저장소 검토 11회차: 정합 뒤 단계, 도면 없는 데이터 (클라우드 Fable 서브에이전트, 12-17, 읽기 전용, 11건, 8건 재현)
- 1 [높음] 바닥 못 찾은 walls.detect frame 의 m_per_unit(보폭 추측)을 cleanup·merge 가 진짜 단위로 믿음 → 합성에서 cleanup 이 스플랫 100% 지우고 "done".
- 2 [높음] Merge.is_done 이 구간 PLY 바뀜·구간 추가를 안 봄 → 옛 building.ply 그대로.
- 3 [중간] auto_beside 가 카메라 범위 + 2 m 에 놓아 넓은 방이 겹치고 split 이 진짜 벽을 지움.
- 4 [중간] NaN/inf 스플랫 하나로 cleanup·merge 가 cKDTree 에서 죽음.
- 5 [중간] 비어 버린 결과가 모든 게이트를 통과(cleanup 100% 제거 ok, merge 0 스플랫 ok, qa ok).
- 6 [중간] 한 구간을 manual 로 바꾸면 auto 구간에 스케일(known_length)을 두 번 곱함.
- 7 [낮음-중간] 이미지 3장 미만 모델에서 auto_place 가 KeyError 'scale'.
- 8 [중간] qa 가 layout.json 을 안 봄(auto_beside·보폭 스케일 추측도 ok).
- 9 [낮음-중간] ends 붙이기가 B 의 추측 스케일로 허용오차·퍼짐을 잼.
- 10 [낮음] walls·cleanup 설정 바뀜(카메라 높이, detect_opts, cleanup.steps)을 is_done 이 안 봄.
- 11 [낮음] 아주 먼 스플랫 하나가 floaters 복셀을 뭉개 흐린 스플랫을 다 지움.
- 상태 (클라우드, 12-17): 10건 고침, 테스트 `tests/test_z_review11.py`. 1 frame 에 unit_known(모르면 m_per_unit_guess). 2 layout.json 에 source_ply 기록, 구간 추가·삭제·PLY 바뀜·더 새 PLY 면 다시 합침. 3 옆에 놓기는 스플랫 범위(1~99%)로 띄우고 그 구간은 split 안 함. 4 NaN/inf 행은 cleanup 에서 빼고 merge 는 merged/finite 에 사본. 5 cleanup 100% 제거·merge 0개는 실패(결과는 *_empty 로 옮김), qa 는 0개면 health 실패. 6 layout.json 다시 읽을 때 지난 scale factor 를 빼고 읽음. 7 카메라 3개 미만이면 scale 1. 8 qa placement 게이트(auto_beside 실패), 크기 추측은 경고. 10 walls detect_settings(카메라 높이·detect_opts) 와 cleanup.steps 바뀌면 다시. 11 floaters 격자 원점을 0.1~99.9% 범위로.
- 9 → **고침 (클라우드, 12-18)**: `align_pair(b_scale_guess=True)` — B 크기가 카메라 걸음 추측·없음이면 첫 맞춤 뒤 B 의 m/단위를 A 기준(sA × 맞춘 배율)으로 다시 재고 B 쪽을 다시 맞춤. layout 기록 `b_scale_vs_guess`. 합성 시험: 추측 5배 틀림 → 퍼짐 17.5→3.18 m, 잔차 3.24→0.59 cm. 실제 COLMAP 확인은 아래 PC 할 일.
- (이전 메모) 9: **PC 할 일**: 도면 없는 두 구간(한쪽 바닥 안 보임)에서 merge 자동 배치 로그의 `attached to … resid` 와 min_spread 판정을 보고, B 스케일이 틀려도 붙는지 확인.

### P26. register.mode self 실제 데이터 확인 (클라우드 제안, 12-17, PC)
- 합성 v4 3 seed 모두 깨끗해짐(P25). 실제로: 4차 한 구간(루프 있는 복도)을 $Work 새 폴더에서 도면·경로 없이 `register: {mode: self}` vs 기본 two_pass. 한 번에 이것만 바꿈.
- 볼 것: register 로그의 "self pass: … model(s) -> … part(s) … joined …" 줄, `colmap/self_pass1/join.json`(가설·연속성), diagnose 순간이동·뺀 사진, SuperSplat 에서 접힘. 시간도.
- 좋으면 "도면 없는 프로젝트의 기본값" 후보 (다음 단계, 따로).

### P25. 저장소 검토 10회차: 최근 변경분 (클라우드 Fable 서브에이전트, 12-17, 읽기 전용, 11건, 전부 고침)
- self 모드: 걷는 속도가 실제로 바뀐 곳을 scale break 로 자르던 것 → 그 자리 앞뒤로 3D 점까지 거리(깊이)도 같이 뛰어야 break(깊이비 < √보폭비면 속도 변화). 다시 이어진 잘린 조각이 수평·스케일 계산에 원래 포즈로 들어가던 것 → 기준 모델 포즈 그대로인 이미지만. bridge_pairs 가 고르게 뿌려 이음부(조각이 넘어가는 시간 지점)에 짝이 4개뿐 → 예산 절반을 이음부 앞 K × 뒤 K 에, 예산 엄수(60조각도 ≤ 1500). 실패한 self pass 도 self.done 을 남기고(coverage 는 캐시에서 다시 검사), db_self.db 사본은 끝나면 지움. self_stride > seq_overlap/2 는 설정 오류. ransac_points 빈 inlier 재적합 방지.
- config 타입 검사: int 자리의 1920.0·3e4 는 받아 변환. bool 자리의 1/0 은 원래 필드 검사들도 막던 것이라(테스트 3개) 그대로 오류. 필수 키(sections[].name) 빠지면 ConfigError, 숫자 이름은 문자열로.
- GUI 경로로 추가가 import_model 구간을 빈 구간으로 보고 덮어쓰던 것(예전부터) 고침, 못 읽는 폴더는 400.
- Extract stale 경고: 프로젝트 폴더를 옮기면(다른 드라이브·PC) 같은 영상도 경고하던 것 → 이름이 같고 옛 경로가 없으면 경고 안 함.
- 고친 뒤 합성 v4 e2e: seed 2 246장·1 m 넘게 틀림 0 (0.5 m 넘게 19), seed 0 246장·틀림 0 (전엔 109), seed 1 255장·틀림 0 (0.5 m 넘게 15) → 3 seed 모두 깨끗. 중간에 깊이로 후보를 하나씩 거르니 break 위치가 4장 밀려 98장 틀림 → 위치는 보폭만으로 정하고 깊이는 break 통째 거부에만, 문턱은 보폭비의 4제곱근(벽에 다가가며 깊이가 자연히 줄고, 경계 점 공유로 깊이 점프가 늦게 옴: 실제 break 에서 깊이비 ≈ 2.3, 보폭비 10.8). bridge_pairs 도 이음부 먼저로 바꿨다가 고른 짝이 반으로 줄어 진짜 루프 가설이 묻힘(126장 못 이음) → 고르게 먼저(예전 수), 남는 예산을 이음부에. 매퍼가 같은 seed 에서도 실행마다 달라(j3 와 j4 모델 다름) 비교는 오프라인 `selfpv/tj2.py` 로.
- COLMAP 4.2 global mapper (pycolmap `global_mapping`, multiple_models 기본 켬) 를 기본 db.db(가짜 먼 짝 포함)에: 2 seed 모두 접힘 (261장 중 122·125장 1 m 넘게, 순간이동 7). 이상한 상대 회전 버리기로는 가짜 루프를 못 거름 → self 의 이웃 짝 먼저가 여전히 필요. `selfpv/gmap.py`.
- degensac 합성 확인(P24 1): 도움 안 됨. seed 0 은 base 와 같음(가짜 짝 282 → 285, 1 m 넘게 틀린 사진 120), seed 1 은 더 나쁨(130, 순간이동 14, 회전 중앙 44°). 실제 데이터 실험은 뒤로.

### P24. 리서치 후속: COLMAP 4.2 옵션·XDG 짝 거르기 (클라우드 제안, 12-17, docs/RESEARCH_1217.md)
- PC 에서 먼저 `colmap sequential_matcher --help`·`colmap global_mapper --help` 로 옵션 철자 확인.
- 1) `use_degensac` 켜기, 2) `loop_detection_min_index_distance`, 3) XDG(Apache 2.0) 로 루프 후보 짝만 거르기. 한 번에 하나씩, 기준선은 two_pass 기본. 합성 v4 의 가짜 짝 수(ev.py 방식)와 실제 4차 한 구간.
- 클라우드는 pycolmap 4.2.1 로 1)·2)를 합성 v4 에서 먼저 시험.
- 3) XDG 는 짝 목록만 점수 매기는 모드가 있음(`remove_doppelgangers.py --pairs_txt … --input_image_path …`, 가중치 486 MB, DA3-base 560 px). PC 할 일: 합성 v4 의 db.db 먼 짝(seq_overlap 넘는 것) 중 GT 로 가짜 150·진짜 150 뽑아 점수 → AP·문턱 0.8 에서 가짜 몇 개 남나. 좋으면 실제 4차 한 구간 루프 후보 짝에. 클라우드는 패키지 설치가 막혀 못 돌림.
  - **결과 (12-19, PC)**: 루프 후보(순번 차 ≥ 50) AUC 0.526, 문턱 0.8 에서 진짜 0/45 남고 가짜 8/142 남음 → 안 씀. 자세히 `experiments/prior_matching/RESULTS.md` P24-3.

### P23. 저장소 검토 9회차: 전체 (클라우드 Fable 서브에이전트, 12-17, 읽기 전용, 16건)
- 고친 것 (클라우드, 12-17): self 모드 3건(설정 바뀌면 다시 돌림·안 이어진 조각 빼고 section_frame·poses.json 못 읽으면 다시), 스테이지 안 예외 → 그 구간만 실패 + 로그에 traceback, external/self 에서 카메라·렌즈 그룹 2개 이상이면 시작 전에 멈춤(anchored 는 PC 쪽에서 기본 흐름으로), 디지털 줌(35 mm 환산 초점 다름) 은 다른 카메라 그룹, PATH 탐색은 절대 경로만(현재 폴더 제외)·Windows taskkill 은 System32, trust 지문에 lichtfeld_overrides·vocab_tree, project.yaml 값 타입 검사(읽을 때 키 이름과 함께 멈춤, `1e-6` 은 숫자로, 빈 값은 기본값), 건너뛴 스테이지 경고에 register.mode·구간 영상/사진 폴더 바뀜 추가, .bat 경로 자체의 `& %` 도 검사. split_cameras 그룹 0 prior 는 PC 가 06c3802 에서.
- 세로/가로 섞인 사진 고침 (클라우드, 12-17): 돌려 든 사진은 따로 카메라(가로세로 바뀜), 여러 그룹이면 feature_extractor single_camera 0 → split_cameras 가 그룹마다 첫 이미지 카메라로 접고 나머지 카메라·빈 rig 삭제. pycolmap 4.2.1 로 6장(가로 3·세로 3) 정합 6/6·카메라 2 확인. **PC 확인(폰 사진 있으면)**: 가로·세로 섞인 실제 사진 폴더 정합.
- 남은 것: `seams.VIEW_HALF_DEG` 고정 → 고침(구간마다 정합 모델 카메라의 가로 반화각 + 5°, 모르면 45°). GUI 사진 폴더 구간 추가는 고침(☰ 메뉴 '경로로 추가' 에 폴더를 넣으면 sections[].images). 안 고침: GUI 토큰 쿠키(쿠키는 포트로 못 나눔, 회전하면 북마크가 깨짐; 127.0.0.1 전용이라 득이 적음).

### P19. 순서 없는 사진 폴더를 처음 쓰는 사람처럼 (PC 제안, 12-17, 공개 데이터 없이 사진 경로 일반화 확인)
- 상태: 완료 (PC, 12-17 16:43) → RESULT_PHOTO: 설정 손대지 않고 12분, 198/199 등록(sequential 도 통함), 스케일 영상 런 대비 −1.2%, cleanup −3.3%, 막힌 곳 없음. 한계: 영상 프레임이라 겹침이 크고 카메라·높이 같음. **Fable 검수로 merge 스케일 버그 발견·고침 (PC, 17:55)**: 도면 없는 구간은 최종 PLY 가 walls 보다 14~17% 작았다(merge 가 바닥을 따로 재서 카메라 1.16~1.19 m) → 같은 모델의 planes.json frame 사용, 테스트 757 통과. 겹침 적은 62장 **완료 (PC, 17:38)**: 61/62 등록·한 조각·7분 30초 완주, 그러나 벽 0(바닥만) → 스케일 −6.5%(기준 ±5% 밖). merge 재실행이 자동 배치를 사용자 값으로 재사용하던 버그 고침(3147a4b). Fable 검수: 3147a4b 회귀(한 구간만 manual 이면 나머지 auto 구간이 배치 안 됨) → 손 배치가 하나라도 있으면 auto_* 도 읽도록 고침, CONTRACT 반영.
- → 완료 (클라우드, 12-17): section_frame 스케일 = 가정 높이 / (카메라 z 중앙 − 측정 floor_z), walls.detect frame 과 같은 규칙. 바닥 봉우리 높이와 2배 넘게 다르면 봉우리 값 쓰고 floor 를 카메라 기준으로. rec 에 cam_height_peak·cam_height_median. 테스트: 카메라 1.25/1.55 m(중앙 1.4) → 예전 코드 1.26 m(실패), 지금 1.40. snap model_unit·merge auto_frame 이 같이 바뀜(단위 ≈ 1~20% 변할 수 있음 → PC 에서 detect 없는 구간 다시 merge 시 확인)
- [견고성·M, 클라우드] `colmap/auto_place.section_frame` 자체가 어긋남: scale 은 카메라 높이 1.4 m 로 잡는데 floor_z 와 같이 쓰면 카메라가 1.16~1.19 m 에 놓인다(세 구간 모두, `scale_cue.measure_floor_any_unit` 의 cam_height 와 median(cam z) − floor_z 가 다른 값). walls 가 없는 구간(detect off)·`snap.py:381` 이 아직 이 값을 쓴다.
- → 완료 (클라우드, 12-17): `init` 입력이 사진 폴더뿐이고 폴더당 최대 300장 이하면 `matcher: exhaustive` 를 적고 한 줄 안내, 넘으면 sequential 유지 + "걷는 순서 이름이 아니면 exhaustive" 안내. 영상이 섞이면 그대로. vocab tree 는 남음
- [첫 사용자·S, 클라우드] init 이 사진 폴더에도 `matcher: sequential` 을 적는데 `config.py:46` 주석은 "순서 없는 사진은 exhaustive". 199장은 통했지만 1000장이면 앞뒤 20장 덮임이 약 4% → 사진 폴더는 장수에 따라(예 ≤ 300 exhaustive) 고르거나 vocab tree 매칭.
- [견고성·S, 클라우드] qa `ok: false` 인데 run 이 `result: ok` — 결과 줄에 qa 경고 수를 같이. → **완료 (PC, 12-18)**: `result: ok - qa: 1 gate failed (registration), 2 warnings -> qa.json` (qa.json 이 최종 PLY 보다 오래되면 안 붙임).
- 할 일: room4 영상 프레임 992장 중 5장마다 1장(199장)을 `IMG_<무작위 번호>.jpg` 로 이름을 섞어 폰 사진 폴더처럼 만든다. `indoorgs init proj --images photos` → `check` → `run` 을 설정 손대지 않고(기본 `matcher: sequential`, detect auto + flat_seed). 등록 장수, 막힌 곳, 경고 문구가 해결법을 알려 주는지 기록. 실패하면 문서대로 `register: {matcher: exhaustive}` + `--rerun register` 로 한 번 더.
- 볼 것: init 이 사진 폴더인데 sequential 을 적는 것이 함정인지(사진은 순서가 없음), 스케일(카메라 높이 1.4 m 가정)이 맞는지(room4 영상 런: 1 단위 = 0.3667 m), 벽 검출.

- [일반화·S, 보류] 성긴 사진에서 벽 검출: `walls/detect.py DetectOpts.min_len` 1.0 → 0.7 을 성긴 모델(점 수 기준, 예 < 30,000)에서만. photo62 0 → 1 벽, 나머지 6개 모델 그대로(게이트 없이 주면 corridor12 7 → 9). 효과 작음(0.76 m 토막 1개), 게이트 기준 표본 2개뿐.

### P22. 저장소 검토 8회차: 라이선스·패키징 (Fable, 12-17 22:00, 읽기 전용, wheel·내보내기 실제로 만들어 확인)
- 상태: 1·2·4·5·6·7 완료 (PC, 12-17 22:00 / 6 은 12-18, 테스트 868 통과). 3 사용자 대기. 2 의 남은 것(합성 도면 재캡처)도 완료 (12-18): plan_synth "hall" + 더미 영상 프로젝트로 다시 찍어 공개본에 다시 포함
- 확인된 것: Apache-2.0 LICENSE·NOTICE·pyproject `license`·wheel 메타데이터 맞음, GPL 오염 없음(LichtFeld·COLMAP·Brush 는 별도 프로세스), wheel 에 gui/static·shim·진입점 포함·tests/데이터 없음, 런타임 다운로드 없음, LingBot(CC BY-NC)·InteriorGS(비상용) 고지 있음.
- 1 [라이선스·높음, S] 내보내기 스크립트가 숨길 이름 목록(PERSONAL)을 스스로 공개 — `scripts/export_public.py:21` → **완료**: `EXCLUDE` 로 이 스크립트를 내보내지 않음, 검사 자기 제외 줄 삭제.
- 2 [라이선스·높음, S] 실제 건물 피난안내도·방 번호 스크린샷 `docs/img/gui_2_plan_route.png` 가 공개본에 들어감 → **완료**: 내보내기에서 빼고 공개본 USAGE 의 이미지 줄 삭제. 남은 것: 합성 도면(`plan_synth`)으로 다시 캡처(ROADMAP R7).
- 3 [라이선스·중간, 사용자 대기] 팀원 스크립트를 포팅한 코드(`colmap/revisit.py:6`, `seams.py:3-45`, `stages/register.py:202,1380`, `config.py:124`)의 Apache-2.0 공개 동의 기록 없음, AUTHORS·pyproject `authors` 없음 → 팀원 서면 동의(메신저 충분) 후 AUTHORS 추가, 공개본 주석 "teammate" → "an earlier project script".
- 4 [라이선스·중간, S] 검사 패턴이 놓친 내부 문자열 → **완료**: `teammate`, `lab PC`, `실습실`, `커밋 작성자`, `b117` 추가 (내보내기 검사 86 → 98줄 보고). 남은 것: CONTRACT.md 는 공개용 발췌본만 내보내기(M), 보고된 줄 정리. → **줄 정리 완료 (PC, 12-18)**: 실제 방 번호 b117 → r101(예제·CONTRACT·USAGE·테스트, 예제 구간 폴더 이름까지), 합성 도면 라벨 B117 → B120, 'lab PC' → 'test PC', 공개본 CONTRACT 에서 커밋 작성자 줄 제거, TOOLS_PIN 의 PC 경로 줄. 내보내기 검사 98 → 11줄(남은 11줄은 전부 'teammate' 출처 주석 = P22-3 사용자 대기). 공개본 테스트 통과. CONTRACT 발췌본(M)은 안 함: 남은 내부 줄이 1줄뿐이라 줄 필터로 충분.
- 5 [패키징·낮음, S] 버전 두 곳 → **완료**: 일치 테스트 `test_g_windows.py::test_version_single_value`.
- 6 → 완료 (클라우드, 12-17): TROUBLESHOOTING 설치 표에 한 줄(setuptools·wheel 먼저, `--no-build-isolation`).
  같이 (PC, 12-18): export_public 이 한국어 콘솔(cp949)에서 검사 줄 출력 중 죽던 것 고침.
- 6 [패키징·낮음, S] 오프라인이면 `pip install -e` 가 setuptools 를 못 받아 실패 → TROUBLESHOOTING 한 줄("먼저 `pip install setuptools>=77 wheel`").
- 7 [패키징·낮음, S] `gui/static/*` 한 단계만 → **완료**: `gui/static/**/*`. 남은 것: CI 매트릭스 3.11·3.12 (워크플로 위치 문제 P20-4 와 함께).

### P21. room3 PSNR 이득 확정 (Fable, 12-17 21:50)
- 상태: seed 1 쌍 **완료 (PC, 22:03)**: 무시드 33.216 / 기본값 33.250 → 두 seed 평균 +0.147. seed 2 쌍 **완료 (PC, 22:23)**: 33.211 / 33.377 → 세 seed 평균 +0.153(세 번 모두 +) 이지만 95% CI [−0.13, +0.43] → Fable 검수: **이득 경향·미확정, 손해 없음(비열등)만 확정**. 이득을 확정하려면 seed 쌍 6~8개(남은 3~5쌍 대기). P21 완료. **seed 3~5 쌍 완료 (PC, 12-18 02:09)**: 여섯 seed 차 +0.127 (6/6 양수), Welch p ≈ 0.003, 95% CI [+0.06, +0.20] → Fable: 작지만 믿을 만한 이득, 미리 정한 +0.15 기준 미달·room6 은 차이 없음 → '손해 없음 + 방에 따라 이득'. 더 돌릴 것 없음
- 할 일: room3 무시드(`v17_room3_noseed`)·기본값(`v17_room3_det`) 을 Brush `--seed 1`·`--seed 2` 로 각각 반복(4런, `train.extra_args`). 새 폴더 `C:/3DGS/exp_prep/v27_room3_*`.
- 판정: 세 seed 평균 차 ≥ +0.15 면 room3 PSNR 이득 확정, 그 밖이면 "방 잡음 안" 으로 RESULT_PREP 358·376행 정리. room6 실측 sd 0.09~0.13 이라 방 PSNR 판정은 seed 3개 이상.

### P20. 저장소 검토 7회차: 테스트 (Fable, 12-17 19:00, 읽기 전용, CPU 전체 실행 758 통과 / 15 건너뜀 / 149초)
- 상태: 전부 완료 (PC, 12-18 01:40, 테스트 868 통과 / 14 건너뜀). 4·8 은 클라우드, 5·6·7 은 PC. Fable 검수 반영(skip_cap 에 최소 통과 수, 공개 상한 28)
- 1 [테스트·높음, M] 새 기본값(detect auto + flat_seed)이 실제로 train 까지 이어지는 테스트가 없음: stranger 테스트 모델이 점 23~28개라 "no planes detected" → data_seed 안 씀, `test_z_detect_walls.py:447` 은 prep.build 를 가짜로 끊음 — `tests/test_t_generic.py:252-312`. → box_room 모델(임의 스케일)로 cli run: Brush 가 data_prep 을 받고 init.ply 존재, stats `prep.flat_seed.seeds > 0`, 시드 크기 = 0.08 m / m_per_unit. → **완료**: `test_new_defaults_reach_brush_with_flat_seed`(설정 없이 walls → train: Brush 가 data_prep 을 받고, init.ply 끝 10개 시드 크기 = 0.08 m / m_per_unit, 불투명도 0.6 로그).
- 2 [테스트·높음, 실제 버그] `thin_pair_drops` 가 면 순서에 의존(10 m 벽 뒤 1 m 면이 먼저 오면 쌍을 못 잡음) — `stages/walls.py:118`. → **완료**: 양방향 겹침 검사 + 두 순서 테스트(옛 코드에서 실패 확인).
- 3 [테스트·중간, S] thin-pair 가드의 stage 연결(`planes.json thin_pairs`, `seed.planes` 에서 빠짐, 양면 drop → n_added 0 → seed_usable False) 테스트 없음 — `stages/walls.py:424-433`. → **완료**: `test_thin_pair_drop_is_wired_into_the_stage`(drop 된 면이 planes.json thin_pairs 에 남고 시드에서 빠짐; 빼는 줄을 지우면 실패 확인).
- 4 [테스트·중간] CI 가 이 저장소에서 안 돎: 워크플로가 `indoorgs/.github/workflows/tests.yml`(하위 폴더라 GitHub 무시, 공개 내보내기에서만 동작). 이 PC venv 에 httpx 가 없어 GUI 테스트 57개가 안 돌고 오늘 GUI·보안 수정(CSP 등)이 자동 검증 없이 푸시됨. → 루트 `.github/workflows` 에 `working-directory: indoorgs` 사본(S), venv 에 `pip install httpx`(사용자 확인). → **httpx 설치 완료 (PC, 12-17, 사용자 승인)**: GUI 테스트 82개가 이제 이 PC 에서 돎, 849 통과 / 15 건너뜀(node 없음 10, pycolmap 2, Pillow 1, POSIX 1, symlink 1). 루트 워크플로 첫 실행(12-17): ubuntu 통과, windows 3개 실패 → 고침: ① tools_detect 가 Windows which() 로 현재 폴더 copy 를 먼저 만나면 PATH 의 진짜 도구를 못 찾던 실제 버그(PATH 항목을 직접 확인), ② 테스트들이 `with sqlite3.connect()` 로 연결을 안 닫아 Windows 에서 db 이동 실패(closing 으로), ③ GUI 실행 대기 5 s → 30 s. 루트 워크플로 사본 완료 (클라우드, 12-17): `.github/workflows/indoorgs-tests.yml`(working-directory indoorgs, indoorgs/** 바뀔 때만, ubuntu·windows × 3.10·3.13, `pytest -rs`, 같은 ref 앞 실행 취소). 저장소가 public 이라 Actions 무료.
- 5 **완료 (12-18)**: 두 워크플로 모두 `pytest -rs --junitxml` + `scripts/skip_cap.py junit.xml <건너뜀 상한> <최소 통과>`(루트 10/850, 공개 28/820; 모듈 importorskip 은 junit 에서 1개로만 세어져 최소 통과 수가 진짜 감시), dev extras 에 pillow. tools/ 필요한 19개는 공개본에서 건너뜀으로 남김(실제 건물 배치라 tests/data 로 안 옮김). 원래: 공개 CI 에서 조용히 빠질 테스트: `tools/layout_v4.json`(패키지 밖) 없으면 20개 skip, Pillow 가 extras 에 없어 `test_z_corridor_match.py:89` skip. → CI 에 `pytest -rs` + 건너뜀 상한, 테스트용 작은 layout 을 `tests/data`, dev 에 pillow.
- 6 **완료 (12-18)**: Windows 에서도 돎(tasklist CSV 를 바이트로 비교 — 한국어 콘솔 문구 안전). 원래: Windows 손자 프로세스 종료(COLMAP.bat → colmap.exe) 테스트가 Windows 에서 skip — `tests/test_a_runner_timeout.py:33`. → tasklist 로 확인.
- 7 **완료 (12-18)**: 두 테스트에 `@pytest.mark.slow`(conftest 등록, `-m "not slow"` 로 빼기). 원래: 시간 29% 가 실험 스크립트 테스트 2개(`test_z_learned_reloc.py:125,143`, 각 21초) → 카메라·점 수 줄이거나 slow 표시. 시험: 매칭 800 → 200 은 21 → 18.8초, 복도 카메라 절반은 → 17초뿐(시간은 931쌍 × `cv2.findEssentialMat` prob 0.9999) → 쌍 수를 줄이거나 slow 표시가 필요. 흔들림 위험: `test_o_revisit.py:455-472`(2.5초 안 로그), `test_f_rerun.py:185-199`(sleep 0.5).
- 8 [테스트·낮음] 작은 빈틈 → **완료**: walls.detect YAML true/false/auto, `read_model`/`read_images` 가 `../x.jpg` 모델 거부. 남은 것 완료 (클라우드, 12-17): `test_walls_frame_recentres_cameras_with_yaw`.

### P18. 저장소 검토 6회차: 보안 (Fable, 12-17 16:00, 읽기 전용, 스크래치에서 CPU 로 재현)
- 상태: 1·4·5 완료 (PC, 12-17 16:20, 테스트 통과). 3 완료 (클라우드, 12-17): `indoorgs gui` 가 사용자별 토큰(`~/.indoorgs/gui_token`, 0600, 재시작해도 같음)을 만들고 `/?token=…` 주소를 출력·--open. 그 주소가 HttpOnly·SameSite=Strict 쿠키(1년)를 심고 `/` 로 303(주소창에서 토큰 제거). `/api/` 는 쿠키 또는 `X-IndoorGS-Token` 헤더가 없으면 401, `/` 는 안내 페이지만. `create_app(token=None)`(테스트)은 검사 없음. 리뷰(클라우드 서브에이전트) 후속: 섞인 슬래시 UNC(`\/srv`, `\\?\UNC\`) 거부·`\\?\C:` 허용, EXIF 형 틀린 태그 무시, lingbot_depth 가 register.json `registered` 를 지우던 것, min_registered_frac 0 이면 split 경고도 끔. 쿠키는 포트 구분이 안 되는 한계를 USAGE 에 적음. **PC 확인 부탁**: windows\IndoorGS.bat 로 열었을 때 화면·보고서·영상이 그대로 뜨는지(Windows 에서 0600 은 무시되고 사용자 프로필 권한만). 2 완료 (클라우드, 12-17): GET `/api/settings/lingbot` 은 파일만 확인(실행 없음, 'torch/CUDA not checked'), torch 검사는 새 'Check torch/CUDA' 버튼 → POST `/api/settings/lingbot/probe` 만. probe 는 `lingbot.unsafe_python` 이 상대·UNC·프로젝트 폴더 안 경로면 400 으로 거부. 남은 M 완료 (클라우드, 12-17): `trust.py` — project.yaml 의 tools 경로(colmap·brush·lichtfeld·python·lingbot_*)가 있고 이 PC 가 확인 안 한 프로젝트면 GUI 위쪽 막대에 경로 목록 + Trust 버튼, 그 전엔 `/api/run`·realign·LingBot probe 가 403. 기록은 `~/.indoorgs/trusted.json`(INDOORGS_HOME 로 바꿈) 에 폴더 → 경로 해시, 경로 바뀌면 다시 물음. `indoorgs init`·GUI 새 프로젝트는 만들 때 기록. CLI 는 묻지 않음. 리뷰 후속: 지문에 인자 목록(register extract/match/mapper/lingbot_args, train extra_args·lichtfeld_template, joint extra_args)도 포함 — lingbot_args 의 `--checkpoint` 가 뒤에 붙어 이김. 상대 경로는 "(= 절대 경로)" 로 보여 줌. Trust POST 는 페이지가 본 root·지문을 보내야 하고 다르면 409(다른 탭에서 프로젝트 바뀜·yaml 바뀜). 6 완료 (클라우드, 12-17): `/api/` POST·PUT 본문 상한 JSON 20 MB·도면 100 MB(Content-Length 로 읽기 전에 413, 길이 없는 chunked 는 411), 영상 업로드는 남는 디스크 2 GB 를 지키도록 507(받는 중에도 확인, .part 삭제). 7 완료 (클라우드, 12-17): `indoorgs check --verify` → `pins.py` 가 colmap(.bat 이면 bin/colmap.exe)·brush 해시를 TOOLS_PIN 프로그램 해시와 대조, 다르면 경고만(Linux 는 핀 없음). 테스트가 코드·문서 해시 일치 확인. 원격(웹 페이지·DNS rebinding) 공격면은 막혀 있음(127.0.0.1, Host·Origin·Sec-Fetch 검사 실행 확인). 남은 위험은 "남이 준 폴더"·"같은 PC 다른 사용자" → **확인 (PC, 12-18)**: `indoorgs gui`(IndoorGS.bat 와 같은 명령, --open 만 뺌)로 끝난 데모 프로젝트를 열어 화면·영상(206 스트림)·결과 점 미리보기·`/api/report`(200, CSP 헤더 있음; 쿠키 없이 401) 모두 정상. 영상 미리보기가 안 나오는 건 mp4v 코덱이라서(토큰과 무관).
- 1 [보안·높음] COLMAP 모델의 이미지 이름이 검사 없이 경로로 쓰여 data/images 밖에 파일이 써짐(`../../payload.bat` 재현) — `colmap/import_model.py:82,105`, `trainers/prep.py:293,308,460`, `stages/joint.py:208`. → **완료**: `colmap/model.py check_image_name` — 모델을 읽을 때 절대 경로·드라이브·`..` 이름은 오류(하위 폴더는 허용).
- 2 [보안·중간] GUI 를 열기만 해도 project.yaml `tools.lingbot_python` 이 실행됨(settings.js 로드 → GET probe) — `gui/static/settings.js:109`, `gui/server.py:659-662`, `lingbot.py:135,170`. → probe 는 POST(버튼)로만. 도구 경로가 상대·UNC·프로젝트 폴더 안이면 거부/확인, 남이 만든 프로젝트를 처음 열 때 "도구 경로는 실행된다" 경고(신뢰 표시는 `~/.indoorgs/`). M
- 3 [보안·중간] GUI API 에 토큰이 없어 같은 PC 다른 계정·프로세스가 Origin 없이 `POST /api/project/switch {create:true}` → `/api/run` 가능(앞 절반 재현) — `gui/server.py:158-177,246-270,559`, 포트 8765 고정. → 시작 때 무작위 토큰, 연 URL 에 넣고 `/api/` 는 헤더나 SameSite=Strict 쿠키 일치 요구. S~M
- 4 [보안·낮음~중간] 도구 자동 탐색이 현재 폴더의 exe/bat 를 고르고(Windows which), 최신 mtime 이 1순위 — `tools_detect.py:112,139`. → **완료**: 현재 폴더 결과는 버리고 절대 경로로 기록, 순서는 출처(--search > PATH > common) 다음 mtime. 이 PC 선택은 그대로(colmap.exe, brush_app.exe).
- 5 [보안·낮음] report.html 에 이스케이프 안 된 값 4곳(diagnose/register json → 저장 XSS, GUI 와 같은 origin) — `stages/report.py:416,429,441,443`. → **완료**: `_num`/`_e` 로, `/api/report` 에 CSP `default-src 'none'; style-src 'unsafe-inline'`(헤더 직접 확인; 이 PC 는 httpx 없어 GUI 테스트 건너뜀).
- 6 **완료 (클라우드 0096d8c; PC 가 같은 시각 따로 만든 판은 병합 때 버림)**. 원래: 요청 크기 상한 없음(30 MB JSON 200, 업로드 무제한) — `gui/server.py:293-314,412`. → JSON 20 MB, 도면 100 MB, 업로드는 남은 디스크 확인. S
- 7 **완료 (클라우드 18f9294 `pins.py`; PC 판은 병합 때 버림)**. 원래: TOOLS_PIN SHA256 을 코드가 확인 안 함 — `indoorgs check --verify` 로 exe 해시 대조, 다르면 경고. S
- 안 본 것: SVG·DXF·이미지 파서의 악성 파일 내성, 의존성 버전 고정, Linux 실제 동작.

### P17. 저장소 검토 5회차: 첫 사용자 경험·문서 (Fable, 12-17 13:00, 읽기 전용, 사진 6장 시험 프로젝트로 CPU 확인)
- 상태: 1·2·3·4·5·6 완료 (PC, 12-17 13:20, 테스트 743 통과). 7 코드 부분·5 남은 것 완료 (클라우드, 12-17): check 가 사진 30장 미만이면 경고, CHANGELOG [Unreleased] '기타 변경'·USAGE 에 max_photos·mapper_args·--rerun 경고. README 시간 예시는 실측 필요(PC). 8 대기(사용자 결정)
- 1 [첫 사용자·높음] 코드를 어디서 받는지 없음 — `README.md:59-70`, `docs/QUICKSTART.md:24-30`. 기본 브랜치(main)엔 `indoorgs/` 가 없다. → **완료**: README·QUICKSTART 에 `git clone -b indoorgs https://github.com/5undura/3DGS.git`, `cd 3DGS/indoorgs`. 남은 것(사용자 결정): 저장소 분리 또는 기본 브랜치, `pyproject.toml [project.urls]`, CONTRIBUTING 이슈 주소.
- 2 [첫 사용자·중간] `run --until trian` → "'trian' is not in list", 없는 `--section` → 아무것도 안 돌고 `result: ok` 종료 0, project.yaml 없는 폴더 → Errno 2 만 — `cli.py:217,219`. → **완료**: 단계·구간 이름 목록과 함께 종료 2, project.yaml 없으면 `indoorgs init ... --images` 안내, `--until` 도움말에 단계 목록.
- 3 [첫 사용자·중간] 결과 보는 법이 한 줄뿐 — `docs/QUICKSTART.md:92`. → **완료**: §6 에 report.html 먼저, superspl.at/editor 에 끌어다 놓기, gui Results, 좌표(바닥 z=0, 단위).
- 4 [첫 사용자·중간] TROUBLESHOOTING 에 정합 실패·사진 폴더 항목 없음. → **완료**: "registration failed / few registered" 행(로그, exhaustive, --rerun register, 겹침), "Photo folder: some photos not used" 행(jpg/png 만, 하위 폴더·HEIC 안 읽음, 크기 다른 사진 제외, max_photos).
- 5 [첫 사용자·중간] 문서와 설정 어긋남: CONTRACT `flat_seed_opacity: 0.9`(지금 null), CHANGELOG "사진도 max_frames 로 솎음"(지금 max_photos), init 템플릿 주석. → **완료**. 남은 것: `extract.max_photos`·`register.mapper_args`·`flat_seed_opacity: null` 을 USAGE·CHANGELOG [Unreleased] 에(클라우드).
- 6 [첫 사용자·낮음] "Every line should say ok" 가 실제 출력과 다름 — `docs/QUICKSTART.md:68`. → **완료**: "마지막 줄 all required items ok 만 보면 됨" + 예시 출력.
- 7 [첫 사용자·낮음, S 코드] `check` 가 사진 6장도 `all required items ok`, preflight ~0.0 h — `cli.py:131-134`. → 30장 미만 경고. README 시간 예시에 "방 하나 사진 300장 ≈ N분"(실측 필요). → **완료 (PC, 12-18)**: P19 의 사진 199장 실행 로그로 README 에 '방 하나 사진 199장, 기본값, 5090 약 12분(정합 4.5, 학습 6.5)'.
- 8 [첫 사용자·낮음] docs/ 30여 개 중 사용자용은 5개, 나머지는 한국어 내부 기록(NIGHT_LOG, TEAMMATE_5070, FABLE_QUEUE, RESULT_*…) — 색인 없음. 팀 흔적: `CONTRACT.md:650`(커밋 작성자 규칙), `docs/TOOLS_PIN.md:65`, `docs/USAGE.md:256-261`·`config.py:23-24` (`C:/3DGS/lingbot`), `windows/new_project.bat:91`("student_hall"). → `docs/README.md` 색인("처음이면 이 4개") 또는 `docs/internal/` 로 이동(M, 사용자 결정).

### P16. 도면 없는 기본값 전환 게이트 (Fable, 12-17 11:35)
- 클라우드 (12-17): 형태 권고 반영 — `train.flat_seed_opacity` 기본 null = 경로별(도면 0.9, 검출 0.6), trainer 가 Brush 가 아니면 'does not read init.ply → off' 로그와 함께 끔. 기본값(detect off, flat_seed false)은 ②③ 통과 뒤 바꾼다.
- 상태: ① (b) 허공 판 통과(남은 덮임 8.3% ≤ 10%, PSNR 25.84), (a) 벽 앞 판은 자리에 실제 표면이 있어 무효 → v14b(실제 표면 20 cm 앞 y 11.66) 재시험 통과(덮임 0.0%, PSNR 25.817). **① 완료.** 의심 면 눈 확인(CPU 지도): 복도 auto:w4 판 안 생김, room5 두 벽은 실제 벽(문 구멍 열린 채 채워짐). ② 완료 (PC, 12:35) → RESULT_PREP '안 맞춰 본 방 A/B': room4 모든 규칙 통과(벽 비침 10.1 → 0, PSNR +0.16). room5 PSNR·반투명·VR5 통과, 새 시점 벽 두 seed 모두 +0.9~1.2%p(한 면 광선 3~4개, 잡음 수준) + 19 cm 간격 칸막이 양면이 평행 면 규칙에 걸림 → Fable 판정 대기. ③ 완료 (PC, 13:30): 25분, cleanup −1.7/−1.5% (< 5%), 7벽 모두 문틀·창틀 같은 자리 = 실제 벽만 채움, 허공 판 없음. **기본값 전환 완료 (PC, 12-17 14:10)**: Fable 판정 '조건부 전환' → 가드 2개 넣고 `walls.detect: auto` + `train.flat_seed: true`. ① 검출 시드 0개 구간은 data_seed 안 씀(`seed_usable`), ② 30 cm 안 반대 법선 쌍은 면마다 SfM 지지 ≥ min_points·자기 쪽 카메라 있을 때만 시드(`thin_pair_drops`, room5 쌍은 지지 3,189/10,488·카메라 857/335 로 유지). 덤: YAML `detect: off` 가 false 로 읽혀 오류 나던 것 고침. 문서 CHANGELOG·QUICKSTART·USAGE. 테스트 744 통과
- 배경: 지금 낯선 사용자는 `walls.detect: off`·`flat_seed: false` = 무시드(v12). v12 → v11(검출 + flat 0.6) 은 복도에서 벽 비침 16.2 → 3.1~3.2%, VR5 36 → 18~19, PSNR −0.02 → 방향 확정. 그러나 근거가 한 구간이고 가짜 면 위험(복도 auto:w4, room5 21 cm 간격 반대 방향 벽 2개)을 어느 지표도 벌하지 않음. LichtFeld 에서는 init.ply 를 안 읽어 flat_seed 가 무효일 수 있음(`trainers/brush.py` 에만 있음) → 기본 켬이면 "Brush 아님 → 꺼짐" 로그 필요. 형태 권고: detect auto + flat_seed true, 불투명도는 경로별(검출 0.6, 도면 0.9; `flat_seed_opacity: null` = 자동).
- ① [GPU 1회] 가짜 면 주입: v11 data_seed 에 (a) 검출 벽 y 11.31 의 20 cm 앞 평행 판, (b) 복도 가운데 z 1.55(천장 아래 허공) 수평 판, 각 1×1 단위(약 1.9 m², 324점)를 track 없는 점으로 추가, 그 밖 v11 과 같음(seed 42). 통과: 가짜 판 ±3 cm 칸 중 불투명도 > 0.5 로 덮인 칸 ≤ 10%, PSNR ≥ 25.81. 불통과 → 면 신뢰도 게이트(점 수·지지 면적 하한, 30 cm 안 평행 면 병합 = P10-6, P13-3) 먼저. 함께 v11 auto:w4·room5 벽 2개 SuperSplat 눈 확인(브라우저 창 필요).
- ② [GPU 4~6회] 안 맞춰 본 방 A/B: room4(무시드 대 검출 + flat 0.6), room5 무시드 seed 1·v13 seed 1(잡음 폭), 여유 있으면 room3·6. 통과(방마다): PSNR ≥ 무시드 −0.1, 반투명 ≤ 무시드 +1%p, 검출 면 --support 5 벽 VR5·새 시점 ≤ 무시드, 30 cm 안 평행 면 쌍 없음. 3방 통과 + ① 통과면 기본 전환. 벽 0~1개 검출은 "효과 없음"(전환을 막지 않음).
- ③ [GPU 30~40분] 도면 없는 프로젝트로 끝까지: yaml 에만 detect auto + flat_seed + 0.6, corridor12·room5 import_model → walls·train·cleanup·merge. 통과: 오류 없이 merged PLY, cleanup 제거율 < 5% (P14-2 단위 수정 실증), 구간 PSNR 단독 값 ±0.1, 떠 있는 판 없음(눈). 막힌 곳 전부 큐에.
- P8-1 덧붙임: ratio 1.3 은 해가 없어 `register.mapper_args` 옵션으로 남김. 남은 성능 작업은 P8-2(link BA 100회 상한)·P8-4 가 기대 이득이 더 큼.

- ③ 중 발견 [UX·S, 클라우드] `run` 의 디스크·시간 예상이 `import_model` 구간에도 register 를 영상 정합으로 잡는다: 두 구간 import 인데 "register ~12.4 h ~7.1 GB, 총 23 GB 필요" 로 9 GB 디스크에서 실행 거부(실제 import 는 몇 초, 하드링크). → import 구간의 register 는 0 h·0 GB 로.

### P15. 검출 시드가 빈약한 방에서 해가 없는가: room5 (Fable, 12-17 10:05)
- 상태: 완료(눈 확인 제외) (PC, 12-17 10:30) → RESULT_PREP '검출 시드가 빈약한 방'. PSNR 32.940(+0.15), 반투명 97.0%, 검출 벽 VR5 36.3 ≤ 40.0, 바닥·천장 비침 약 절반 → 규칙 셋 통과. SuperSplat 눈 확인 남음(브라우저 창 필요). v11 seed 1 완료 (PC, 11:35): PSNR 25.842, 도면 면 새 시점 벽 3.21(기준선 5.00±0.84)·VR9 47.8(59.9±1.5) 우위 확정, VR5 19.08 은 기준선과 같거나 약간 나쁨(규칙 18.52 초과) → 부분 확정
- 설정: room5 에 walls.detect auto + flat_seed + flat_seed_opacity 0.6, Brush seed 42, 평가 final_v3/eval_list_room5.txt(174장). 대조군 v0_base room5(final_v2 data_clean, 무시드): PSNR 32.794, SSIM .9362, 반투명 96.9%.
- 통과(셋 모두): PSNR ≥ 32.69, 반투명 ≤ 97.9%, 검출 벽 VR5(--support 5) 가 v0_base room5 보다 높지 않음. 불통과: PSNR −0.1 dB 초과 하락 또는 SuperSplat 에서 방 한가운데 판. 통과 → 검출 경로 기본 켬 후보. 불통과 → 면 신뢰도 게이트(지지 면적·카메라 범위 안쪽 면 제외) 먼저.
- 함께: v0_seed1~3 을 --support 5 로 두 자에 재서 필터 건 자의 잡음 폭(CPU). 그 뒤 v11 seed 1 1회로 (b) 확정 여부.

### P14. 저장소 검토 4회차: 일반화 — 낯선 데이터셋에서 막히는 곳 (Fable, 12-17 10:00, 읽기 전용, CPU 합성 데이터로 일부 확인)
- 상태: 3 완료 (PC, 12-17 10:20, 테스트 733 통과, 새 테스트는 고치기 전 실패 확인). 7 완료 (클라우드, 12-17): 바닥을 못 찾아 크기가 프레임 간격 추측이면 merge 자동 배치 로그에 경고 + scale.known_length 안내. 5·6 완료 (클라우드, 12-17): 사진 폴더는 `extract.max_photos`(기본 0 = 전부), 영상은 상한 뒤 남은 프레임 간격 중앙 > 0.7 s 면 경고. 2 완료 (클라우드, 12-17): 도면 좌표가 아닌 구간은 cleanup 의 미터 문턱(floaters 전부·see-through near/front_gap·huge max_axis)에 '단위/m' 를 곱한다. 단위 = walls.detect frame 의 m_per_unit, 없으면 section_frame 카메라 높이 스케일. 바닥을 못 찾으면 floaters·huge 를 건너뛰고 clean.json `skipped` 에 남긴다. 0.05·4.8 단위 테스트(같은 스플랫 제거). 1 의 S 완료 (클라우드, 12-17): register.json `registered` {images, frames, frac, pieces(sparse 아래 모델별 장수), pieces_10, split(10장 이상 모델 2개+ 이면서 쓴 모델이 다 못 품음)}; frac < `register.min_registered_frac`(0.7, 0 = 끔) 이거나 split 이면 register 로그 경고 + qa 게이트 `registration` false + `partly_registered` 목록(exhaustive·겹침·--rerun register 안내). README 문구도 "도면+경로가 있을 때". 4 의 S 완료 (클라우드, 12-17): 의존성 없는 `indoorgs/exif.py`(JPEG APP1 Model·FocalLength) → `pick_photos` 가 (모델, 초점거리 0.1 mm) 그룹이 2개 이상이면 경고 + 가장 큰 그룹만(EXIF 없는 사진은 유지). 가장 큰 그룹이 절반 미만이면 줌으로 보고 경고만. `extract.mixed_cameras: largest|all`, done.json `cameras`·`left_out.other_camera`. 4 의 M 완료 (클라우드, 12-17): 그룹이 2개 이상 남으면(all, 줌) done.json `camera_of`(프레임 → 그룹)·`camera_focal35` → register 가 feature_extractor 직후 `colmap/database.split_cameras` 로 DB 에 그룹별 카메라(시작 f = 35 mm 환산 / 36 × 긴 변, prior_focal_length 1; 없으면 공유값) + images.camera_id 재지정. revisit.read_pairs·assess(px 환산 초점)·fill backdrop colorize 도 이미지별 카메라로. **리뷰 후속 (클라우드 서브에이전트, pycolmap 4.2.1 로 재현)**: COLMAP 4.x DB 의 rigs·frames·frame_data 를 안 고쳐 incremental_mapping 이 `frame.HasDataId` 로 죽던 것(그룹 2개 이상 사진 폴더 정합 전부 실패) → 새 카메라마다 단일 센서 rig + frame 이동. 실제 pycolmap 으로 4장·카메라 2대 정합 확인(`test_split_cameras_real_colmap`, pycolmap 없으면 건너뜀), 고치기 전 실패 확인. EXIF 없는 다른 그룹은 prior_focal_length 0(추측값). 모델 id 표를 pycolmap params_info 로 확인(11·13·15·16 fx fy, 17 초점 없음). 남은 것: `coverage.cameras_from_model`(분석 도구)·pair_verify(영상 경로)는 첫 카메라. **PC 확인(데이터 있으면)**: 폰 두 배율 섞인 사진 폴더 정합. L(도면 없는 pair_verify)·8 대기
- 1 의 L 조각 잇기 → **실험용으로 넣음** (클라우드, 12-17 밤): `register.mode: self` 다시 넣고 `colmap/self_join.py` 추가. ① 1차 이웃 짝 mapper 는 `self_pass1/db_self.db` 사본(이웃 짝만, `keep_neighbor_pairs`)에서 — db.db 에 이전 실행의 먼 후보 짝이 5,286개 남아 있던 것 확인. ② 모델을 촬영 틈(>3프레임)·축척 튐(걸음 길이 중앙값 4배↑)에서 자름. 실패 seed 의 귀환 조각은 회전 구간 104–154 에서 축척이 10배 튀어 있었음. ③ 같은 사진 가진 조각은 카메라 회전→축척·이동 맞춤(직선 복도에서 중심점만 쓰면 굴림이 안 정해짐), 아니면 조각 사이 먼 짝 1500개를 따로 매칭해 3D 점 RANSAC Sim3. 반복 무늬는 스스로 일관된 가짜 변환(최다 인라이어 9,165)을 만들어서, 가설을 순서대로 보며 시간상 이웃 사진이 공간에서도 가깝고(continuity) 걸음 길이 비가 2.5배 안인 것만 받음. ④ stride 1 기본(`self_stride`; 3 이면 조각이 작아 못 이음). e2e 합성 v4 3 seed: s1 246장·틀림 0, s2 255장·틀림 0·순간이동 0·축척 1.046, **s0 244장·109장 틀림** — 이 seed 는 이웃 짝 모델이 6개로 깨졌고 그중 하나가 서서히 휨(회전 오차 135°→0°가 연속; 조각 안 검사로는 안 잡힘). 휨 검사(이웃 짝 E 행렬 회전 vs 모델 회전, 5프레임 중앙값 >3°)를 시험했으나 조각이 잘게 쪼개져 다른 seed 가 망가져서 뺌. 기본값(120장 틀림)보다 나쁜 경우는 없어서 실험 옵션으로 둠. 다음: 휜 조각은 겹치는 다른 조각과 같은 사진에서 어긋나는 것으로 판정하는 쪽(지금은 그 조각을 잇지 않기만 함).
- 1 의 L 시험 (클라우드, 12-17, 코드는 되돌림 — 안 넣음): 합성 복도 v4(261장)를 도면·동선 없이 기본값(sequential + loop_detection + mapper)으로 돌리면 seed 0·1 모두 255장 중 **120장이 Sim3 뒤 1 m 넘게 틀림**(가짜 재방문 짝 280/4,710, 접힘) → 도면 없는 영상의 접힘은 실제 문제로 확인. 시험한 안 `register.mode: self` = 이웃 짝만 mapper(1차) → 카메라 높이로 미터·수평 → poses.json → 기존 external 흐름(먼 짝 후보·회전 검증·고정 자세 삼각측량·BA). 결과: 1차가 갔다 오는 두 다리로 쪼개짐(stride 3: 43/41장, stride 1: 142/133장) → 가장 큰 조각만 씀. seed 0: 170장·틀림 0·축척 0.975, **seed 1·2: 142~143장·35~36장 틀림·순간이동 15·회전 중앙 10°** → 3번 중 1번만 깨끗해서 넣지 않음. 다음 안: 조각 잇기(조각 사이 짝들의 상대 Sim3 를 RANSAC 으로, 가짜 짝은 서로 안 맞음) + 1차 조각 자체 검사. 스크립트 `scratchpad/selfpv/run.py`(지워질 수 있음, e2e_v4 colmap_shim 사용).
- 1 [일반화·높음] 도면 없는 경로는 순정 COLMAP mapper 1회, 일부만 정합돼도 성공 — `stages/register.py:533-535,764,1238,1386,273-284`, `stages/qa.py:62-101`. 흰 벽·순서 없는 사진에서 모델이 쪼개지면 가장 큰 조각(예 600장 중 120장)으로 끝까지 가고 qa ok. → S: 등록 비율 < `register.min_registered_frac`(0.7) 이거나 모델 2개 이상이면 조각별 장수를 로그·report·qa 게이트에, exhaustive·구간 분할 안내. README "Robust registration for white walls" 는 "도면+경로가 있을 때" 로. L: 1차 자세를 자기 prior 로 쓰는 도면 없는 pair_verify.
- 2 [일반화·높음, 실행 확인] cleanup(floaters) 이 도면 없는 구간에서 미터 상수를 COLMAP 임의 단위에 그대로 — `stages/snap.py:350-358`, `walls/cleanup.py:417-424` (cam_radius 0.2, cluster_voxel 0.10, iso_voxel 0.05, iso_m 0.15, big_min 0.05). 합성 복도: 1 단위 = 4.8 m 면 6.5% 제거(카메라 주변 0.96 m 구가 벽·바닥을 팜), 0.05 m 면 100% 제거. → `in_plan` 아니면 `auto_place.section_frame` scale 로 문턱을 나눠 넘김, 단위 못 구하면 camera·detached 끔, 0.05×·5× 단위 테스트.
- 3 [일반화·중간, 실행 확인] diagnose 가 사진 세트의 정상 사진을 순간이동·회전 점프·excursion 으로 제외(서서 돌려 찍기 17%, 사진 산책 11%) — `stages/diagnose.py:519-536`. → **완료(PC)**: `frames/done.json` source "images" 면 세 규칙은 경고만.
- 4 [일반화·중간] 구간당 카메라 1대 강제 — `stages/register.py:715` (`--ImageReader.single_camera 1`), `stages/extract.py:370`, `stages/fill.py:102`. 폰 0.5×+1× 섞기·폰 두 대면 내부 파라미터 공유로 정합이 깨지는데 경고 없음. → S: `pick_photos` 에서 EXIF FocalLength·Model 그룹 2개 이상이면 경고 + 가장 큰 그룹만. M: 그룹별 카메라.
- 5 [일반화·중하] `extract.max_frames 1100`(영상 기본값)이 사진 폴더에도 적용 — `stages/extract.py:378-381,470`. 사진 3,000장 중 1,900장이 로그 한 줄로 빠짐. → 사진은 기본 상한 없음 또는 `extract.max_photos`, check·report 에 "N장 중 M장".
- 6 [일반화·낮음] 긴 영상 하나는 경고 없이 성기게 — `stages/extract.py:105` (40분 영상 간격 중앙 2.17 s). → 간격 중앙 > 0.7 s 면 "영상을 나누거나 max_frames 올리기" 경고.
- 7 [일반화·낮음] 사진 폴더에서 바닥을 못 찾으면 스케일이 프레임 간격 0.08 m 가정 — `colmap/auto_place.py:50-53`, `colmap/scale_cue.py` STEP_GUESS. 사진 간격 0.5 m 면 6배 작게. → source images 면 ROOM_GUESS 2.8 대체 + "스케일 불확실, scale.known_length" 경고.
- 8 → 완료 (클라우드, 12-17): `known_length.is_corridor(name, planes, xy)` 는 면이 있으면 모양으로(마주 보는 벽 쌍 길이 ≥ 2.5 × 폭), 없을 때만 이름. `placement` 복도 후보에 도면 방 종횡비 ≥ 2.5(`room_aspect`) 추가. **PC 확인**: 도면 있는 기존 프로젝트 merge 결과(room_hint 배치)가 그대로인지
- 8 [일반화·낮음] 구간 이름으로 복도 판정("corr", "복도", "hall") — `colmap/known_length.py:217`, `placement.py:327-328`. → plan room kind 나 종횡비로.

### P13. 측정·대조군 바로잡기 (Fable 진단, 12-17 09:00)
- 상태: 1 완료 (PC, 12-17 10:30) → RESULT_PREP '공정 비교'. 무시드 v12 는 PSNR 같고 벽 비침 16.2/12.7% (도면 시드 일반 점 v0 4.8/6.6%). 검출 시드 v11 은 도면 면 자로도 v0 이상, v12 보다 크게 나음. 2 완료 (클라우드, 12-17): `measure.py --support 5` (± `--support-band 0.06`) — 새 시점·VR 비침을 SfM 점(track 있는 것만, 벽 seed 제외) 5개 이상 있는 칸만 센다. 학습 시점 비침은 그대로. 결과 json 에 `support`. 3 대기
- 1 [PC] 진짜 무시드 대조군: `walls.seed: false` 로 data_clean 학습(v12_noseed). 지금까지 exp_prep 의 "기준선"은 모두 도면 시드 38,021개를 일반 점으로 넣은 data_seed 학습이었다.
- 2 [S, 클라우드 또는 PC] `experiments/seethrough/measure.py` 에 칸 필터: SfM 근거가 있는 칸(면 ±6 cm 안 점 5개 이상)만 센다. 도면 면 전체 % 는 허공 칸(복도 48%) 때문에 시드를 깐 쪽이 무조건 유리하다. 이후 비교는 이 필터 + 한 가지 면 집합으로.
- 3 [M, 클라우드] 검출 시드: 바닥·천장은 SfM 점이 드문 칸에만, 바닥은 구간별 맞춤 또는 주변 SfM 높이에 스냅(corr1_2 에서 2.6 cm 뜸). 의심 면(시드 0, 세 런 모두 60~77% 비침) 점검.
- 4 → 완료 (클라우드, 12-17): `Stage.stale_settings`; register 가 'already done (skipped)' 일 때 register.json 과 현재 extract/match/mapper_args·matcher·camera_model·pass2_mapper 를 비교해 다르면 'settings changed … indoorgs run --rerun register' 경고. 다른 단계는 아직 없음
- 4 [S, 클라우드, UX] 설정을 바꿔도 단계가 다시 안 돈다: `Stage.is_done` 은 결과 폴더만 보므로 register.extract_args·match_args·mapper_args·pass2_mapper 를 바꾼 뒤 `indoorgs run` 은 'already done (skipped)' 로 끝난다(옵션 비교는 run() 안에서만, 즉 `--rerun register` 때만). 최소: status/run 이 register.json 의 mode·태그와 현재 설정이 다르면 '설정이 바뀜 → --rerun register' 경고. (PC 12-17 09:03 에 exp_map ratio13 에서 겪음)
- 참고: P8-1 mapper 실험(ratio 1.3) 은 plain 경로라 옵션이 COLMAP 에 안 갔다 → 같은 설정 2회 측정이 됨(8,258 초 / 1,050장 대 8,835 초 / 1,051장 = 실행 간 차이 7%). 8645389 에서 plain·대체 경로에도 전달하도록 고침. 다시 돌릴지는 P8-1 에서 결정.

### P12. 도면 없는 flat_seed 의 불투명도 0.6 (Fable, 12-17 08:40)
- 상태: 완료 (PC, 12-17 09:10) → RESULT_PREP '도면 없는 flat_seed 와 측정 착시'. v11: PSNR 25.840, 반투명 69.0%, 검출 면 기준 비침 v10 과 같음 → 화질 대가 없이 유지. 도면 면 기준 v10 악화는 착시(기준선도 도면 시드로 학습, 도면 면 48% 가 허공). 후보 기본값: 검출 경로 flat_seed_opacity 0.6
- v10(walls.detect auto + flat_seed) 은 PSNR 25.760, 반투명 76.8% 로 v3(도면 면) 보다 나쁨. 확인: seed 배율 버그 없음(미터로 간격 0.08·두께 0.005 그대로), 단 모델 단위로 촘촘해서 seed 57,633 개(v3 38,021).
- **v10 도면 면 기준 비침 (12-17 08:40, CPU): 기준선보다 나쁨.** 새 시점 벽/바닥/천장 v10 35.71 / 29.07 / 34.33 %, 기준선 18.15 / 13.62 / 27.67, v3 3.13 / 1.63 / 5.94. VR <0.5 벽 v10 51.6, 기준선 29.57, v3 10.27. 도면 면과 4 cm 차이인 벽(corr1_1:w0) 에서도 v10 23.8 > 기준선 13.6. seed 방향(얇은 축 = 법선)·좌표(카메라 위치 같음)는 정상. 원인 진단 중(Fable, CPU).
- 실험: v10 과 같고 `flat_seed_opacity` 0.9 → 0.6 만. 통과(도면 면으로 측정, 셋 모두): PSNR ≥ 25.81, 반투명 ≤ 71%, VR <0.5 벽 ≤ 15% → detect 경로 기본값 0.6, room5 로. PSNR·반투명이 v10 수준이면 원인은 면 위치·개수 → SfM 점 지지가 있는 곳만 seed. 비침만 15% 초과면 0.9 유지, 면 정확도(P10) 먼저.

### P11. 저장소 검토 3회차: 최근 24시간 변경분 견고성 (Fable, 12-17 07:00)
- 상태: 1·2·3 완료 (PC, 12-17 07:20, 테스트 724 통과, 새 테스트 2개는 고치기 전 코드에서 실패 확인). 4·5 완료 (클라우드, 12-17): 4 는 사진 폴더 = frames 이거나 그 안일 때만 거부, 5 는 점 < 4 면 ValueError(stage 실패 메시지). 없는 사진 파일은 FileNotFoundError 가 OSError 라 이미 stage 실패 메시지로 나옴
- 1 [높음, 확인] `eval_list: auto` 가 c1_/c2_ 접두사 이름에서 평가 고정을 잃음 — `trainers/evalsplit.py:73-76` (0e7169a). 접두사를 버린 번호가 c1·c2 사이에 겹쳐 "번호 충돌 → 이름순" 으로 넘어갔다.
  **영향: 12-17 03:30 이후 PC 실행(v7 sor_beta 2.0, v8 exposure luma, v9 round)은 평가 사진이 이전 실행과 35/268 장만 같다.** → 충돌 판정을 (접두사, 번호) 쌍으로 고침. 고친 코드는 corridor12 에서 예전 268장과 똑같이 고른다. v7·v8·v9 는 다시 돌린다.
- 2 [중간, 확인] 평가 사진이 자리 부족으로 빠지면(eval_dropped ≥ 1) `remove_images` 가 track 없는 벽 seed 점을 전부 지움 — `colmap/model.py:272`. 기준선만 seed 를 잃어 비교가 치우친다. → 원래 track 이 없던 점은 유지. (exp_prep 실행은 모두 dropped 0 이라 아직 영향 없음)
- 3 [중간, 추론] `register.mapper_args` 를 바꿔도 mapper.done 이 유효로 남아 예전 결과 재사용 — `stages/register.py:578-580,981`. → register.json 태그에 넣고 바뀌면 2차부터 다시.
  남은 것: pass 1 실패 뒤 대체 mapper(`:918`)·plain 경로(`:2482`)·global 에는 mapper_args 가 안 가고 경고도 없음. → 완료 (클라우드, 12-17): 대체 mapper·plain mapper·plain prior mapper 에도 전달, global 일 때는 '증분 mapper 용' 안내 로그. 단 plain 경로는 mapper.done 태그 비교가 없다
- 4 [낮음] 사진 폴더가 작업 폴더의 상위이면 extract 가 거부(`stages/extract.py:460`, `colmap/runner.py` overlaps 가 양방향 포함을 겹침으로 봄; 메시지도 반대로 읽힘). → `folder == frames or folder.is_relative_to(frames)` 만 막기.
- 5 [낮음, 확인] prep 극단 입력: 점 0개 + flat_seed 는 `prep.py:350` IndexError 가 traceback 으로(train.py:240 은 OSError/ValueError 만 잡음), 모델에 있는데 파일이 없는 사진은 exposure/sor 켜면 FileNotFoundError.

### P4. 저장소 검토 1회차 (Fable, 12-17 03:10, 읽기 전용, 테스트 687 통과/9 실패)
보안: shell=True·os.system 없음, GUI 는 127.0.0.1+Origin+경로 검사. 큰 문제 없음. 나머지 발견(크기 S/M/L):
- 상태: ★2·★3 완료 (PC, 12-17 03:25, 테스트 698 통과). 6·8·11·12 완료 (클라우드, 12-17: init --video/--images, run 이 도구부터 확인, build/ 추적 해제, shim 을 패키지 안으로, 숫자가 겹치는 이름은 이름 순, _tmp 표시 확인, 구간 경계에서 밝기 이웃 항 끊음). 4(EXIF 보존 부분)·10 완료 (클라우드: JPEG 그대로 복사, 시간·디스크 추정을 해상도·GPU 에 맞춤). ★1 완료 (클라우드: 모델 단위를 카메라 간격으로 먼저 대략 맞춘 뒤 바닥 탐색, 0.05·30배 테스트; auto_place·merge·placement 공통). 나머지 대기
- ★1 [일반화, M] 도면 없는 배치의 스케일 측정이 COLMAP 단위에 따라 틀림: `colmap/auto_place.py` section_frame, `colmap/scale_cue.py:28-30,95-100`.
  바닥 탐색 0.42~5.6·MAX_R 8·BIN 0.02 가 미터 기준이라 모델 단위 0.37~3배일 때만 camera height 로 맞고 나머지는 camera step(0.08 m 가정) 대체. → 측정 전 카메라 간격으로 대략 정규화, 0.05~30배 테스트.
- ★2 [테스트, S] 완료: 도구 깔린 PC 에서 tools_detect·lingbot 테스트 9개 실패 → env 를 넘기면 그 env 만 씀, CLI 테스트는 기계의 도구 폴더를 가림.
- ★3 [첫 사용, S] 완료: 구간 1개면 link/joint 안 돌아 최종이 merged/building.ply → `run` 끝에 `final PLY:` 출력, README·QUICKSTART 에 명시.
- 4 [일반화, M] 사진 입력: jpg/png 만(HEIC 없음), 하위 폴더 안 봄, 다른 크기 사진 조용히 빠짐, 전부 JPEG q95 재저장(EXIF 초점거리 소실) — `stages/extract.py:341,361-376,383-387`.
- 5 [일반화, M] gimbal_level true·카메라 높이 1.4·한 층 가정이 기본값 — `config.py:132`, `auto_place.py:34`. 바닥 RANSAC 법선과 교차 확인, 5° 넘으면 경고.
- 6 [첫 사용, S] init 템플릿에 `D:/capture/1.MP4`, run 이 도구 경로를 추출 뒤에야 확인, `video: ""` 가 check 에서 ok — `cli.py:36-38,115,197-213`. → `init --videos/--images`, run 시작 때 check 먼저.
- 7 [첫 사용, M] 옵션 설명이 한국어뿐(CONTRACT 83KB, USAGE). config.py 주석에서 영어 docs/OPTIONS.md 자동 생성.
- 8 [패키징, M] `build/lib/` 104개가 git 에 있고 src 보다 오래됨, .gitignore 에 build/·target/ 없음, LingBot shim·테스트가 패키지 밖 experiments/ 에 의존(wheel 에서 빠짐).
- 9 [라이선스, S] NOTICE 의 splat-repair 라이선스 출처 커밋 확인, three.js CDN 에서 SRI 없이 로드(오프라인 불가), opencv-python(FFmpeg LGPL) 등 의존 라이선스 표 없음, init 이 비상용 LingBot 경로를 자동 기입 → `--with-lingbot` 일 때만.
- 10 [일반화, S] preflight 시간·디스크 추정이 5090·4K 값이고 그 값으로 실행을 막음(1080p 는 디스크 약 10배 과대) — `preflight.py:16-28`, `cli.py:207-208`; gpu.py 는 nvidia-smi 만.
- 11 [정확성, S] eval_list auto: `f_` 이름이 아니면 마지막 숫자 묶음 → `IMG_0001_v2.jpg` 류는 전부 같은 번호, "no eval images" — `trainers/evalsplit.py:46-53`. 숫자가 구별 안 되면 이름 정렬 순위 사용.
- 12 [안전, S] prep `<out>_tmp` 를 표시 확인 없이 rmtree(`prep.py:408-410`), joint exposure 의 이웃 밝기 항이 구간 경계에도 걸림(`prep.py:152-154`).
- 공개 데이터 실험 제안: (a) 공개 긴 워크스루를 겹치는 구간 3~4개로 잘라 도면 없이 조립, 전체 COLMAP 과 ATE·PSNR 비교 (b) 폰으로 찍은 두 번째 건물(짐벌·도면 없음) (c) Mip-NeRF360 room·Deep Blending playroom 에서 순정 Brush 대 flat_seed+cleanup(Q3 먼저).

## 완료 기록
