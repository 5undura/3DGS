# LingBot 초기값 정합 시험 (두 번째 5090 PC)

복도 1 을 `register.mode: external`(LingBot-Map 2.0 위치를 초기값으로 → 원본 해상도 삼각측량·번들 조정·재방문 보정)로 정합해서,
COLMAP 정합(2차, 3시간 7분)과 시간·정확도를 비교한다. 좋으면 2,500장 같은 큰 실행의 정합 시간을 크게 줄일 수 있다.
LingBot 은 비상업 라이선스(CC BY-NC 4.0): 학교 연구만.

> **12-04 뒤**: `tools.lingbot_python`·`lingbot_repo`·`lingbot_checkpoint` 를 project.yaml 에 적으면(`indoorgs init` 이 `C:\3DGS\lingbot` 에서 찾아 줌)
> LingBot 을 따로 안 돌려도 됨: `register: {mode: external}` 만 두면 `poses` 단계가 자동으로 돌려 `sections\<구간>\external\lingbot` 에 쓰고 정합이 읽음
> (`external_poses` 는 비워 둘 것. 적으면 그 결과를 쓰고 자동 실행은 안 함). 아래 3번의 `external_poses` 는 그 전 방식. `indoorgs check` 로 LingBot 점검.

## 0. 준비 (12-04 끝남)
- PC A(2,500장 실행 중)는 작은 파일만: 드라이브 `3DGS/2_정합데이터/5차_LingBot/1_external입력_small/` (162 MB) —
  project.yaml, floorplan, `sections\corridor1` 의 path.json·priors.json·frames\done.json, 비교용 colmap\register.json·data\sparse\0.
- 사진(1,100장)과 LingBot 결과는 PC B 가 직접 만듦: 영상 드라이브 `1_촬영영상/5차/1.MP4` → 같은 설정으로 추출(약 15분, 받은 done.json 과 비교) → LingBot(약 5분).

## 할 일 (두 번째 PC 의 Claude Code 용)
답변은 한국어로 짧게. 원본·받은 파일은 지우지 않는다. 시스템 설치는 먼저 물어본다.

1. **받기.** 드라이브 `3DGS/2_정합데이터/5차_LingBot/` 의 `ext_c1.zip` (지금은 드라이브에 없음, 작은 사본 `1_external입력_small/` 만 있음). 직접 못 받으면 사용자에게 브라우저로 받아 달라고 하고 기다린다.
   `C:\3DGS\ext_c1` 에 푼다 (이미 있으면 물어본다).
2. **도구.** 저장소 `indoorgs` 브랜치 `git pull` → `indoorgs\windows\install.bat`. COLMAP 4.2.1 CUDA 가 없으면 받아서 압축만 풀기,
   LichtFeld 는 `exp_half` zip 에 든 것 사용. pip 가 SSL 인증서 오류면 **검사를 끄지 말고** `python -m pip install --use-feature=truststore ...`
   (Windows 인증서 저장소)부터. 안 되면 물어본다.
3. **경로 고치기.** `ext_c1\project.yaml` 의 영상·도구 경로를 이 PC 에 맞게 (영상은 없어도 됨: 프레임이 이미 있으면 추출은 건너뜀,
   `frames\done.json` 확인). 그리고:
   ```yaml
   register: {mode: external, external_poses: C:/3DGS/ext_c1/lingbot/out_corridor1}
   train: {trainer: lichtfeld, preset: default, eval_split: true}
   ```
4. **정합.** `indoorgs run C:\3DGS\ext_c1 --section corridor1 --until diagnose` 백그라운드, 로그 파일, 30분마다 진행 보고.
5. **비교** (`experiments/lingbot/compare_poses.py --lingbot ... --colmap <ext 결과> ` 와 `--colmap <zip 의 data\sparse\0>` 둘 다):
   정합 시간, 등록 장수, 진단(순간이동·회전 튐·재방문 일관성), 동선 잔차, COLMAP 2차와의 위치·회전 차.
6. 좋으면 `--until merge` 로 학습(LichtFeld)까지: PSNR·반투명·시간. 3D 로 이중상·부유물 확인.
7. 결과를 `3_train/README.md` 표와 `experiments/lingbot/README.md` 4절에 기록, 커밋·푸시 (작성자 5undura, 서명 줄 없이).

## 2차 시험 (12-04, LingBot 튐 정리 + 진단 보강 뒤): 복도 1 다시 + 복도 2
고친 것: `register.external_clean`(LingBot 위치가 앞뒤와 튀는 짧은 구간은 앞뒤로 보간, 긴 구간은 믿지 않고 나중에 따로 붙임),
진단의 "갔다 온 구간" 검사(`colmap/excursion.py`, 잡히면 앞뒤 프레임 재정합 → 못 고치면 뺌). 합성: 틀린 사진 81 → 0장. `experiments/lingbot/RESULTS_fix.md`.

### PC A (2,500장 실행은 건드리지 않음)
`C:\3DGS\hall_c12_run2` 에서 복도 2 도 같은 구성으로 `C:\3DGS\ext_c2_small.zip`
(project.yaml, floorplan\, `sections\corridor2\` 의 path.json·priors.json·scope.json·frames\done.json, colmap\register.json, data\sparse\0)
→ 드라이브 `3DGS/2_정합데이터/5차_LingBot/` 에 (Drive 앱이 있으면 복사, 없으면 사용자가 올림).

### PC B
1. `git pull`. **복도 1 다시**: `C:\3DGS\ext_c1` 은 그대로 두고 사본 `C:\3DGS\ext_c1_v2` 에서 `indoorgs run ... --section corridor1 --rerun register --until diagnose`
   (설정이 바뀌어 매칭은 그대로, 초기 모델부터 약 30분). 확인: 로그 "바깥 자세 고치기"에 #612 근처, 보간 구간 수(LingBot 회전 튐 153곳 대부분은 구간으로 안 묶여야 함),
   `compare_poses.py` 로 COLMAP 2차와 #612~618 차이 (목표 cm·1° 안). 좋으면 학습까지: 평가 사진 #612 PSNR(전 17.3 dB)과 전체 PSNR·반투명.
2. **복도 2**: `ext_c2_small.zip` → `C:\3DGS\ext_c2`, 영상 드라이브 `1_촬영영상/5차/2.MP4`, 1차 시험과 같은 순서(추출 → 받은 done.json 과 비교 → LingBot → external → 비교 → 학습).
   확인: LingBot 이 90° 다르게 낸 구간이 `register.json` `external.uncertain` 으로 잡히고 그 사진들이 다시 붙는지, 진단 재방문 일관성 (#650~699 ↔ #750~799 55 cm 묶음이 남는지).
3. 결과를 `3_train/README.md` 표와 `experiments/lingbot/README.md` 에 기록, 커밋·푸시.

### 결과 (12-04)
- 복도 1 다시: `experiments/lingbot/README.md` 6절 (910장으로 줄어 학습 안 함).
- 복도 2: zip 대신 실습실 PC 에서 `hall_c12_run2` → `C:\3DGS\ext_c2` 복사로 바로 함. `experiments/lingbot/README.md` **8절**.
  정합+진단 67분(2차 3시간 59분), 1051장 → 진단 뒤 1005장, 재방문 0.96 px. uncertain 0장: 90° 차는 **COLMAP 2차의 #1~262 오류**였음.
  55 cm 묶음은 닮은 곳 오매칭으로 빠짐. 보간한 고개 돌림 구간 47장이 25~46° 틀린 채 남아 **학습 안 함**.
- 2차 고침 (`external_clean` 기본 끔 + 가드) 로 복도 2 다시 (`C:\3DGS\ext_c2_v3`): `experiments/lingbot/README.md` **11절**.
  1098장 → 진단 뒤 1096장, 고개 돌림 67장이 2차와 6 mm·0.18° 안, 가드 0장, LichtFeld 27.47 dB / 반투명 48.5% (평가 137장, <20 dB 0장).
