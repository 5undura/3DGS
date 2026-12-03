# LingBot 초기값 정합 시험 (두 번째 5090 PC)

복도 1 을 `register.mode: external`(LingBot-Map 2.0 위치를 초기값으로 → 원본 해상도 삼각측량·번들 조정·재방문 보정)로 정합해서,
COLMAP 정합(2차, 3시간 7분)과 시간·정확도를 비교한다. 좋으면 2,500장 같은 큰 실행의 정합 시간을 크게 줄일 수 있다.
LingBot 은 비상업 라이선스(CC BY-NC 4.0): 학교 연구만.

## 0. 준비 (실습실 PC → 드라이브, 사용자 + 실습실 PC Claude)
실습실 PC 는 2,500장 실행 중이라 **GPU 는 안 쓰고 압축만** 한다.
1. 실습실 PC Claude 에게: "`C:\3DGS\hall_c12_run2` 에서 복도 1 시험용 zip 을 만들어 줘. 원본은 건드리지 말고 `C:\3DGS\ext_c1.zip` 으로.
   넣을 것: `project.yaml`, `floorplan\`, `sections\corridor1\` 의 `frames\`, `path.json`, `priors.json`, `scope.json`(있으면),
   `colmap\register.json`(비교용), `data\sparse\0`(COLMAP 2차 결과, 비교용) + `C:\3DGS\lingbot\out_corridor1\` 전체.
   학습 결과·db.db 는 빼."
2. 사용자가 `ext_c1.zip` 을 드라이브 `3DGS/2_정합데이터/5차_IndoorGS_5090/` 에 올림 (브라우저 또는 드라이브 앱).

## 할 일 (두 번째 PC 의 Claude Code 용)
답변은 한국어로 짧게. 원본·받은 파일은 지우지 않는다. 시스템 설치는 먼저 물어본다.

1. **받기.** 드라이브 `3DGS/2_정합데이터/5차_IndoorGS_5090/ext_c1.zip`. 직접 못 받으면 사용자에게 브라우저로 받아 달라고 하고 기다린다.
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
