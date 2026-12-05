# 사진 절반 실험 (두 번째 5090 PC)

복도 1을 사진 510장으로 학습해서, 이미 있는 1,020장 결과와 빈 곳을 비교한다.
사진을 줄였을 때 빈 곳이 눈에 띄게 늘면 사진 수가 원인 중 하나라는 근거가 된다.

| | 기준 (2차 복도 1) | 이번 실험 |
|---|---|---|
| 사진 | 1,020장 | 510장 (한 장씩 건너뜀) |
| 시작 점 | 706,678개 | 527,364개 (사진을 빼면서 같이 줄어듦) |
| 카메라 위치 | 2차 정합 | 같음 |
| 학습 설정 | 80,000회, 300만, SH2, 1920 | 같음 |
| 스플랫 | 300만 | 300만 |
| 반투명 | 48.5% | 46.0% |
| 시간 | 22분 | 23.4분 |

결과: [RESULT_EXP_HALF.md](RESULT_EXP_HALF.md) (12-03, 두 번째 5090 PC).

## 할 일 (Claude Code 용)

답변은 한국어로 짧게. 사진 수 말고 다른 설정은 바꾸지 않는다. 시스템 설치(드라이버 등)는 먼저 물어본다.

1. **파일 받기.** 구글 드라이브 `3DGS/2_정합데이터/5차_사진절반_510장/1_사진절반_정합.zip` (2.1GB, 받아서 풀기).
   직접 받을 수 없으면 사용자에게 브라우저로 받아 달라고 하고 기다린다.
   데이터와 LichtFeld 실행 파일이 같이 들어 있어 따로 빌드할 것은 없다.

2. **풀기.** `C:\3DGS` 가 없으면 만든다. `C:\3DGS\exp_half` 가 이미 있으면 덮어쓰지 말고 물어본다.

   ```powershell
   tar -xf <받은 zip 경로> -C C:\3DGS
   ```

3. **확인.** `nvidia-smi` 로 GPU를 쓰는 다른 작업이 있으면 끄지 말고 물어본다. 빈 디스크 15GB 이상.

4. **짧은 시험** (1분 안팎). `exit=0` 이 아니면 본 학습을 하지 말고 `C:\3DGS\exp_half\test` 의
   `train_log.txt`, `train_err.txt` 내용을 알린다.

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File C:\3DGS\exp_half\run.ps1 -Iter 500 -Name test
   ```

5. **본 학습** (백그라운드로, 20분 안팎 예상). 로그는 `C:\3DGS\exp_half\out_half\train_log.txt`.

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File C:\3DGS\exp_half\run.ps1
   ```

6. **알릴 것.** `out_half\result.txt` 내용, 로그의 `Final splats` 숫자, `splat_80000.ply` 경로와 크기.
   결과 파일은 지우지 않는다.

7. **결과 올리기 (사용자).** PLY를 드라이브 `3DGS/3_학습결과/5차_사진절반_510장/` 에 `1_LichtFeld_default_510장.ply` 로 (예전 이름 `1_half.ply`) 올린다.
   비교와 `3_train/README.md` 기록은 실습실 PC에서 한다.

압축을 푼 폴더에서 시험 학습(500회)이 되는 것은 실습실 PC에서만 확인했다. 다른 PC에서는 4번이 첫 확인이다.
