# LingBot-Map 1.0 실제 실행 확인 (PC, 2026-12-20 준비)

목적: 클라우드에서 가짜 도구로만 시험한 1.0 연결(`src/indoorgs/lingbot_v1.py`)을 실제 GPU 에서 확인.
원본 프로젝트는 건드리지 않음: 복도 1 정합 사본을 새 폴더에 만들어서 씀. 결과는 이 파일 아래 "결과" 에 적고 커밋.

## 1. 설치 (전역 pip 아님, 새 폴더 C:\3DGS\lingbot1)

```
git clone https://github.com/Robbyant/lingbot-map C:\3DGS\lingbot1\lingbot-map
py -3.11 -m venv C:\3DGS\lingbot1\.venv
set PY=C:\3DGS\lingbot1\.venv\Scripts\python
%PY% -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
%PY% -m pip install -e C:\3DGS\lingbot1\lingbot-map
%PY% -m pip install -e "C:\3DGS\lingbot1\lingbot-map[vis]"
%PY% -m pip install "huggingface_hub>=0.25"
C:\3DGS\lingbot1\.venv\Scripts\huggingface-cli download robbyant/lingbot-map lingbot-map.pt --local-dir C:\3DGS\lingbot1\lingbot-map\checkpoints
%PY% C:\3DGS\lingbot1\lingbot-map\demo_render\batch_demo.py --help > C:\3DGS\lingbot1\batch_demo_help.txt
```

- 학교망 SSL 오류면 pip 에 `--use-feature=truststore` (2.0 때와 같음).
- `batch_demo_help.txt` 에 `--input_folder --output_folder --model_path --image_extension --mode --keyframe_interval
  --no_render --save_predictions --use_sdpa` 가 다 있는지 확인. 없거나 이름이 다르면 거기서 멈추고 help 파일을 커밋.

## 2. 사본 프로젝트

```
robocopy C:\3DGS\ext_c1 C:\3DGS\ext_c1_v1 /E /XD train
```

`C:\3DGS\ext_c1_v1\project.yaml` 의 `tools:` 에 추가:

```yaml
  lingbot_version: 1
  lingbot1_python: C:/3DGS/lingbot1/.venv/Scripts/python.exe
  lingbot1_repo: C:/3DGS/lingbot1/lingbot-map
  lingbot1_checkpoint: C:/3DGS/lingbot1/lingbot-map/checkpoints/lingbot-map.pt
```

## 3. 실행 (10분 넘을 수 있으니 로그로)

```
indoorgs check C:\3DGS\ext_c1_v1 --trust            # "version : 1.0 will be used" 와 Apache-2.0 이 보여야 함
indoorgs run C:\3DGS\ext_c1_v1 --section corridor1 --rerun poses --until diagnose > C:\3DGS\ext_c1_v1\v1_run.log 2>&1
```

돌리는 동안 다른 창에서 `nvidia-smi -l 10 > C:\3DGS\ext_c1_v1\gpu.log` (최대 메모리 확인용, 끝나면 Ctrl+C).
8 GB(3060 Ti)에서 메모리 부족이면 project.yaml `register.lingbot_args: ["--num_scale_frames", "2"]` 넣고 다시.

## 4. 적어 줄 것

- check 출력의 LingBot 부분
- 걸린 시간, 최대 GPU 메모리, `external\lingbot\raw` 크기
- `sections\corridor1\register.json` 의 등록 장수·재투영 오차, 2.0 결과(`C:\3DGS\ext_c1`)와 비교
  (`python experiments\lingbot\compare_poses.py` 로 궤적 비교가 되면 그것도)
- 오류가 나면 `v1_run.log` 마지막 50줄

## 결과

(PC 에서 채움)
