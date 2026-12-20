# IndoorGS 사용법 (Windows)

**요약**: `windows\install.bat` 한 번 → `windows\new_project.bat` 로 프로젝트 만들기 → `windows\IndoorGS.bat` 로 화면 열기 → 대피도 사진·영상을 화면에 끌어다 놓기 → 걸어간 길 그리기 → **Build**(만들기) → **View result**(완성본 보기).
화면(GUI)은 영어로만 나옵니다. 이 문서는 화면에 보이는 영어 이름을 **굵게** 그대로 적고 뜻을 괄호에 붙입니다.
터미널 없이 더블클릭만으로 됩니다 (COLMAP·Brush 받기도 `windows\get_tools.bat`). 실제 데이터 검증: 한 건물(두 번 촬영), Windows + RTX 5090/5070 (`docs/TECH_REPORT.md`). 영어 안내: [QUICKSTART.md](QUICKSTART.md), 이 문서의 영어판: [USAGE_EN.md](USAGE_EN.md).
괄호 안의 `experiments/…/RESULTS*.md`·`docs/PC_CHECKLIST.md` 는 개발 저장소의 측정 기록이라 공개 저장소에는 없습니다 (근거 표시용).

## 1. 설치

먼저 있어야 하는 것 (IndoorGS 는 시스템에 아무것도 설치하지 않음. COLMAP·Brush 는 아래 `get-tools` 로 받아도 됨):
- Python 3.10 이상 (설치할 때 "Add python.exe to PATH" 체크)
- COLMAP 4.2.1 Windows CUDA 빌드 (`COLMAP.bat`). 검증된 버전은 4.2.1 뿐 (다른 버전은 옵션 이름이 다를 수 있어 `indoorgs check` 가 경고)
- Brush 0.3.0 (`brush_app.exe`) — 기본 학습기
- (선택) LichtFeld Studio v0.5.4.3 — 고화질, GPL, 별도 프로그램. 빌드 방법: https://github.com/MrNeRF/LichtFeld-Studio

그다음 패키지 폴더(`pyproject.toml` 이 있는 폴더)의 `windows\install.bat` 더블클릭.
- 그 폴더에 `.venv` (이 도구 전용 Python 환경)를 만들고 IndoorGS 와 필요한 패키지(GUI, DXF, scipy)를 그 안에만 설치. 예전 설치(`저장소\.venv`)가 있으면 그것을 계속 씀
- 다시 실행하면 `.venv` 는 그대로 두고 패키지만 갱신. 꼬이면 `.venv` 폴더를 지우고 다시 실행
- `.venv` 는 git 에 안 올라감 (GitHub Desktop 변경 목록에도 안 보임)

COLMAP·Brush 가 없으면: `windows\get_tools.bat` 더블클릭 한 번 (`.venv\Scripts\indoorgs.exe get-tools` 를 실행).
검증된 버전(COLMAP 4.2.1, Brush 0.3.0)을 받아 SHA256 을 확인하고 `C:\tools` 에 풂 (`docs/TOOLS_PIN.md`). 이미 있는 폴더는 건드리지 않음.

## 2. 새 프로젝트

`windows\new_project.bat` 더블클릭 → 이름 입력 (예: `my_building`).
- 이름만 쓰면 `%USERPROFILE%\IndoorGS_projects\<이름>`, 전체 경로(`D:\scan\my_building`)도 됨. **영문 경로 권장**
- COLMAP·Brush·LichtFeld 를 자동으로 찾아 `project.yaml` 에 적음. 찾는 곳: PATH, `C:\tools`, `%LOCALAPPDATA%`·`Program Files` 의 도구 이름 폴더, 환경 변수 `INDOORGS_TOOLS` 또는 bat 맨 위 `SEARCH` 폴더(깊이 4). 여러 개면 가장 최근 파일. 못 찾으면 `project.yaml` 에 `null` 로 남음
- 도구가 다른 곳에 있으면 메모장으로 `new_project.bat` 을 열어 맨 위 `SEARCH`·`PROJECTS` 를 고치면 됨

## 3. 영상 넣기

`new_project.bat` 이 메모장으로 `project.yaml` 을 엽니다. `sections:` 아래에 구간마다 이름과 영상:

```yaml
sections:
  - name: corridor1          # 영문·숫자·_·- (폴더 이름이 됨)
    video: D:/capture/corridor1.MP4
  - name: room_r101
    video: D:/capture/room_r101.MP4
train: {trainer: brush, preset: default}     # 고화질: trainer: lichtfeld
```
저장하고 메모장을 닫으면 `indoorgs check` 결과가 나옵니다 (도구·영상 있음/없음, 자동으로 찾은 다른 후보).
화면(아래 4절)에 영상 파일을 끌어다 놓아도 구간이 생깁니다 (영상은 프로젝트 `videos\` 에 복사, 원본은 그대로. 복사 없이 쓰려면 ☰ **Menu** > **Add video or photo folder in place…**, 또는 Layers 아래 **Use in place**).

**사진 폴더 (12-15)**: 영상 대신 `images: D:/capture/lobby_photos` (jpg/png, 걸은 순서 = 파일 이름 순). 크기·방향이 다른 사진은 빠짐 (전부 가로 또는 전부 세로로).
`init --images` 는 사진 폴더(300장 이하)면 `register: {matcher: exhaustive}` 를 알아서 적음. 그보다 많고 순서 없이 찍은 사진이면 직접 `exhaustive` (느림). `video`·`images` 의 상대 경로는 프로젝트 폴더 기준.

**도면 없이 (12-15, `merge.auto_place` 기본 켬)**: 구간마다 수평·바닥 z = 0·카메라 높이(기본 1.4 m, `register.route_free_camera_height`)로 크기를 맞추고,
둘째 구간부터 앞 구간에 영상 처음·끝 부분 사진을 맞춰 붙임. 그래서 **다음 영상은 앞 영상이 끝난 곳에서 시작해 몇 m 겹치게** 찍으면 됨.
못 붙은 구간은 옆에 두고 report 에 경고. 화면의 **Adjust position in the building**(건물 안 위치 손보기)은 도면이 있어야 나오므로, 도면이 없으면 `merged\layout.json` 에서 옮김: 그 구간 항목의 `matrix_4x4`(구간 -> 건물, 4×4, z 위; 마지막 열이 x, y, z 이동, 미터)를 고치고 `"source": "manual"` 로 바꾼 뒤 `indoorgs run <프로젝트>` (merge 가 수정을 알아챔; link 와 뒤 단계는 그 뒤에 다시 돔). 그 자리에 그대로 두니, 대충 놓았으면 `"pin": false` 를 더해 이음부 사진 맞춤이 다듬게 함. 실제 영상으로는 아직 시험 전 (합성 데이터만).

학습기 옵션 덧붙이기 (`train.extra_args`, 이름은 `--help` 로 확인한 것만): 예 `train: {trainer: lichtfeld, extra_args: ["--bg-mode=random"]}` — 같은 이름 기본 옵션(`--bg-mode=modulation`)은 빠지고 이게 씀.

LichtFeld 설정 키 바꾸기 (`train.lichtfeld_overrides`, 12-05): 예 `train: {trainer: lichtfeld, lichtfeld_overrides: {opacity_decay: 0}}`.
CLI 옵션이 없는 키(`opacity_decay` 등)는 `--config` json 으로만 바뀌는데, json 에 필수 12키가 없으면 "key 'iterations' not found" 로 멈춤.
그래서 바탕 = `train.lichtfeld_template` (training_config.json 또는 그 폴더, 프로젝트 기준) 또는 이 구간(없으면 다른 구간)의 가장 최근 LichtFeld 실행의
`training_config.json` (평가 켠 실행 = `eval_split: true` 만 남음, overrides 로 돌린 실행은 바탕에서 뺌) 에서 적은 키만 바꿔 run 폴더 `lichtfeld_config.json` 에 쓰고 `--config=` 로 줌.
바탕에 없는 키는 오류, 명령 옵션이 정하는 키(`iterations` `max_cap` `sh_degree` `strategy` `bg_mode` `pose_opt` `enable_eval` 등)는 프리셋·`extra_args` 로.
명령줄 값 옵션이 json 보다 앞서고(v0.5.4.3 소스·PC 100회 시험), 켜기만 하는 옵션(`--pose-opt` `--eval` 등)은 만든 json 에서 명령과 맞춤. 바탕 설정이 없으면 학습 전에 멈춤 (설정만 뽑는 dry run 옵션 없음).
eval.json·stats.json 에 `lichtfeld_overrides` 기록. 비면(기본) 예전 그대로.
`opacity_decay: 0` 은 복도 1 (B3) 에서 PSNR −0.04, 반투명 46.9 → 45.0%, VR 벽 비침 <0.9 2.02 → 0.50%. **아직 기본 아님 — 복도 2 에서 한 번 더 확인 권장** (PC_CHECKLIST 1¹⁹⁄₃₂).

학습 프리셋:
- Brush `default` = 기준선(1920, 300만, SH2, 30,000회, 복도 1 약 36분), `fast` = 점검용 5,000회
- LichtFeld `default` = 복도 1 최고 설정(MRNF + 자세 보정, 80,000회, 약 91분), `quick` = 30,000회(약 42분), `fast` = 점검용

## 4. 화면 열기

`windows\IndoorGS.bat` 위에 프로젝트 폴더를 끌어다 놓기 (또는 더블클릭 후 폴더를 창에 끌어다 놓고 Enter).
브라우저에 로컬 화면(`http://127.0.0.1:8765/?token=…`)이 열립니다. 끄려면 검은 창을 닫기.
주소 끝의 token 은 같은 PC 의 다른 계정·프로그램이 화면을 조작하지 못하게 하는 열쇠. `indoorgs gui` 를 켤 때마다 새로 만들고 파일로 남기지 않음. 브라우저는 창을 닫을 때까지만 기억(세션 쿠키)하므로, GUI 를 다시 켜거나 브라우저를 다시 열면 검은 창에 찍힌 새 주소를 그대로 붙여넣기. 빌드·Trust·LingBot 검사 같은 쓰기 요청은 쿠키에 더해 화면이 직접 보내는 `X-IndoorGS-Token` 헤더도 있어야 받음. 한계: 브라우저 쿠키는 포트를 가리지 않아, 같은 브라우저로 연 다른 로컬 서버(127.0.0.1 의 다른 포트)도 이 쿠키를 받음(이번 실행 동안만 유효) → 모르는 로컬 웹 프로그램은 다른 브라우저로.
남이 만든 프로젝트 폴더(project.yaml 에 tools 경로가 적힌 것)를 처음 열면 위쪽 빨간 막대에 "This project runs these programs."(이 프로젝트가 실행할 프로그램) 목록이 뜨고, **Trust these programs** 를 누르기 전엔 빌드·LingBot 검사가 막힙니다(403). 이 PC 에서 `indoorgs init` 이나 GUI 새 프로젝트로 만든 폴더는 묻지 않음. 확인 기록은 프로젝트 밖 `~/.indoorgs/trusted.json`(폴더 + 경로 해시)이라 경로를 바꾸면 다시 묻습니다. 프로그램이 **프로젝트 폴더 안**(또는 네트워크 경로)에 있으면 "This program is inside the project folder you received" 상자를 따로 체크해야 Trust 버튼이 눌림. 명령줄도 같은 기록을 씀: `indoorgs check` 는 확인 안 된 프로젝트의 프로그램을 실행하지 않고(파일 존재만, 버전 확인 생략) 경로 목록과 `indoorgs check <폴더> --trust` 안내를 보여 줌. `indoorgs run` 은 터미널이면 y/N 을 묻고(폴더 안 프로그램은 y/N 한 번 더), 터미널이 없으면(스크립트·작업 스케줄러) `--trust` 없이는 exit 2 로 멈춤. `check` 는 프로젝트 폴더 밖을 가리키는 입력(영상·사진 폴더·import_model, merged/layout.json 의 ply, 외부 포즈)도 경고로 보여 줌.

### 한 화면 (포토샵처럼)
탭 없이 한 화면입니다. 왼쪽 위 안내(**Next step · n of N**, 다음 할 일 n번째/전체 N)가 다음 할 일을 알려 주고, 하면 저절로 체크됩니다.

| 자리 | 하는 일 |
|---|---|
| 위 | **☰ Menu** (File: **Open or new project…** 열기·새로 만들기, **Import floor plan…** 도면 불러오기, **Add video (copy into project)…** 영상 복사해 추가, **Add video or photo folder in place…** 복사 없이 추가, **Save**; Edit: **Undo**, **Redo**, **Fit plan to window** 전체 보기; Build: **Results and report…** 결과·보고서, **Stages and logs…** 단계별 실행·기록, **Build settings…** 만들기 설정; **Help and shortcuts** 도움말·단축키), **Build**(만들기, 도는 동안 **Stop**) + 진행 막대(예: "Registering frames · corridor1 (3 of 25)"), 결과가 있으면 **View result** |
| 왼쪽 도구 | **Select and move** `V` 고르기·옮기기 · **Room** `R` 방(끌어서 네모) · **Door** `D` 문 · **Route** `P` 걸어간 길 · **Checkpoint** `M` 체크포인트 · **Pan** `H` 화면 이동(또는 Space 누른 채). `⋯`(More tools) 안: **Room wand** `W` 자동 방 찾기 · **Captured rooms** `S` 찍은 방 · **Zoom** `Z` 확대 |
| 가운데 | 큰 도면(사진 밑그림은 회색). 위 **Plan / 3D / Result** 로 같은 자리에서 2D·방 입체·결과 PLY(점으로 줄여 보기) |
| 오른쪽 | **Layers**: 도면 + 영상(구간)마다 한 줄, 눈 = 보이기, 상태 표시. 줄의 `⋯` = **Build this section**(이 구간만 만들기), **Show stages and logs**, **Adjust position in the building**(도면 있을 때만), **Rename…**, **Remove from project…**. **Add video** / **Use in place** 로 구간 추가. 아래 **Properties**(속성): 고른 것(방·문·체크포인트·구간)만 쉬운 말로, 잘 안 쓰는 칸은 **Advanced** 안 |
| 아래 | 고른 구간의 영상 시간 막대. 훑어서 장면을 고르고 **Place checkpoint** 후 도면 길 위를 누름 |
| 오른쪽 위 | **Notices**(알림): 영상 없음, 실패한 단계, 도면 검사, 진단 요약. 화면에서 고칠 수 있는 것은 도면 위 막대에도 뜸 ("손으로 고치기" 참고) |

- **끌어다 놓기**: 대피도 사진(.jpg .png, .dxf .svg) → 도면 초안 자동(사진 속 도면 테두리 자동 찾기 + 반듯하게 펴기 + 크기 자동) → 위 막대에서 **Accept**(이대로 쓰기). 영상 → 구간 자동 생성(이름은 파일 이름에서 영문으로, 예: `1.MP4` → `video1`)
- (도면이 있을 때만; 없으면 길·체크포인트는 건너뜀) **Route** 를 그리면 처음(0초)·끝(영상 끝)에 "자동" 체크포인트가 붙습니다 (`auto: true`, 끝은 만들 때 실제 영상 길이로 맞춤). **45° 넘게 꺾인 곳**마다 빨간 점선 고리가 생기고, 그 근처(1 m 안)에 체크포인트를 찍어야 만들기가 됩니다 (속성에 "2 turns need one"). 문 앞 등에 더 찍어도 됨
- 바꾸면 잠시 뒤 **자동 저장**(프로젝트 이름 옆에 저장 상태). `Ctrl+Z` 되돌리기, `Ctrl+Y` 다시, `Delete` 고른 것 지우기, `Ctrl+0` 전체 보기, `Ctrl+S` 바로 저장, `Esc` 고르기로 돌아가기, `Space` 짧게 = 영상 재생/멈춤, `←/→` 0.5초(Shift: 5초), `?` 도움말
- 찍은 방(촬영 범위)은 기본 자동이라 안 건드려도 됨. 크기도 자동, 설정도 기본값(Brush 기준선)
- ☰ **Menu** > Build: **Stages and logs…** (구간 × 단계 표, **Build all** 과 **Stop after**(멈출 단계), 칸을 누르면 그 기록), **Build settings…** (프레임·벽·정리·프로그램 경로·빠른 정합; `project.yaml` 에 저장, 다음 만들기부터), **Results and report…** (**Report**, **Walls and cleanup**, **Wall textures**)

![시작 화면](img/gui_1_start.png)
![도면·길](img/gui_2_plan_route.png)
![완성본](img/gui_3_result.png)

## 5. 공간 만들기 (선택, 권장)

도면(왼쪽 도구·대피도 사진). 공간이 있으면 정합을 도면 좌표에 맞추고, 구간 합치기도 변환 없이 됩니다.
- **Room (R)** → 끌어서 네모, **Select and move (V)** 로 이동·크기·회전, **Door (D)** → 벽 클릭. 단위는 미터
- 도면 사진이 있으면 `floorplan\plan.png` 로 넣어 배경으로 깔고 그 위에 박스를 맞춤
- **Import floor plan**(끌어다 놓기 또는 ☰ Menu > **Import floor plan…**): DXF·SVG 파일이나 도면 사진에서 방 초안을 만들어 겹쳐 보여 줌 → **Accept**(이대로 쓰기; 도면이 이미 있으면 **Replace** 바꾸기 / **Add** 더하기) / **Cancel**. 사진 속 도면 네 모서리는 자동으로 찾고, 틀리면 **Pick corners**(네 모서리 찍기) 후 **Apply corners**. 사진은 완전 자동이 아니라 초안이니 박스로 다듬기.
  **실제 길이는 몰라도 됩니다** — 크기는 자동으로 맞춥니다 (아래 "크기는 자동")
  초안 막대에 도면 크기("about 24 x 16 m")가 나옴: 10배·1000배 틀리면 파일 단위가 잘못된 것.
  DXF: 블록(INSERT)·호·원도 읽고, 얼린(frozen)·꺼진(off) 레이어는 건너뜀. 벽 선의 1.2 m 이하 틈은 이어서 문으로 만듦.
  파일 단위가 없거나 말이 안 되면 추정(경고, 이때 도면은 사진처럼 '대략'으로 취급) → **Known size** 의 **Metres per unit** 로 고침.
  높이가 다른 층이 여러 개면 가장 낮은 층을 가져오고, **Floor level** 로 다른 층 선택.
  사진: 투명 배경·어두운 바탕에 밝은 선(청사진)도 됨. 400 MP 넘는 이미지는 거절, 16 MP 넘으면 줄여서 찾음.
- 사진(비상대피도 등)은 복도·방을 영역으로 나눠 박스 초안을 만듦: 복도(청록, ㄱ·T 자는 박스 여러 개)·방(보라)·믿음 %(60% 미만 주황)·문.
  초안 방을 클릭해 **Delete**(삭제) / **Make it a room**·**Make it a corridor**(복도↔방) 바꾸기, **Delete unsure rooms (n)**(믿음 낮은 것 지우기).
  빠진 방은 **Room wand (W)**(자동 방 찾기)(벽 안쪽을 채움, 벽이 끊긴 곳은 직접 그리기). 촬영 안 한 방은 남겨도 됨(벽 단계는 카메라 있는 방만 씀).
  예전 방식은 초안 막대의 **Known size** 안 **Older detector (black and white)** (그 뒤 **Detect again**)
- Layers 의 도면 줄을 누르면 Properties 에 **Checks**(검사) 목록(방 겹침, 벽 위에 없는 문 등, 알림에도 나옴). 누르면 그 방·문이 선택됨
- 자동 저장 → `floorplan\plan.json`

### 크기는 자동 (실제 길이 몰라도 됨)
- 사진 도면: 그림 속 **문 폭·복도 폭**을 흔한 크기(그림 속 문 틈 약 0.7 m, 복도 약 2.2 m)에 맞춰 크기를 **대충** 잡습니다 (합성 대피도에서 보통 ±10~20%, 가끔 ±35%).
  `plan.json` `source.scale` 에 `"estimated"` 로 적힘. SVG 도 크기를 안 넣으면 대충 잡고 `"default"`.
- 영상으로 다시 맞춤: 정합 뒤 **바닥에서 카메라까지 높이**를 재서 들고 찍은 높이(동선 `camera_height`, 기본 1.4 m)와 비교 → 합치기(merge)에서
  `merged\building.ply` 크기를 고칩니다. 로그·report 에 "영상으로 크기 맞춤: … ×0.83 (±8%)" 처럼 한 줄. 자세한 값은 `merged\layout.json` `scale`, 구간 `colmap\register.json` `scale_cue`.
- 정확도는 **들고 찍은 높이를 얼마나 잘 아느냐**에 달림: 실제 1.3 m 인데 1.4 로 두면 약 7% 크게. 키·자세에 맞게 구간 Properties 의 **Advanced** > **Camera height (m)**(카메라 높이)를 넣으면 더 정확 (`project.yaml` `scale.camera_height_sigma` 기본 0.12 m)
- 실제 길이를 알면 (선택): 불러오기 초안 막대의 **Known size** 에서 **Plan width (m)**(도면 가로)·**Plan height (m)**(세로, 모서리를 찍어야 함) 또는 **Pixels per metre** 를 넣고 **Detect again**.
  그러면 `"measured"` → 영상으로 고치지 않음 (예전 그대로, 카메라 높이는 확인용으로만 기록)
- 끄기: `project.yaml` 에 `scale: {auto: false}`. 원리·숫자: `experiments/scale_auto/RESULTS.md`
- **줄자로 잰 길이가 있으면 (선택, 가장 정확)**: `project.yaml` 에 적으면 합치기가 카메라 높이·도면 추정 대신 그것으로 크기를 맞춤.
  ```yaml
  scale:
    known_length:
      - {kind: ceiling_height, value_m: 2.65}                          # 바닥-천장 (맞춘 바닥·천장 면으로 잼)
      - {kind: corridor_width, value_m: 2.41, section: corridor1, where: [12.0, 3.5]}   # where = 도면 좌표 (없으면 카메라 가운데 자리)
      - {kind: door_height, value_m: 2.05, model_m: 1.93, building_factor: 0.95}        # 문 높이는 뷰어로 building.ply 에서 잰 값이 있어야
  ```
  `model_m`·`points` 는 building.ply 에서 잰 값이라 그때 `merged\layout.json` `scale.factor` (크기 보정이 없었으면 1) 를 `building_factor` 로 같이 적음.
  `--rerun merge` 만 다시 돌리면 됨 (학습 다시 안 함). 결과: 로그 "줄자 실측 n개로 크기 맞춤: x…", `layout.json` `scale.known_length.items` 에
  항목마다 보정 전 길이(`model_m`)·보정 뒤(`after_m`)·남은 차이(`resid_pct`). 못 잰 항목은 `error` (그 자리 맞춘 벽 쌍이 없음 등) → 나머지로, 하나도 못 재면 예전 방식.
- 구간끼리 크기 검사 (늘): 합치기 뒤 구간마다 천장 높이(와 이름에 corridor 가 든 구간의 복도 폭)를 재 2% 넘게 다르면 보고서에 빨간 경고
  (`layout.json` `scale.consistency`). 같은 건물 지하라 천장 높이는 거의 같아야 함 → 다르면 이음부 맞춤·크기 단서 문제.

## 6. 동선 그리기 (선택)

오른쪽 Layers 에서 구간 고르기 → **Route (P)** 로 걸은 길을 그림 → 아래 시간 막대로 장면을 골라 꺾인 곳(빨간 점선 고리)마다, 원하면 문 앞 등에도 **Checkpoint (M)** 를 찍음 → 자동 저장.
체크포인트 사이는 일정한 속도로 걸었다고 보고 시간 비율로 선 위 위치를 나눕니다. 45° 넘게 꺾인 곳에 체크포인트가 없으면 `prior` 단계가 멈춥니다 (꺾임은 선을 0.5 m 로 단순화한 뒤 셈, 1 m 안 꺾임은 유턴처럼 하나로).
공간과 동선이 둘 다 있으면 프레임별 예상 위치를 COLMAP 에 함께 줘서 흰 벽·어두운 복도에서 정합이 덜 틀어집니다.
영상이 화면에서 재생되지 않으면 아래 문제 해결 참고.

### 길 없이 진행 (12-05): 예전 정합 가져오기 · LingBot
길을 안 그려도 되는 경우가 둘 있습니다. GUI 구간 Properties 에 **"Imported registration: no route needed"**(가져온 정합, 길 필요 없음) 또는 **"Fast poses (LingBot): no route needed"** 가 보이고,
길 대신 **Set captured room**(찍은 방 정하기)을 누르고 방을 한 번 누르면 됩니다 (안내 3단계도 길 대신 "Captured room per section").
1. **예전 정합 가져오기** — 이미 잘 정합된 COLMAP 결과(예: 첫 촬영의 방 3~6)를 다시 정합하지 않고 씀:
   ```yaml
   sections:
     - {name: corridor1, video: D:/capture/1.MP4}      # 복도 먼저 (이음부 맞춤 기준)
     - {name: corridor2, video: D:/capture/2.MP4}
     - {name: room3, import_model: "D:/old_run/room3/data"}   # images + sparse/0 이 든 폴더 (영상 없어도 됨)
     - {name: room4, import_model: "D:/old_run/room4/data"}
   ```
   extract·prior 를 건너뛰고 register 가 그 모델을 `sections\room3\data` 로 가져옴 (사진은 복사, 원본은 그대로. 디스크를 아끼려면 `register.import_hardlink: true`). 진단·학습·정리·채우기는 그대로,
   벽 단계는 도면 좌표가 아니라 건너뜀 (채우기는 점으로 바닥·천장).
   배치: `tools\layout_v4.json` 을 `merged\layout.json` 으로 복사하고 맨 위에 `"section_keys": {"room3": "3", "room4": "4", "room5": "5", "room6": "6"}` 를 넣음.
   merge 가 y-down(예전 Brush·Unity) -> z-up 으로 바꾸고, 방마다 **찍은 방**을 눌러 두면 예전 건물 좌표 -> 도면 좌표를 방 중심으로 맞춘 뒤
   이음부 사진 맞춤이 옆 복도에 붙여 다듬음. layout_v4 에 없는 구간도 찍은 방만 누르면 그 방에 대충 놓음 (방 힌트).
   어긋나면 **Adjust position in the building**(위치 손보기). 결과 `merged\layout.json` `layout_input`·`sections.<구간>.seam_image_align`·`room_hint`.
2. **LingBot 길 없이** — `register.mode: external` 인데 길(또는 꺾인 곳 체크포인트)이 없으면 prior 를 건너뛰고 바깥 자세를 수평만 맞춰 정합,
   merge 가 찍은 방 힌트로 놓음 (실험용, 합성만 확인).

### 촬영 범위 (구간이 찍은 방)
도면은 하나, 영상은 구간마다 하나라서 영상 하나가 방 하나·복도 하나만 찍을 수 있습니다. 구간마다 **찍은 방**을 정합니다.
- 기본은 **자동**: 정합된 카메라가 들어 있는 방 (정합 전에는 동선 선이 지나는 방을 미리 보여 줌).
- 직접 고르기: 구간 고르기 → 도구 `⋯` > **Captured rooms (S)**(찍은 방) → 방 클릭으로 넣기·빼기 (바로 `sections\<구간>\scope.json` 에 저장).
  채운 방 = 고른 범위, 점선 = 자동이면 고를 방. Properties 의 **Back to auto** 는 고른 범위를 지우고 자동으로 돌아감.
- GUI 대신 `project.yaml` 에 적어도 됨: `- {name: corridor1, video: D:/capture/1.MP4, rooms: [corridor1]}`.
  두 곳에 다르게 적으면 오류 (한 곳만). project.yaml 에 적으면 GUI 로는 못 바꿈.
- 쓰는 곳: 벽 단계(면을 만들 방, `walls\planes.json` `rooms_source: manual|auto`)와 합치기 방 자르기(켤 때만).
  바꾼 뒤에는 `indoorgs run <프로젝트> --rerun walls` 처럼 다시 돌려야 반영 (자동으로 다시 돌지 않음).
- **합치기 방 자르기** (`merge.crop_to_scope`, **12-01 부터 기본 끔**): 켜면 구간마다 범위 방 바닥 + `crop_margin`(0.3 m) 밖 스플랫을 뺌
  (범위 방의 문 둘레 문 폭/2 + `crop_door` 1.0 m 는 남김). 실제 복도 1·2 에서 벽 색을 만들던 방 밖 스플랫까지 버려 검은 구멍,
  같은 방을 두 구간이 가져 흐린 스플랫 겹침 → 기본은 아래 결과의 **촬영 위치 나누기**. 뺀 개수는 `merged\layout.json` `sections.<구간>.crop`.

## 7. 실행

위 **Build** (만들기. 멈출 단계 **Stop after** 는 ☰ Menu > **Stages and logs…**, 한 구간만은 Layers 줄 `⋯` > **Build this section**).
누르면 먼저 **무엇을 돌릴지와 대략 시간**을 보여 주고 확인을 받음 (예: "corridor2: 사진 위치 맞추기 처음부터 다시 (2시간~7시간)").
정합이 중간에 멈췄던 구간은 **정합을 처음부터 다시** 함 (이어 하지 않음). 원하지 않으면 취소.
순서: 프레임 추출 → (동선 위치) → 정합 → 진단(순간이동 사진 빼기) → (벽 면 맞추기·초기 점 심기) → 학습 → (벽에 붙이기) → 정리 → 보강(바닥·천장 구멍) → 짧은 재학습 → 합치기 → 보고서.
- 프레임 추출은 **최대 1,100장**으로 자동으로 줄임 (`extract.max_frames`, 0 = 제한 없음). 손댈 것 없음.
  줄인 뒤 프레임 간격(중앙값)이 0.7초를 넘으면 경고 → 긴 영상은 구간으로 나누거나 max_frames 를 올림.
  사진 폴더(`sections[].images`)는 이 상한과 별개로 **전부 씀** (`extract.max_photos`, 0 = 전부).
  사진 폴더에 카메라·렌즈가 섞이면(EXIF 기종·초점거리, 예: 폰 0.5× + 1×) 가장 많은 쪽만 쓰고 경고 (`extract.mixed_cameras: all` 이면 전부 쓰고, 정합에서 카메라·렌즈마다 COLMAP 카메라를 따로 둠 — 초점거리 시작값은 EXIF 35 mm 환산값).
  정합 옵션을 더 넘기려면 `register.mapper_args: ["--Mapper.xxx", "값"]` (바꾸면 `--rerun register`; 그냥 run 하면 경고만 나옴).
  선명한 것 위주, 도는 곳(화면이 많이 바뀌는 곳)은 더 촘촘히, 사진 사이 빈틈은 약 1.5초 안. 로그에 "후보 N장이 … M장으로 줄임" 한 줄,
  자세한 값은 `frames\done.json` `thin`. 영상을 두 번 읽어 추출 시간이 늘어남. 1,100 은 예전 복도 1 정합이 잘 된 장수
  (2,878장은 3060 Ti 에서 매칭이 10시간 넘게 멈춤). 이미 뽑은 구간에 적용하려면 `--rerun extract` (이전 frames 는 `frames_prev_<시각>` 으로 보관, 뒤 단계도 다시 돎)
- 괄호 단계는 공간 + 동선이 있어 도면 좌표로 정합됐을 때만 돎. 벽 평탄화는 `project.yaml` 의 `walls:` 로 끄고 켬.
  **기본값 (11-28, `experiments/wall_ab/RESULTS2.md`)**: `enabled`·`seed` 켬 (면 맞추기 + 면 위 초기 점 = 확실한 이득),
  `repair`·`remove_behind` 는 **끔**. `snap`·`flatten`(벽에 붙이고 납작하게)도 **기본 끔** (11-29: 예전엔 finetune+Brush+seed 면 자동으로 켰지만
  근거가 mini3dgs 1회 +0.24 dB 로 잡음 수준). 켜려면 `walls: {snap: true, flatten: true}` + finetune (Brush 는 기본 켜짐). 고치기만 하고 재학습 안 하면 손해 (−4.4 dB).
  `plan_align` (기본 켬): 마주 보는 맞춘 면 쌍(옆 벽 둘, 바닥-천장, 끝 벽 둘)으로 모델 → 도면 닮음 변환(축척·기울기·위치)을 다시 맞춰
  `walls\planes.json` `plan_align` 에 적고, **합치기 때 그 구간 PLY 에 곱함** (줄자 도면이 그린 동선보다 정확하다고 봄). 학습·벽에 붙이기는 그대로.
  합성 복도: 동선 축척 오차 4.8% → 카메라 도면 오차 중앙 0.31 → 0.08 m. 도면 치수가 틀리면 그만큼 틀어지므로 줄자로 잰 도면일 때만 (아니면 `plan_align: false`)
  `repair: true` 는 snap 필요. 원본 `splat.ply` 는 그대로 두고 `splat_walls.ply` 를 따로 만듦.
  `trust_plan_dims: true` (기본 끔): 줄자 도면 치수를 믿을 때만 — 점이 없어 못 맞춘 벽을 맞춘 평행 벽 + 도면 폭으로 추정
  `scale_search` (기본 켬): 마주 보는 맞춘 면 쌍으로 모델 축척/도면 축척을 재서 (2% 넘게 다르면 로그·보고서에 **축척 경고**, `walls\planes.json` `scale_check`)
  그 축척으로 먼 끝 벽을 먼저 옮긴 뒤 거리에 비례해 넓혀(최대 1.5 m) 다시 맞춤 (`source: "fit_scaled"`). 이 면에는 기본으로 초기 점을 안 심음 (`seed_scaled: true` 로 켬)
- 진단 (12-03 바뀜): **사진 자체가 틀린 증거가 있을 때만 뺌** — 순간이동, 회전 튐(앞뒤 사진보다 15° 넘게·둘레 회전 속도 5배 넘게),
  3D 점 관측이 아주 적은 사진, 재투영 오차가 큰 사진 (`teleports`, `rotation_jumps`, `low_observations`, `high_reproj_error`).
  관측 부족·재투영 큼이 15% 넘게 나오면 빼지 않고 경고만.
  **동선(대충 그린 것)이나 도면 방에서 멀다는 것만으로는 안 뺌** (복도 1: "동선에서 멂" 75장을 빼 구멍이 남). 대신 로그·보고서에
  "동선·도면에서 먼 사진 N장 (#a~#b …)" 경고 → 그 구간을 3D 로 확인. 예외: register 가 모델을 **접힘**으로 판정했으면 뺌
  (기본 `exclude_by_position: auto`. 접힌 조각은 사진끼리는 맞아 다른 검사로 안 걸림). 늘 빼려면 `true` (예전), 접혀도 안 빼려면 `false`.
  문턱은 그대로 (직접 맞춘 정합이면 맞춤 잔차 중앙값 x 5, 1~2 m, `diagnose.json` `far_from_prior_threshold`).
  `diagnose.json` `excluded_by` = 이유별 뺀 장수, `position_warnings` = 경고만 한 장수
  모델이 뒤집혀 있으면(카메라 위 방향이 아래) 진단이 **실패**하고 `data_clean` 을 만들지 않음 → `register: {pair_verify: true}` 로 다시 정합
- 학습 후 정리(`cleanup`, snap 뒤·repair 앞): **기본 `enabled: auto` = Brush 만 켬, LichtFeld 는 끔** (12-01: 실제 복도 1 LichtFeld 결과에서
  정리 단계부터 벽이 번짐. 합성: 흰 벽에서 정합 모델과 도면이 4.9도 어긋나면 'air' 기준이 실제 벽 스플랫을 지워 벽 칸 3% 구멍,
  `experiments/real_fixes/RESULTS_merge.md`). 학습기와 상관없이 켜고 끄려면 `cleanup: {enabled: true}` / `false`. GUI 는 ☰ Menu > **Build settings…** > **Cleanup after training** 에서 Auto·On·Off.
  정리가 꺼지면 보강(fill)·합치기는 학습 원본 `splat.ply` 를 씀 (예전에 정리한 것으로 만든 fill 은 낡은 것으로 보고 다시 만듦).
  켜져 있으면 기본은 방 안 부유물 지우기(`floaters`)만 →
  `splat_clean.ply`, 지운 것은 `removed_clean.ply` 로 열어 확인. 다른 단계(아주 큰 스플랫 `huge`, 바늘형 쪼개기 `needles`, SH 색 튐 `sh`)는
  `project.yaml` 의 `cleanup: {steps: [floaters, huge, needles, sh]}` 처럼 넣어서 켬. 바늘 쪼개기는 스플랫 수가 늘어남 (합성 장면 바늘 11~16% 에서 +77~112%)
- 짧은 재학습(`finetune`, 보강 뒤·합치기 앞, 기본 켬, Brush 만): 후처리한 PLY 에서 원래 반복 번호부터 1000 반복 더 학습
  (늘리기 없음, 학습률 고정) → `train\<run>\finetune\splat_ft.ply`. 합치기는 이것을 씀 (입력·설정이 바뀌면 다시 재학습).
  `project.yaml`: `finetune: {enabled: true, iters: 1000, lr_mean: 1.0e-6, lr_scale: 6.0e-3, refine: false}`. 끄려면 `enabled: false`.
  LichtFeld 는 밀도 조절을 끄는 확인된 옵션이 없어 건너뜀. **PC 에서 `brush_app.exe --help` 에 `--start-iter`, `--lr-mean`, `--lr-mean-end`,
  `--lr-scale`, `--lr-scale-end`, `--growth-stop-iter`, `--refine-every` 가 있는지 확인** (없으면 이 단계가 멈추고 알려 줌).
- 정합(공간 + 동선이 있을 때): **두 번 정합 + 동선 자세로 짝 검증**이 기본 (`register: {pair_verify: true}`).
  앞뒤 사진 짝만으로 1차 정합 → 동선 12 m 안의 후보 짝 추가 → 1차 자세와 안 맞는 짝(복도 양 끝이 비슷해 생기는 가짜 짝)을 DB 사본에서 지움 → 2차 정합 → 수평 맞추고 도면에 맞춤.
  합성 복도에서 접힘·순간이동이 없어짐 (`experiments/prior_matching/RESULTS.md`). 정합 시간은 대략 두 배.
  손으로 기울여 찍은 영상이면 `gimbal_level: false`. 예전 한 번 정합으로 돌리려면 `pair_verify: false`.
  후보 범위: `verify_max_distance`(12 m, 매칭이 너무 오래 걸리면 8), `verify_max_neighbors`(300). 6 m·80장은 부족했음
  속도: 1차는 기본 3장마다만 정합하고 사이는 보간 (`pass1_stride: 3`, 예전처럼 전부면 1). 합성 복도에서 더 빠르고 접힘도 줄었음 (`experiments/e2e_v4/SPEED.md`).
  `pass2_mapper: global` 은 2차가 4~5배 빠르지만 **실험용, 위험** (seed 에 따라 크게 접힘). 쓰면 diagnose 결과(순간이동·뺀 사진)를 꼭 확인
  2차는 기본으로 `pose_prior_mapper` (`pass2_priors: true`). `false` 면 위치 제약 없는 일반 `mapper` 뒤 수평·도면 맞춤 — 2.6~3배 빠르지만 촘촘한 영상에서 더 자주 접혀 기본은 아님 (`experiments/e2e_v4/SPEED.md` 4·5절).
  접힘 검사 (12-01 바뀜): 동선 오차에 맞춘 거리(`far_m` = 3 x 동선 오차, 대충 그린 동선이면 1.5~3 m)보다 먼 사진 비율·순간이동·회전으로 판정.
  로그에 **"접힘 검사: …"** 한 줄과 **문제 구간 (사진 번호 범위 #a~#b, 제약까지 거리)** 이 나옴. 접힘이 아니어도 "제약에서 먼 구간" 이 나오면 그 구간 동선을 다시 볼 것.
  다시 하기는 기본 **자동**(`fold_retries: null`): 2차가 pose_prior_mapper(기본)면 0번(검사·보고만), 일반 mapper·global 이면 1번. 다시 한 결과가 앞과 같으면 더 안 함.
  (복도 1·2 실제: 다시 해도 수치가 같았고 회당 2~3시간.) 예전처럼 하려면 `fold_retries: 2`. `register.json` `pass2_attempts` 의 `fold.segments` 에 구간
- **재방문 보정 (12-01, 기본 켬 `refine_revisits: true`)**: 같은 곳을 두 번 지나간 영상에서 두 방문이 어긋나 물체가 두 겹(이중상)이 되는 것을 고침.
  2차 정합 뒤 모든 먼 짝을 2차 모델로 다시 봐서 "같은 곳"(같은 특징점의 3D 위치가 0.6 m 안)만 남기고 대피도·안내문처럼 **닮은 다른 곳은 뺀 뒤**
  삼각측량 + BA 를 허용 오차 80 → 40 → 20 → 10 → 4 px 로 5번 (내부 파라미터 고정) → 원래 좌표에 맞춤 → `colmap\sparse_refined\0`.
  다시 찍은 짝의 오차가 나빠지면 안 씀. 로그 "재방문 보정: … 오차 중앙 A -> B px". 복도 1 에서 손으로 했을 때 약 25분, 33 → 0.9 px
  (`experiments/real_corridor12`). 끄려면 `refine_revisits: false`.
  **이미 정합이 끝난 프로젝트에 보정만**: 그 구간의 `data` 폴더를 옆으로 옮기고(이름 바꾸기) `indoorgs run <프로젝트> --section <구간> --until register` → 정합은 건너뛰고 보정 + undistort 만.
  그 뒤 diagnose·train 은 `--rerun diagnose`.
- **앞뒤 프레임으로 다시 정합 (12-03, 기본 켬 `recover_neighbors: true`)**: 재방문 보정 뒤, 정합이 안 된 사진과
  순간이동·회전 튐으로 자세가 틀린 사진을 버리지 않고 다시 붙임. 영상 프레임은 앞뒤가 수 cm 떨어져 있으므로 앞뒤 정상 프레임 자세를 이어
  (회전 slerp, 위치 직선, 양쪽 간격 12장 이하 `recover_max_gap` / 한쪽만이면 3장 안 `recover_extrap`) 예측하고,
  그 사진의 짝을 앞뒤 10장(`recover_window`) + 예측 위치 1.5 m 안(`recover_near_m`) 사진으로만 줄인 DB 사본에서 COLMAP `image_registrator`
  → **예측에서 0.3 m(`recover_pos_tol_m`)·10°+(빨리 도는 곳은 더)(`recover_rot_tol_deg`) 안이고 관측·재투영 오차가 괜찮을 때만** 받음
  → 삼각측량 → BA → 다시 판정 → `colmap\sparse_recovered\0`. 못 붙인 사진은 이유와 함께 로그·`register.json` `recover`·보고서 "사진 수"에.
  로그 "앞뒤 프레임 재정합 씀: 1017 -> 1087장 (빠진 사진 … + 틀린 자세 … 되살림) …". 도면 좌표 정합(공간 + 동선)일 때만.
  합성(`experiments/real_fixes/RESULTS_recover.md`): 빠진 사진·틀린 자세 대부분을 정답과 수 cm 로 되살림, 틀린 자세 새로 0, 수십 초.
  긴 빈 구간(12장 넘게, 예: 1차·2차가 통째로 놓친 3번째 방문)은 예측을 못 해 못 살림. 끄려면 `recover_neighbors: false`.
  이미 정합이 끝난 프로젝트에 **재정합만**: 재방문 보정과 같이 `data` 폴더를 옆으로 옮기고 `--until register` → 그 뒤 `--rerun diagnose`.
  짝 검증에서 1차 기준 자세가 없는 사진의 짝은 바로 지우지 않고(`verify_unknown: loose`) 더 긴 간격(12장)까지 보간한 기준으로 검사, 그래도 없으면 지움
  (지운 재방문 연결은 위 재방문 보정이 2차 모델로 다시 살림). 동선 3 m 안·걷는 방향이 맞는 짝도 살리는 `verify_unknown_max_m: 3` 은 실험용
  (합성에서 한 번은 완벽, 한 번은 접힘)
  `candidates: strata` (선택): 후보 짝을 "가까운 순 300장" 대신 거리 띠별로 솎아 고름 (가까운 `strata_near_m` 안 모두 + 먼 띠는 `strata_every` 장에 1장). 촘촘한 영상에서 먼 짝이 빠지지 않게. `experiments/e2e_v4/SPEED.md` 5절
  `mode: anchored` (실험용): 그린 동선을 강한 자세 정보로 써서 incremental 정합 없이 자세를 먼저 정하고(짐벌 수평 가정), 동선 근처 짝만 매칭 → 자세 고정 삼각측량 → 한 번 마무리.
  합성 복도에서 정합이 크게 빨라짐 (`experiments/anchored/RESULTS.md`). 기본값은 아직 바꾸지 않음. 쓰면 diagnose 결과를 꼭 확인. 손으로 기울여 찍은 영상에는 쓰지 말 것
  고정점 시간을 틀리게 찍으면 모델 일부 축척이 틀릴 수 있어, 반대 방향으로 같은 벽을 본 사진으로 검사함. 로그·report 에 **"동선 시간이 틀렸을 수 있음 … 의심: N번 고정점(t=… -> 약 …초)"** 이 뜨면
  그 고정점 시각을 영상에서 다시 확인해 path.json 을 고칠 것 (register 는 자동으로 동선을 다시 나눠 한 번 더 정합함: `anchored_retime: false` 로 끔, 검사 자체는 `anchored_timing_warn: 0`)
  `mode: external` (실험용, 12-02): 다른 프로그램이 낸 카메라 자세(지금은 **LingBot-Map 2.0** 출력 폴더, 또는 `poses.json`)를 초기 자세로 씀.
  `register: {mode: external, external_poses: "lingbot/{section}"}` (프로젝트 폴더 기준, `{section}` = 구간 이름, 없으면 `sections\<구간>\external`).
  자세를 동선에 맞춘 뒤(동선 없으면 수평만, 크기는 `external_scale`) 그 근처 짝만 매칭 → 자세 고정 삼각측량 → BA → 동선 맞춤 → 재방문 보정.
  LingBot-Map 2.0 은 **CC BY-NC 4.0 (비상업)**. 먼저 `experiments\lingbot\compare_poses.py` 로 COLMAP 과 비교하고 쓸 것
  (`experiments/lingbot/README.md`, `docs/PC_CHECKLIST.md` 1⅞)
  `mode: self` (실험용, 12-17, 도면·동선·LingBot 없이): 이웃 짝만으로 COLMAP 을 한 번 돌려(`colmap/self_pass1/db_self.db` 사본,
  `register.self_stride` 1 = 모든 사진) 얻은 자세를 바깥 자세처럼 써서, 먼 짝(재방문)은 그 자세와 맞는 것만 남긴 뒤 정합. 도면 없는
  영상에서 가짜 재방문 짝 때문에 모델이 접히는 것을 막는 용도. 이웃 짝 모델이 조각나면 촬영 틈·축척 튐에서 자른 뒤 다시 잇는다:
  같은 사진을 가진 조각은 그 카메라로, 아니면 조각 사이 먼 짝 `register.self_bridge_pairs`(1500)개를 따로 매칭해 3D 점으로 잇되,
  시간상 붙은 사진이 공간에서도 붙어 있고 걸음 길이가 비슷한 가설만 받는다(`colmap/self_join.py`, 결과 `self_pass1/join.json`).
  합성 복도: 기본값은 255장 중 120장이 1 m 넘게 틀림(접힘). self 는 12-17 리뷰 수정 뒤 seed 0·1·2 모두 246·255·246장 등록·1 m 넘게 틀림 0
  (전에 109장 틀리던 seed 0 포함, 리뷰 P14-1·P25). COLMAP 매퍼가 실행마다 조금 달라 결과가 흔들릴 수 있으니
  diagnose·SuperSplat 으로 꼭 확인.
  **LingBot 자동 실행 (12-04, "Fast registration" 빠른 정합)**: LingBot 을 따로 설치해 두면(venv·클론·가중치, `experiments/lingbot/README.md` 3절) `register.mode: external` 만으로
  `poses` 단계(사진 뽑기 → 길 계산 → **poses** → 정합)가 LingBot 을 돌려 `sections\<구간>\external\lingbot` 에 쓰고 정합이 그것을 읽음.
  켜는 법: GUI ☰ Menu > **Build settings…** > **Fast registration** 카드 > **Use fast registration** 체크 (**Check that it runs** 로 설치 확인; 비상업용 라이선스), 또는 project.yaml:
  ```yaml
  tools:
    lingbot_python: C:/3DGS/lingbot/.venv/Scripts/python.exe
    lingbot_repo: C:/3DGS/lingbot/lingbot-map-v2          # infer.py 가 있는 클론
    lingbot_checkpoint: C:/3DGS/lingbot/checkpoints/base-streaming   # model_weights.pt + config.json
  register: {mode: external}
  ```
  `indoorgs init` 이 기본 위치 `C:\3DGS\lingbot`·`C:\tools\lingbot`·`~/lingbot`(또는 `--search` 폴더 아래 lingbot*)에서 찾아 채우고, `indoorgs check` 가 python·torch+CUDA·가중치·flashinfer 대체 모듈을 점검.
  Windows 는 `--no-compile` + 함께 들어 있는 `indoorgs/_vendor/flashinfer_shim`(`PYTHONPATH` 앞에)을 자동으로 씀. 1,100장: LingBot 약 5분 + 정합 약 40분 (RTX 5090, COLMAP 기본 약 3시간).
  **LingBot 설치** (PC 마다 한 번, 전용 venv·전역 pip 아님, BF16 되는 CUDA GPU, torch ≥ 2.8, 비상업용 라이선스). Windows, `C:\3DGS\lingbot` 에:
  ```powershell
  git clone https://github.com/Robbyant/lingbot-map-v2 C:\3DGS\lingbot\lingbot-map-v2
  py -3.12 -m venv C:\3DGS\lingbot\.venv                       # 3.11 도 됨
  C:\3DGS\lingbot\.venv\Scripts\python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  C:\3DGS\lingbot\.venv\Scripts\python -m pip install numpy Pillow opencv-python einops "huggingface_hub>=0.25" "safetensors>=0.4.3"
  C:\3DGS\lingbot\.venv\Scripts\python -m pip install --no-deps -e C:\3DGS\lingbot\lingbot-map-v2   # flashinfer 빼고 (Linux 전용)
  cd C:\3DGS\lingbot\lingbot-map-v2
  C:\3DGS\lingbot\.venv\Scripts\python download_model.py --source hf --output C:\3DGS\lingbot\checkpoints\base-streaming   # model_weights.pt 4.4 GB
  ```
  그다음 `indoorgs init` (또는 위 경로를 `tools:` 에) 과 `indoorgs check <프로젝트>`. Linux 는 `.venv/bin/python`, 되면 진짜 `flashinfer-python` 설치, 아니면 shim 을 씀.
  학교망처럼 TLS 를 들여다보는 망에서는 pip 에 `--use-feature=truststore`. 상대 경로 `tools.lingbot_*` 는 프로젝트 폴더 기준.
  **LingBot-Map 1.0 대체 (코드·가중치 Apache-2.0, [LINGBOT_V1.md](LINGBOT_V1.md), 실제 실행은 아직 검증 안 됨)**: 2.0 이 없으면 poses 단계가 1.0 을 씀 (`tools.lingbot_version: auto`; `2`·`1` 로 고정; `indoorgs check` 가 어느 버전·라이선스인지 보여 줌). 2.0 이 돌다 실패하면 1.0 으로 다시 돌리지 않음.
  설치: `git clone https://github.com/Robbyant/lingbot-map`, 전용 venv 에 torch 2.8.0 cu128 + `pip install -e ".[vis]"`, `huggingface-cli download robbyant/lingbot-map lingbot-map.pt --local-dir checkpoints` (4.6 GB).
  `tools: {lingbot1_python: <venv python>, lingbot1_repo: <lingbot-map 클론, demo_render/batch_demo.py 있는 폴더>, lingbot1_checkpoint: <lingbot-map.pt>}` (`indoorgs init` 도 찾아 줌). 원본 출력은 `external\lingbot\raw` 에 남음 (프레임당 약 5 MB).
  **기본값은 여전히 `two_pass`** (라이선스·검증 남음). 직접 돌린 결과를 쓰려면 예전처럼 `external_poses`(그러면 poses 단계는 안 돎).
  다시 돌리기: `--rerun poses` (이전 출력은 `lingbot_prev_<시각>`). 시간 제한 `register.lingbot_timeout_min: 180`, 8 GB GPU 는 메모리가 모자랄 수 있음
  **LingBot 깊이 (12-05, 실험용, 기본 끔, `experiments/lingbot/RESULTS_depth.md`)**: `register: {mode: external, lingbot_depth: true}` 면 LingBot 을
  `--no-depth` 없이 돌려 4장마다(`lingbot_depth_stride`) 깊이를 `external\lingbot\indoorgs_depth.npz` 에 간추리고(1,100장 약 160 MB), 정합 끝에
  깊이를 프레임마다 정합 점에 맞춘 축척으로 모델 좌표에 옮겨 **바닥·천장 높이**를 잼 → `colmap\register.json` `depth_planes`
  (`ceiling_height_model` = 손 높이 가정과 무관한 천장 높이, 로그 "깊이 바닥 z …, 천장 높이 …"). 기록만, 최종 크기 고침에는 아직 안 씀.
  이미 정합한 구간은 정합을 다시 안 돌리고 `python experiments\lingbot\depth_planes.py --project <사본> --section <구간> --lingbot <깊이 있는 LingBot 출력> --out <새 폴더>`.
  `walls: {depth_seed: true}` (기본 끔) 면 그 깊이로 흰 벽·바닥 중 SfM 점이 적은 칸에 초기 점을 더함 (맞춘 면·깊이 바닥/천장에서 4 cm 안, SfM 점의 20% 까지, `data_seed`).
  **덮임 지도 (12-05)**: `python experiments\coverage\new_views.py --project <사본> --section <구간> --out <새 폴더> [--extra-lingbot <LingBot 출력>]`
  → 면 칸마다 본 사진 수·시점 수, 구멍 예상 자리(3장 미만) 그림, 추가 사진(예: 2,499장 LingBot 자세)이 새로 덮는 면적 % (정합 없이 "사진을 늘릴 가치" 판단).
- 끝난 단계는 다시 안 돌림. 중간에 꺼도 다음에 이어서 실행
- 기록(로그)은 ☰ Menu > **Stages and logs…** (칸 누르기), 파일은 `logs\<구간>_<단계>.log`
- 학습 시간(3060 Ti, 복도 1): Brush default 약 36분, LichtFeld default 약 1.5시간. 추출·정합은 따로
- **평가 나누기 기본 끔 (12-03, `train: {eval_split: false}`)**: 합치기·Unity 로 가는 학습은 모든 사진을 씀 (복도 1: 8장마다 1장 = 118장을
  최종에서까지 빼 구멍이 남음). 이때 PSNR 은 안 나옴 (보고서 "없음 (사진 전부 학습)", eval.json `eval_split: false`).
  **설정을 비교하거나 PSNR 을 잴 때만 `train: {eval_split: true}`** (8장마다 1장을 빼고 잼, 복도 1 기록들과 같은 조건·같은 명령).
  두 번(점수용 + 최종) 자동으로 학습하지 않는 이유: LichtFeld 46~90분, Brush 25~36분이 두 배가 됨. 실험 단계에서 true 로 고른 뒤 최종은 false 로 한 번.
  `--rerun train` 은 새 번호 폴더(`_2`)에 학습하고 합치기는 최신 폴더를 쓰므로, 점수용 학습을 최신으로 두고 합치지 말 것 (보고서 "사진 수" 의 "평가로 뺌" 칸 확인)
- **평가 사진 고정 (12-04, `train: {eval_split: true, eval_list: auto}`)**: 학습기는 '등록된 사진 이름순 8장마다' 를 평가로 빼서, 등록 장수가
  하나만 달라도 평가 사진이 밀림 (지금까지 PSNR 비교 대부분이 다른 사진으로 잰 값). `auto` = 프레임 순번(파일 이름 `f_<순번>_…`)이 8의 배수인
  사진으로 고정 → 같은 frames 폴더에서 나온 실행끼리 등록 장수가 달라도 같은 사진으로 잼. 목록으로도 됨 (`eval_list: [f_00008_000123, …]` 또는
  `eval_list: eval.txt`). 학습기에 목록 옵션이 없어서 `data_eval\` (사진 이름 앞에 `s00000_` 순번을 붙인 링크 + 같은 자세) 로 학습해
  학습기의 8장마다 규칙이 그 사진들을 고르게 함 (원본 사진·data_clean 은 그대로). eval.json `eval_list.stable` 이 고정 목록.
  남는 칸 때문에 목록 밖 사진 몇 장(`extra`)이 평가로 빠지거나 목록 사진 몇 장(`dropped`)이 빠질 수 있음 (보통 0~2장).
  Brush 는 PSNR 을 고정 목록만으로 평균 (`psnr_all` = 전부), LichtFeld 는 metrics.csv 평균이라 `extra` 가 섞임. 기준선과 비교할 때는 기준선도 같은 설정으로.

### 학습 설정 실험 (선택)
학습 설정을 바꿔 볼 때는 한 번에 하나만 바꾸고, 바꾸기 전 결과를 남겨 둔다. `train: {eval_split: true}` 로 PSNR 을 잰다.
1. 기준선: `train: {trainer: brush, preset: default}` (1920 / 300만 / SH2 / 30,000)
2. `walls: {seed: true}` — 흰 벽 면에 초기 점
3. `train: {trainer: lichtfeld}` — LichtFeld MRNF (GPL, 별도 설치)
4. `train: {exposure: true}` — 사진마다 밝기 보정 (SfM 점 색이 사진끼리 같도록 이득을 맞춤, `trainers/prep.py`). 기본은 밝기만(`exposure_mode: luma`), 색까지는 `rgb` (corridor12 에서 벽이 노랗게 됨). 건물 전체는 `joint: {exposure: true}` (1920 으로 줄여 저장)
5. `train: {sor: true}` — 이웃에서 멀리 떨어진 SfM 점 제거 (K 5, 평균 + 1.3 표준편차). 벽 seed 점은 남김
6. `train: {flat_seed: true}` (12-17 부터 기본 켬, `walls.seed` 와 함께) — 벽 seed 점을 처음부터 납작하고 거의 불투명한 가우시안으로 시작 (`init.ply`, Brush 가 읽음)
7. `walls: {detect: auto}` (12-17 부터 기본 켬, 끄려면 `detect: off`) — 도면이 없는 구간도 모델에서 벽·바닥·천장을 찾아 초기 점·비침 % 를 만듦 (`walls/detect.py`).
   먼저 로그의 "detected N walls … rejected …" 와 `walls\planes.json` `detect` 를 확인 (가구 앞면이 벽으로 잡히면 안 됨). 6 과 함께 쓰면 비교가 쉬움.
   이미 있는 PLY 의 비침 % 도 `measure.py <ply> walls\planes.json data_clean` 으로 같은 면에서 잴 수 있음 (frame 자동 적용)
4~6 은 `data_prep/` 를 만들어 거기서 학습한다 (`prep.json` 에 기록, 설정이 같으면 다시 안 만듦). 결과 `stats.json` 의 `prep`.
예시 설정: `examples\first_run\project.yaml`.
비교 숫자: PSNR, 반투명 비율, **새 시점 비침 % (벽 / 바닥)** (보고서 표. 학습 카메라를 옆 ±0.5 m·위아래 ±0.3 m·좌우 ±30도·아래로 돌린 시점에서 본 맞춘 면 중 덮임 0.5 미만 넓이, 괄호 = 0.9 미만. 낮을수록 좋음. 도면 좌표 구간만). '벽 비침 (학습 시점)' 은 예전 값 — 겹친 반투명 스플랫이 학습 시점에서는 불투명해 보여 실제보다 낮게 나옴 (복도 1·2: 0.0% 인데 뷰어에서 비침). 이미 있는 PLY 는 `python experiments\seethrough\measure.py <ply> <planes.json> <data_clean>` (CPU, 그림 포함)
**VR 시점 비침 % (12-04, 보고서 표 마지막 열)**: 걸어 다닌 길 둘레 눈높이 1.6·1.2 m 에서 벽을 정면으로·바닥을 아래로 본 광선 중 면 ±5 cm 안 스플랫만으로
덮임 0.5 미만 (괄호 0.9 미만 + 가장 비치는 벽). 면 뒤 안개·바닥 아래 거울상이 가린 것은 '막힘'으로 안 셈 (VR 은 두 눈·움직임이 있어 깊이가 틀린 안개가 비쳐 보임).
새 시점 비침보다 높게 나오는 것이 정상. 이미 있는 PLY 는 `measure.py … --vr` (PC_CHECKLIST 1¹⁹⁄₃₂, 결과 해석 `experiments\seethrough\RESULTS_vr.md`).

### 건물 전체 연결·학습 (12-12, 기본 켜짐: link → joint → qa)
merge 다음에 세 단계가 더 돈다 (구간 2개 이상).
- **link**: merge 배치를 시작값으로, 구간이 만나는 곳(도면 문 + 카메라가 가까운 곳) 사진끼리 매칭하고 전체 BA. 손 보정 없이 배치를 다시 찾음 (둘째 촬영: 90° 틀린 방 포함, 손 배치보다 held-out +0.49 dB). 결과 `link/link.json`. 7,200장 기준 약 8시간 (BA 가 CPU). 중간에 끊겨도 다시 실행하면 이어 함.
- **joint**: 모든 사진을 건물 좌표로 한 번에 Brush 학습. 시작 스플랫 = `merged/parts` 를 link 보정만큼 옮긴 것. 결과 `joint/building.ply` (최종). 스플랫 예산은 GPU 에 맞춤 (`gpu_profile: auto`, nvidia-smi: 32 GB 1500만(5090 26분 실측), 24 GB 1000만, 16 GB 700만, 12 GB 500만, 8 GB 300만 — 32 GB 외에는 추정값). `joint.max_splats` 로 직접 정할 수 있음. `joint.holdout_frac: 0.1` 이면 먼저 연속 구간 10% 를 빼고 한 번 더 학습해 점수를 냄 (시간 2배).
- **qa**: 최종 PLY 검사 (NaN, 스플랫 수, 반투명 비율, 문 안개, link 경고) → `qa.json`. 경고만 함.
끄기: `link: {enabled: false}`, `joint: {enabled: false}` (그러면 최종은 merged/building.ply).

## 8. 결과 확인
보고서 `report.html` **"사진 수"** 표: 추출 → 정합됨 → 앞뒤 프레임으로 되살림 → 진단이 뺌 → 최종 모델 → 평가로 뺌 → **학습에 씀**.
아래에 못 살린 사진의 이유·구간(#a~#b), 진단이 뺀 이유별 장수, 동선에서 멀어 경고만 한 장수, 접힘 판정 구간, 재방문(두 번 지난 곳) 검사 결과.
학습에 쓴 사진이 추출의 90% 안 되면 그 이유 줄과 구간을 3D 로 확인 (복도 1 예전: 1,100 중 약 820)

- **진단의 재방문 일관성 (12-01)**: 다시 찍은 곳의 짝을 최종 자세로 재서(같은 점의 두 방문 3D 거리 + 에피폴라 오차), 사진 번호 50장 묶음끼리
  8 cm 또는 5 px 넘게 어긋난 곳을 경고 ("재방문 일관성: … 어긋난 곳: #50~99 <-> #250~299 53 cm·1.0 px … 이중상일 수 있음").
  PSNR 이 좋아도 뜰 수 있음 — 그 구간을 3D 로 돌려 볼 것. 사진은 안 뺌. `diagnose.json` `revisit`. 끄려면 `diagnose: {revisit_check: false}`
- **View result**(완성본 보기) = 결과 PLY 를 점으로 줄여 가운데에서 봄. ☰ Menu > **Results and report…** > **Report** = `report.html`: 구간별 프레임 수, 정합 장수, PSNR, 반투명 비율, 벽 비침 %, 뺀 사진(순간이동·회전 튐·관측 부족·재투영), 도면 기준 변환, 도면 위 카메라 위치
- 구간 PLY: `sections\<구간>\train\<학습기>_<프리셋>\splat.ply` (벽에 붙인 것 `splat_walls.ply`, 정리한 것 `splat_clean.ply`, 메운 것 `splat_repaired.ply`), 구멍 메운 것 `sections\<구간>\fill\holes_backdrop.ply`, 재학습한 것 `...\train\<학습기>_<프리셋>\finetune\splat_ft.ply` (합치기가 쓰는 최종)
- 멀리 뜬 스플랫 빼기 (`merge.far_crop`, 기본 켬): 합칠 때 **찍은 방**(구간 촬영 범위의 합, 모르면 도면 모든 방) 바닥 + 1 m(`far_margin`) 밖, 바닥 −0.5 m ~ 천장 +0.5 m 밖, 또는 모든 구간 카메라에서 수평 8 m(`far_cam_m`) 넘게 먼 스플랫을 뺌. 대피도의 안 찍은 방 자리에 뜬 것도 빠짐. 벽 바로 바깥은 남김. 구간별 결과도 같은 자르기로 `merged\parts\<구간>.ply` (`merge.write_parts`). 끄기 `merge: {far_crop: false}`
- 바탕층(backdrop): 기본 켬. 학습이 못 덮은 바닥·천장 구멍 뒤에 깔아 뒤가 비치지 않게 함. 끄려면 `fill: {enabled: false}` (merge 도 학습 결과를 그대로 씀). 벽: 기본 `fill: {walls: fitted}` (11-30) = 벽 면 맞추기(`walls/planes.json`)가 맞춘 벽 **뒤 1.5 cm** 에, 학습 카메라가 본 칸 중 학습 스플랫이 안 덮은 곳만 사진 투영 색 원판을 깜 (문 구멍 제외). 도면 좌표가 아니거나 맞춘 면이 없으면 저절로 안 깜. 끄려면 `walls: "off"`, 예전 도면 경계 벽(합성에서 −2.4 dB)은 `walls: legacy` 또는 `holes_only: false`. 반투명 벽이 많으면 `wall_min_cover: 0.9` 비교 (정상 장면 −0.4~−0.7 dB, 근거 `experiments/wall_backdrop/RESULTS.md`). 12-04: 원판을 깔 곳을 학습 시점만이 아니라 **새 시점**(동선 옆·위아래, 돌린 시점) 광선으로도 판정 (`fill: {wall_judge: novel}` 기본, 예전은 `train`), 맞춘 바닥·천장에도 같은 원판 (`wall_floor_ceiling: true` 기본). 근거 `experiments/seethrough/RESULTS.md`
- 건물 하나: `merged\building.ply`. 합치기 (12-01, `experiments/real_fixes/RESULTS_merge.md`):
  - **촬영 위치 나누기** (`merge.split: trajectory`, 기본): 스플랫마다 정합 카메라가 수평으로 더 가까운 구간 것만 남김 (복도 2 가 멀리서 본 복도 1 같은
    흐린 겹침이 빠짐). 이음부(거리 차이 `split_band` 0.5 m 안)는 그 자리를 본 시점이 많은 구간. 손으로 한쪽에 더 주려면
    `merge: {split_bias: {corridor1: -0.5}}` (음수 = 그 구간이 더 가짐, m). 끄려면 `split: off`. 남긴/뺀 수 `layout.json sections.<구간>.split`.
  - **이음부 맞춤** (도면 좌표 구간, 기본 켬): 바닥 수평(`level_floor`, 기울기 3도·높이 0.3 m 까지) → 벽 방향을 도면에(`seam_align`, 8도까지) →
    둘째 구간부터 앞 구간과 이음부 벽 단면으로 수평 이동(2.5 m 까지, 모서리처럼 두 방향 벽이 같이 보일 때 두 축 다). 문 ICP 는 수평만.
    적용한 값은 합치기 로그와 `layout.json sections.<구간>.level`, `seam` (`seam.shift.near_5cm` 이 옮긴 뒤 크게 오르지 않으면 의심).
    이음부가 2.5 m 넘게 어긋나면 잘못 맞출 수 있음 → 동선·도면부터 확인, 그래도 어긋나면 아래 **Adjust position in the building**(위치 손보기, 도면 필요).
  - **이음부 사진 맞춤** (12-04, `merge.seam_image_align` 기본 켬, COLMAP 필요, `experiments/real_fixes/RESULTS_seam_image.md`):
    두 구간 카메라가 3 m(`seam_image_dist`) 안으로 가까우면 이음부 사진(구간당 40장까지)을 앞 구간 모델에 COLMAP 으로 붙여 뒤 구간 위치·회전·**크기**를
    바로 구함 (도면 복도 폭이 틀려 생긴 축척 x1.1 도 고침. 합성 이음부 오차 65 cm → 2 cm). 되면 그 구간은 위 벽 선 맞춤·문 ICP 대신 이것.
    로그 "이음부 사진 맞춤 -> corridor1 (B 사진 34장 중 inlier 34, 잔차 2.4 cm …)", `layout.json sections.<구간>.seam_image_align`
    (`applied`, `resid_cm`, `vs_start` = 시작 배치와 차이). 안 되면 `reason` 에 이유 (사진 부족·잔차 큼·시작 배치와 3 m 넘게 다름 등) 쓰고 예전 방식.
    시작 배치(도면·`layout.json` 행렬·**Adjust position in the building**)는 이음부 사진 고르기에만 쓰므로 대충 1 m 안이면 됨. 걸리는 시간: 이음부마다 수 분.
    임시 파일 `merged\seam_work\` (지워도 됨, 다시 돌리면 같은 입력이면 그 결과를 씀). 끄기 `merge: {seam_image_align: false}`.
    이음부 나누기는 그대로 딱 자름 (겹침 띠에서 불투명도를 섞으면 겹친 벽이 2배로 늘고 반투명은 안 줄어듦, 합성).

### 사람이 고치기 (12-02)
고칠 곳은 도면 위 막대(와 **Notices**)에 뜹니다. 화면은 영어라 아래에 실제 문구를 적고 뜻을 붙입니다. 막대마다 단추가 있고 ✕ 는 숨기기.

1. **"corridor1: frames #64–#105 misaligned. Add a checkpoint there."** (그 프레임 구간이 어긋남 → 거기 체크포인트를 더 찍기. 정합이 그 구간을 접음, 도면·길이 있을 때만)
   - **Show the range**(그 구간 보기) → 그 구간을 고르고, 아래 시간 막대가 그 사진들의 영상 시간으로 가고(노란 띠), 도면 길 위 그 부분이 노랗게 칠해짐
   - 영상을 그 띠 안에서 훑어 장면을 보고, 그때 있던 곳을 길 위에서 누름 (체크포인트 도구가 켜져 있음). 꺾인 곳·문 앞이면 좋음
   - 저장되면 **Re-align section**(이 구간만 다시 맞추기) 단추가 생김 → 누르면 할 일·시간 확인 뒤 **Re-align**. 영상 특징점·짝 찾기·1차 정합은 그대로 쓰고
     짝 검증 + 2차 정합부터 다시 (실제 1100장 1~4시간, 처음부터는 2.5~7시간), 그 구간 뒤 단계(학습 등)도 다시, 다른 구간이 다 끝났으면 합치기도.
     이전 결과는 `_prev_<시각>` 으로 남음. 두 번 맞추기(기본 흐름)로 만든 구간만 됨 (아니면 이유가 뜸)
   - 진단의 재방문 어긋남(**"corridor1: frames #300–#349 do not match revisit #50–#99. Add a checkpoint near #300–#349."**)도 같은 방법
2. **"room_r101: seam with previous section not auto-aligned. Use 'Adjust position in the building' if needed."** (합칠 때 앞 구간과 이음부를 자동으로 못 맞춤: 2.5 m·8도 넘게 어긋남 등, 도면 있을 때만)
   - 막대의 **Adjust position** (또는 Layers 줄 `⋯`, 또는 구간 Properties 의 **Adjust position in the building**): 그 구간의 카메라 길(선)과 3D 결과의 벽 높이 점이 도면 위에 겹쳐 보임
   - 도면 위를 **끌면 옮기기**(0.1 m 단위), 동그라미 **손잡이를 끌면 돌리기**(1° 단위). **X (m)**·**Y (m)**·**Rotation (°)** 에 숫자로 넣어도 됨. 대충 맞추면 나머지는 자동 이음부 맞춤이 다듬음
   - **Save position** → `sections\<구간>\manual_offset.json`. 위 **Build** 를 누르면 합치기만 다시 함 (이전 `building.ply` 는 `building_prev_<시각>.ply`). **Reset** = 0, **Close** = 끝
3. **도면이 없으면** **Adjust position in the building** 이 없음 (도면 위에서 움직이는 기능이라). "only put beside the others"(다른 구간 옆에만 놓임) 로 나온 구간은 `merged\layout.json` 에서 옮김: 그 구간의 `matrix_4x4`(구간 -> 건물, 4×4, z 위; 마지막 열이 x, y, z 이동, 미터. 고친 `matrix_4x4` 가 `input_matrix_4x4` 보다 먼저)를 고치고 `"source": "manual"` 로 바꿔 저장한 뒤 `indoorgs run <프로젝트>` (merge 가 수정을 알아챔; `--rerun merge` 도 됨). 그 구간은 놓은 자리 그대로 둠(이음부 사진 맞춤·link 가 안 움직임)이니 정확히 놓을 것; 대충(1 m 안) 놓고 이음부 사진 맞춤이 다듬게 하려면 그 항목에 `"pin": false` 도 넣음. 나머지 자동 구간은 계속 자동으로 놓이고, 나중에 더한 구간도 거기에 붙거나 옆에 놓임. 그 구간을 나중에 다시 정합하면 merge 가 멈추고 배치를 확인하라고 함 (맞으면 항목을 고치거나 `"model_identity"` 를 지움)
- 보기: [SuperSplat](https://superspl.at/editor) 에 PLY 끌어다 놓기 (브라우저, 무료). VR 은 Unity 등 3DGS 를 읽는 엔진에서

## 문제 해결

- **한글 경로**: COLMAP 은 한글 경로에서 됨(확인함). 그래도 예전에 OpenCV·일부 도구가 조용히 실패한 적이 있어 **프로젝트는 영문 경로** 권장
- **COLMAP 옵션 오류**: `indoorgs check` 가 버전과 `pose_prior_mapper` 유무를 보여 줌. 4.2.1 이 아니면 옵션 이름이 다를 수 있음 → 최신 4.x 로. 오프라인이면 sequential 매칭의 loop_detection 이 어휘 트리를 못 받아 실패할 수 있음 → `project.yaml` 의 `register: {loop_detection: false}`
- **LichtFeld 없음/빌드 실패**: LichtFeld-Studio 저장소의 빌드 안내. VS **2022** + "C++ Clang Compiler for Windows", CUDA 12.8. 빌드용 bat 에 한글 금지. 3060 Ti 에서 빌드한 exe 는 5070 PC 에서 안 돌 수 있음(`"86;120"` 으로 다시 빌드). Visual Studio·CUDA 설치는 직접 결정
- **Brush 반투명 경고**: 보고서에서 반투명 비율 80% 이상이면 VR 에서 벽이 비칠 수 있음 (Brush 기준선 복도 1 = 86.9%). LichtFeld `default` 는 49.4% → 가능하면 LichtFeld
- **실패한 단계**: 출력 폴더가 `<이름>_failed_<시각>` 으로 옆에 치워지고 원본은 그대로. 로그를 보고 고친 뒤 다시 실행. 실패 폴더는 확인 후 직접 지워도 됨
- **영상이 화면에서 재생 안 됨**: Osmo Pocket 3 의 HEVC(10bit)는 브라우저가 못 틀 수 있음. 처리에는 문제없고 아래 시간 막대 미리보기만 안 됨 (시간 막대로 시간 고르기는 됨). 미리보기용 H.264 사본:
  ffmpeg 로 `ffmpeg -i 1.MP4 -vf scale=1920:-2 -c:v libx264 -crf 23 -an 1_preview.mp4` (원본은 그대로 두고 새 파일)
- **화면이 안 열림**: 검은 창의 주소를 브라우저에 직접 입력. 포트가 쓰이고 있으면 다른 IndoorGS 창을 닫기

## 촬영 팁 (복도 1 진단 결론)

- **천천히** 걷기. 빠르면 자세가 튀는 사진(순간이동)이 생김 (복도 1: 25장)
- **빠른 회전 피하기**. 방향 바꿀 때는 걸음을 멈추고 천천히 돌기
- **모퉁이·문 앞에서 2초 멈춤**, 모퉁이는 겹치게 여러 번 지나가기 → 구간 연결·동선 고정점 찍기 쉬움
- **바닥이 화면에 충분히** 들어오게 (조금 아래를 향하게). 안 그러면 바닥 구멍
- 노출이 흔들리면(밝기 53~187) Brush 는 보정 못 함 → LichtFeld(노출 보정 기본)
