# 팀원용: RTX 5070 PC 에서 IndoorGS 로 복도 1·2 돌리기

처음부터 끝까지 순서대로 따라 하면 됩니다. 걸리는 곳이 있으면 화면·로그를 찍어서 지운에게 보내 주세요.
예상 시간: 설치·빌드 2~4시간(처음 한 번), 구간마다 정합 수 시간 + 학습 40분~1.5시간.

## 0. 지운에게 받을 것
- 영상 2개: **1.MP4 = 복도 1 (서쪽 복도)**, **2.MP4 = 복도 2 (교차로·동쪽 복도)**. 원본은 지운 PC `F:\Sample\4차` 에 있으니 **복사본**을 받기
- 학생회관 지하 **비상대피도 사진** 1장 (jpg)
- (있으면) Brush·COLMAP 을 받아 둔 폴더

받은 파일은 **영문 경로**에 두기. 예: `D:\scan\videos\1.MP4`, `D:\scan\videos\2.MP4`, `D:\scan\plan.jpg`

## 1. 프로그램 준비 (처음 한 번)

### 1-1. 기본 도구
| 도구 | 받을 곳 / 버전 | 메모 |
|---|---|---|
| Git | git-scm.com | 또는 GitHub Desktop |
| Python 3.10 이상 | python.org | 설치 화면에서 **"Add python.exe to PATH" 체크** |
| NVIDIA 드라이버 | 570 이상 | 5070 은 최신 드라이버 권장 |
| COLMAP 4.2.1 이상 | github.com/colmap/colmap/releases → Windows **CUDA** 빌드 zip | 압축만 풀면 됨. 예: `C:\tools\colmap\COLMAP.bat`. 50 시리즈는 옛 버전이 안 돌 수 있으니 최신 |
| Brush 0.3.0 | github.com/ArthurBrussee/brush/releases → Windows exe | 예: `C:\tools\brush\brush_app.exe` |

### 1-2. LichtFeld Studio 빌드 (**필수**, 고화질 학습기, 무료 소스 빌드)
원문: `3_train/LICHTFELD_SETUP.md`. 5070 기준으로 정리하면:

1. 설치 (Visual Studio Installer):
   - **Visual Studio 2022** Community → "**Desktop development with C++**" 체크 (2019·2026 안 됨)
   - 같은 창 "개별 구성 요소"에서 **"C++ Clang Compiler for Windows"** 도 체크 (없으면 중간에 실패)
   - 한글 Windows 면 "언어 팩" 탭에서 **영어** 추가
2. **CUDA Toolkit 12.8** 설치 (다른 CUDA 가 있으면 먼저 제거)
3. **CMake 3.30 이상**, **Strawberry Perl 5.42 이상** 설치
4. 시작 메뉴에서 **"x64 Native Tools Command Prompt for VS 2022"** 를 열고 (일반 cmd 아님), 공백·한글 없는 폴더에서:
   ```
   cd C:\tools
   git clone https://github.com/microsoft/vcpkg.git
   cd vcpkg && .\bootstrap-vcpkg.bat -disableMetrics && cd ..
   git clone --recurse-submodules https://github.com/MrNeRF/LichtFeld-Studio
   cd LichtFeld-Studio
   git checkout v0.5.4.3
   cmake -B build -DCMAKE_BUILD_TYPE=Release -G Ninja -DCMAKE_TOOLCHAIN_FILE="../vcpkg/scripts/buildsystems/vcpkg.cmake" -DCMAKE_CUDA_ARCHITECTURES=native
   cmake --build build -j
   ```
   - 5070 PC 에서 `native` 로 빌드하면 5070 용(120)으로 만들어짐. 지운 PC(3060 Ti)에서도 쓰려면 `"86;120"`
   - 메모리 부족으로 멈추면 `cmake --build build -j4`
   - 백신·OneDrive 가 vcpkg 폴더를 막으면 예외 처리
   - PC 에 VS2026 도 깔려 있으면 실패할 수 있음 → `LICHTFELD_SETUP.md` 의 "VS2026 이 같이 깔린 PC" 절
   - 빌드용 .bat 을 만들면 안에 한글 금지
5. 확인: `build` 안의 `LichtFeld-Studio.exe --help` 가 옵션 목록을 보여 주면 성공 (`--pose-opt` 가 보여야 함)

LichtFeld 는 **꼭 설치**해 주세요 (8절에서 Brush 와 비교하는 게 이번 실험의 핵심). 빌드가 막히면 에러 화면을 찍어 지운에게 보내고,
그동안 2~7절(Brush)은 먼저 진행해도 됩니다.

### 1-3. 저장소와 IndoorGS 설치
```
cd D:\
git clone https://github.com/5undura/3DGS.git
cd 3DGS
git checkout indoorgs
```
(GitHub Desktop: Clone → 브랜치 `indoorgs` 선택)

그다음 탐색기에서 `3DGS\indoorgs\windows\install.bat` **더블클릭**. 저장소 폴더의 `.venv`(`D:\3DGS\.venv`) 에만 설치되고 시스템에는 아무것도 안 깝니다.
나중에 새 버전을 받을 때는 `git pull` 후 `install.bat` 을 한 번 더.

## 2. 프로젝트 만들기

1. `indoorgs\windows\new_project.bat` 더블클릭 → 이름 `hall_c12` 입력 (또는 전체 경로 `D:\scan\hall_c12`)
   - COLMAP·Brush·LichtFeld 를 자동으로 찾아 적음. 못 찾으면 메모장으로 `new_project.bat` 을 열어 맨 위 `SEARCH` 를 `C:\tools` 로 고치고 다시
2. 메모장으로 `project.yaml` 이 열리면 아래처럼 고치고 저장 → 닫기:
   ```yaml
   gpu_profile: 12gb              # 5070 12GB
   sections:
     - name: corridor1
       video: D:/scan/videos/1.MP4
     - name: corridor2
       video: D:/scan/videos/2.MP4
   train: {trainer: brush, preset: default}   # 첫 실행은 Brush 기준선
   ```
   (경로는 `/` 로. 나머지 줄은 그대로 두기)
3. 닫으면 점검 결과가 나옴: COLMAP 4.2.1, Brush 0.3.0, LichtFeld, 영상 2개가 다 "있음"인지 확인

## 3. 화면 열기
`indoorgs\windows\IndoorGS.bat` 위에 프로젝트 폴더(`hall_c12`)를 **끌어다 놓기** → 브라우저에 화면이 열림 (`http://127.0.0.1:8765/`). 끄려면 검은 창 닫기.

한 화면입니다. 왼쪽 위 **할 일** 안내를 따라가면 됩니다.
- 왼쪽 도구: 고르기 `V` · 방 `R` · 문 `D` · 걸어간 길 `P` · 체크포인트 `M` · 화면 이동 `H`(또는 Space+끌기)
- 오른쪽: 레이어(도면, corridor1, corridor2) + 고른 것의 속성
- 아래: 고른 구간의 영상 시간 막대
- 자동 저장. `Ctrl+Z` 되돌리기

## 4. 방 구조 (도면) 만들기
1. 대피도 사진을 화면 가운데로 **끌어다 놓기** → 도면 테두리를 자동으로 찾고 복도·방·문 초안이 겹쳐 보임
   - 테두리를 잘못 찾았으면 "사진이 비뚤면: 네 모서리 찍기"로 네 모서리 클릭
   - **실제 길이는 몰라도 됨** (크기는 영상으로 자동으로 맞춤)
2. 위 막대에서 **이대로 쓰기**
3. 다듬기 (5~10분):
   - **복도 1·2 가 제대로 잡혔는지가 제일 중요**. 복도가 끊겼거나 모자라면 방 도구 `R` 로 네모를 끌어 채우고, 고르기 `V` 로 크기·위치 맞추기
   - 엉뚱한 칸(글자·표·계단 빗금)은 클릭 → `Delete`
   - 빠진 방은 `⋯` > 자동 방 찾기 `W` 로 클릭, 안 되면 `R` 로 직접
   - 복도에서 방으로 들어가는 문이 영상에 나오면 문 `D` 로 벽 위 클릭
   - 촬영 안 한 방은 그냥 둬도 됨
4. 레이어 "도면"을 누르면 검사 목록(방 겹침 등)이 나옴. 빨간 항목이 있으면 고치기

## 5. 걸어간 길 그리기 (구간마다)
복도 1 먼저:
1. 오른쪽 레이어에서 **corridor1** 클릭
2. 영상을 한 번 훑어보며(아래 시간 막대) 어디서 출발해 어디로 걸었는지 파악
   - 화면에서 영상이 안 나오면(Osmo 의 HEVC 10bit) 시간 막대로 시간만 고를 수 있음. 미리보기가 필요하면 `USAGE.md` 문제 해결의 ffmpeg H.264 사본
3. 걸어간 길 `P` → 도면 위에서 출발점부터 걸은 길을 따라 **마우스를 누른 채 끌어서** 그리기 (손으로 대충 그려도 됨)
   - 처음(0초)·끝(영상 끝)에 "자동" 체크포인트가 붙음 (끝은 실제 영상 길이로 맞춰짐)
4. **체크포인트 `M`** 으로 시간 맞추기 (필수):
   - 45° 넘게 꺾인 곳마다 빨간 **"시간 필요"** 표시가 뜸 → 시간 막대를 그 장면에 두고 표시 근처 길을 클릭. 다 찍어야 만들기 ▶ 가 됨
   - 더 찍고 싶으면 **문 앞**, **복도 끝** 같은 알아보기 쉬운 장면을 고르고 → 도면에서 그 위치를 클릭
   - 3~6개면 충분. 같은 곳을 갔다가 돌아오면 갈 때·올 때 둘 다 찍기
5. 속성 > 고급의 **들고 찍은 높이 (m)**: 지운 기준 약 1.4 m, 모르면 그대로. 크기 자동 맞춤이 이 값을 씀
6. 같은 방법으로 **corridor2**

## 6. 만들기
1. 위 **만들기 ▶** 클릭 → 진행 막대에 단계가 나옴 (사진 뽑기 → 정합 → 진단 → 학습 → 보강 → 합치기 → 보고서)
2. 오래 걸림: 프레임은 구간마다 최대 1,100장으로 자동으로 줄지만, 정합이 구간마다 수 시간. **PC 를 켜 둔 채로** (절전 끄기)
3. 중간에 멈추면 오른쪽 위 **알림**과 메뉴 > 고급 > 단계별 실행·기록 에서 실패 단계와 로그 확인. 실패한 폴더는 `_failed_<시각>` 으로 옆에 치워지고 다시 실행하면 그 단계부터
4. 터미널로 돌리고 싶으면 (같은 결과):
   ```
   D:\3DGS\.venv\Scripts\indoorgs run D:\scan\hall_c12
   ```

## 7. 결과 확인
- 위 **완성본 보기** → 가운데에서 합친 결과를 점으로 미리 봄
- 파일:
  - 합친 것: `hall_c12\merged\building.ply` (Unity 용)
  - 구간별: `hall_c12\sections\corridor1\...` (`USAGE.md` 8절)
  - 보고서: `hall_c12\report.html` (브라우저로 열기) — 정합된 사진 수, 빠진 사진(순간이동 등), 학습 시간, PSNR, 반투명 비율, 벽 비침 %
- SuperSplat 또는 Unity 에 `building.ply` 를 넣어 **벽이 비치는지, 복도 1·2 이음매가 맞는지, 크기가 사람 키에 맞는지** 눈으로 확인

## 8. LichtFeld 로 한 번 더 (필수, 고화질 비교)
Brush 결과를 남긴 채로 학습기만 바꿔 다시 돌립니다 (정합은 다시 안 함).
1. `project.yaml` 에서 `train: {trainer: lichtfeld, preset: default}` 로 고치고 저장
2. 터미널: `D:\3DGS\.venv\Scripts\indoorgs run D:\scan\hall_c12 --rerun train`
   - 새 폴더 `train\lichtfeld_default` 에 학습, 이전 결과는 지우지 않고 보존
   - LichtFeld `default` = 복도 1 최고 설정(80,000회). 3060 Ti 에서 91분 → 5070 은 더 빠를 것
3. 보고서·VR 에서 Brush 와 비교

## 9. 지운에게 보낼 것
1. **시간 기록** (구간마다): 사진 뽑기 장수·시간, 정합 시간, 학습 시간 (보고서에 있음)
2. `report.html`, `hall_c12\logs\` 폴더 통째로, 각 구간 `colmap\register.json`·`diagnose.json` (작은 파일들)
3. `merged\building.ply` (큰 파일, 드라이브로)
4. VR/SuperSplat 에서 본 느낌: 비치는 곳, 번지는 벽, 이음매, 크기
5. 문제가 있었던 곳: 화면 캡처 + 알림 문구

지운이 `3_train/README.md` 실험 표에 기록합니다 (날짜, 구간, 바꾼 것, 스플랫 수, 반투명 비율, PSNR, 시간, 결과 경로).

## 하지 말 것
- 받은 영상 원본을 고치거나 지우지 않기 (항상 복사본으로)
- 설정을 한 번에 여러 개 바꾸지 않기 (비교가 안 됨). 첫 실행은 위 설정 그대로
- 시스템 프로그램(VS, CUDA, 드라이버) 설치·제거는 본인 PC 사정에 맞게 직접 판단
