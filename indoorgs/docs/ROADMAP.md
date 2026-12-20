# 로드맵: 누구나, 아무 데이터로 쓰는 공개 프로그램 (12-17)

목표: 누구나 설치해서 아무 실내 영상·사진에 쓸 수 있고, 다른 도구와 분명히 다른 무료 오픈소스. 판매는 하지 않는다(12-17).

## 지금 차별점 (유지·강화)
1. **건물 단위 자동 조립.** 구간(복도·방)마다 따로 찍은 것을 문 근처 사진 맞춤으로 붙이고, 전체를 한 번에 BA 한 뒤 건물 전체를 학습한다(link + joint).
   Polycam·Luma·Scaniverse 같은 앱과 단일 장면 3DGS 도구는 한 번에 찍은 한 공간만 다룬다.
2. **흰 벽·어두운 방에서도 정합.** 쌍 검증, 접힘 감지, 재방문 보정, 빠진 프레임 복구.
3. **VR 품질 지표.** 비침 %, 반투명 비율, 문 안개를 qa.json 으로 숫자로 낸다. 평가 사진 PSNR 만 보지 않는다.
4. **라이선스.** 본체는 Apache-2.0 이다. LingBot-Map(CC BY-NC)은 따로 설치하는 선택 도구로 계속 지원한다. 복도 두 구간에서 정합이 3.5~4.7배 빨랐다. 저장소는 LingBot 코드나 가중치를 싣지 않고, 쓰는 사람이 받아서 경로만 알려 준다.

## 공개 전에 꼭 할 것
| # | 할 일 | 누가 | 상태 |
|---|---|---|---|
| R1 | 이름 바꾸기 (IndoorGS, CVPR 2025 와 같은 이름) | 사용자 결정 | **FloorSplat 로 결정 (12-19)**. 검색·GitHub 저장소 이름에서 겹치는 것 없음. 패키지·명령(`indoorgs` → `floorsplat`)은 이 저장소에서는 그대로 두고 `scripts/export_public.py` 가 공개본을 만들 때 바꿈(12-20, 바꾼 공개본 테스트 전부 통과). 옛 이름 파일·설정은 `legacy.py` 로 계속 읽힘. 남은 것: 공개 저장소 주소(R6) |
| R2 | 두 번째 건물·공개 데이터로 처음부터 끝까지 검증 (지금은 한 건물만) | PC (큐 9) | 대기 |
| R3 | 리눅스에서 실제 도구로 한 번 끝까지 실행 | PC 또는 팀원 | 대기 |
| R4 | 설치를 쉽게: COLMAP·Brush 내려받기와 경로 찾기를 `indoorgs init` 이 해 준다 | 클라우드 | 일부: `indoorgs get-tools` (고정 버전 내려받기·SHA256 확인·C:/tools 에 풀기, 12-18). 실제 다운로드는 PC 확인 필요 |
| R5 | 공개 데이터 결과 표 (PSNR + 비침 + 기하 F1)를 README 에 | 클라우드 + PC | R2 뒤 |
| R6 | 공개는 `scripts/export_public.py` 로 새 저장소, 새 이력으로 한다. 이 저장소에는 현장 사진 약 300MB(experiments/), 로그, 노트가 이력에 남아 있다 | 사용자 | 결정 대기 |
| R9 | README·USAGE 의 GUI 스크린샷 3장이 옛 화면: 이름이 IndoorGS, 시작·완성본 화면은 한국어 UI(지금 GUI 는 영어). 처음 보는 사람이 못 알아봄 → 공개본(FloorSplat) GUI 로, 합성 도면 "hall" 프로젝트에서 영어 화면 3장(시작·도면+경로·완성본) 다시 찍기. 다시 찍을 수 있게 스크립트로 | 클라우드 | **완료 (12-20)**: `scripts/gui_screenshots.py` (합성 hall 도면·더미 영상·벽 점 결과로 GUI 를 띄워 Playwright 로 3장, 2배 해상도). 공개본에서 돌려 위에 FloorSplat 이 찍힘. UI 바뀌면 다시 돌리면 됨 |
| R7 | GUI 스크린샷 `docs/img/gui_2_plan_route.png` 은 실제 건물 대피도라서 합성 도면으로 다시 찍어야 한다 | 클라우드 | 완료 (PC, 12-18): plan_synth "hall" + 더미 영상, 공개본에 다시 포함 |
| R8 | 영어 문서: CONTRACT·TECH_REPORT·USAGE 가 대부분 한국어이고, 내보내지 않는 파일을 가리키는 링크가 있다 | 클라우드 | 일부 (12-18): 설정 전체 영어 참고서 `docs/SETTINGS.md` 를 config.py 주석에서 자동 생성(`scripts/settings_reference.py`, 낡으면 테스트 실패), QUICKSTART·README·공개본에 연결. 남은 것: USAGE 의 GUI 안내·CONTRACT·TECH_REPORT 영어. USAGE 영어판 `docs/USAGE_EN.md` (12-18). TECH_REPORT 영어판 `docs/TECH_REPORT_EN.md` (12-19). CONTRACT 영어판 `CONTRACT_EN.md` (12-19). 영어 문서 모두 갖춤 → 완료 |
| R9 | 시야각을 카메라 내부값에서 읽기 (seams.py VIEW_HALF_DEG 45 는 Osmo 기준), 시간 추정을 GPU 에 맞추기, status 표 정리 | 클라우드 | 대부분 완료: 구간별 시야각 `seams.section_half_fov` (merge 가 사용), 시간은 `preflight.gpu_factor`·화소 수 비례. status 는 설정이 바뀐 완료 단계를 `done*` 로 표시하고 다시 돌리는 명령을 보여 줌 (12-18) |

## 품질·속도 (차별점 강화)
| # | 할 일 | 근거 | 상태 |
|---|---|---|---|
| Q1 | 노출 보정(luma) 확인 후 joint 에 적용 | LighthouseGS, RESULT_PREP | 큐 8 → 2 |
| Q2 | flat_seed 기본값 여부 | RESULT_PREP (비침 19.4 → 3.1%) | 큐 5·6 뒤 결정 |
| Q3 | 도면 없는 방에도 벽 씨앗 | flat_seed 가 방에서는 꺼짐 | 구현됨 (walls.detect, 기본 끔), PC 검증 큐 10 |
| Q4 | 정합 속도 (구간당 3~4 시간, link 8 시간). 다른 앱과 가장 큰 차이. LingBot 경로를 더 쉽게 켜고 검증 범위를 넓힌다 | TECH_REPORT | 조사. link: `link.ba_backend: caspar` (COLMAP 4.1+ GPU BA, 기본 끔, 12-19) → PC 측정 대기 (FABLE_QUEUE P37) |
| Q5 | 기하 정확도 지표 (Chamfer/F1)를 공개 데이터에서 | IndoorGS 논문 지표 | InteriorGS 토큰 대기 |

## 공개 데이터 후보 (라이선스 먼저 확인, 데이터는 커밋하지 않음)
- InteriorGS: 비상용 연구만, 재배포 금지. 평가용으로만 쓴다(Hugging Face 무료 토큰 필요).
- 직접 찍은 두 번째 건물: 라이선스 문제가 없고 실제 사용과 가장 가깝다. 가장 좋은 검증이다.
- Mip-NeRF 360 room/kitchen/counter, Deep Blending playroom: 단일 공간이다. 구간 조립은 검증하지 못하고 일반 입력 처리만 확인할 수 있다.
