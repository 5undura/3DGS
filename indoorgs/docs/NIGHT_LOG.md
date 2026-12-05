# 자율 진행 기록 (2026-11-27 밤 ~ 11-28 아침)

지운 요청: 내 아이디어(도면을 정합 전에 잡아 카메라 튐·울퉁불퉁한 벽 방지 등) 확인, 정확도 높이기, 할 것 없으면 UI.
규칙: 내(Claude) 아이디어는 구현하지 않고 맨 아래 "제안"에만 적음. 합성 데이터는 실내(복도·방). GPU 없음(CPU, pycolmap 4.2.1).

## 요약 (계속 갱신)
| 시각 | 단계 | 결과 | 커밋 |
| --- | --- | --- | --- |
| 11-27 | 벽 평탄화 구현 (면 다시 맞추기·초기 점 심기·벽에 붙이기), 어휘 트리 오프라인 대응 | 테스트 176 통과 | e4f5b96 |
| 11-28 | 면 메우기(repair): splat-repair Fast Fill 방식을 도면 면에 맞게 옮김, 파이프라인 snap 뒤 | 테스트 189 통과, 300만 개 약 20초 | (이 커밋) |
| 11-28 | 정합: 두 번 정합 + 동선 자세로 짝 검증 (`colmap/pair_verify.py`, register `pair_verify` 기본 켬), sequential `quadratic_overlap 0` 버그 수정, 최종 모델 수평 맞춤 + 제약에 직접 맞춤(`aligned`) | 테스트 288 통과. 합성 v4 로 시험판과 통계 같음 (가짜 짝 7322 → 114), 직접 맞춤 166장 0.5 m 안·1 m 넘는 사진 0 | 7557406 |
| 11-28 | Fable 검토: 직진 구간 수평 맞추기 오류(최악 100° → 0.15°), priors 변경·--rerun 시 낡은 1차 결과 재사용, mapper 폴백 시 aligned 오표시, 검증 설정 변경 시 옛 검증 재사용 수정 | 테스트 295 통과 | a112eec, eea85ad |
| 11-28 | 끝까지 확인(e2e_v4): 실제 register 단계 코드(pycolmap shim) → diagnose → walls | 255/261장, 틀림 0, 순간이동 0 (예전 한 번 정합: 뒤집힘·순간이동 10). 벽 4면 맞춤(모델 안 0.3 cm), 도면 좌표로는 동선 축척 4.8% 오차로 옆 벽 5~7 cm·천장 11 cm 안쪽 | (이 커밋) |
| 11-28 | 제안 구현 (지운 승인): walls 축척 확인 `scale_check` + 먼 끝 벽 2차 탐색 `fit_scaled` (초기 점은 기본 안 심음), diagnose `far_from_prior` 문턱 = 직접 맞춤 잔차 x 5 (1~2 m) + 뒤집힌 모델이면 실패 | e2e_v4 다시: 끝 벽 2/2 맞춤 (모델 안 오차 0.4~1.6 cm), 축척 경고 0.941. 맞는 사진 오삭제 18 → 8. 한 번 정합(plain) 뒤집힘 잡음 (위 방향 z -0.84), pv 통과 (+0.98). 테스트 +8 | (커밋 안 함) |
| 11-28 | 정합 속도: 1차 솎아 정합 `register.pass1_stride`(기본 3, `--Mapper.image_list_path` + 같은 모델 안 보간) + 2차 `pass2_mapper: global`(실험용) | v4 seed 3개: stride 3·5 incremental 모두 틀림 0·순간이동 0, stride 1 은 3번 중 2번 접힘(이전 255/0/0 재현 안 됨). 1차 147 → 26 s, 전체 713 → 482 s. global 2차 5배 빠르나 seed 따라 121장 틀림. 실제 1,380장 추정 6~7 h → 약 3.8 h. 테스트 325 (`experiments/e2e_v4/SPEED.md`) | (커밋 전) |
| 11-28 | 후처리 뒤 짧은 재학습 단계 `finetune` 구현 (fill 뒤·merge 앞, Brush `init.ply` + `--start-iter`, 1000 반복, 늘리기 없음·학습률 고정, LichtFeld 는 건너뜀). merge 는 유효한 `finetune/splat_ft.ply` 우선. `walls.snap`·`flatten` 은 안 적으면 finetune+Brush+seed 일 때 켬 | 테스트 통과 (finetune 8개 추가). Brush 옵션 이름은 v0.3.0 소스로만 확인, PC `--help` 확인 필요 | (커밋 전) |
| 11-28 | 동선 고정 정합 `register.mode: anchored` (실험용, 기본 아님): 동선 위치 + 상대 회전 평균(짐벌 롤 0, 약한 동선 요)으로 자세 먼저 → 동선 6 m·요 60° 안 짝만 `matches_importer` → 자세 고정 `point_triangulator` → `pose_prior_mapper --input_path`(제약 sigma x4). shim 에 matches_importer·point_triangulator·bundle_adjuster·image_registrator | v4: register 139 s vs 482 s, 255장·틀림 0·순간이동 0 (seed 3개). 동선 +1 m 은 anchored 0 vs 기본 59장 틀림, **고정점 +2 s 는 anchored 126장 틀림** (기본 0) → 기본 안 바꿈. BA 반복·창 BA·점 줄이기는 이득 없음. 1,380장 정합 추정 0.1~1.2 h (`experiments/anchored/RESULTS.md`) | (커밋 전) |
| 11-29 | anchored 보강 (지운 승인 2건): 반대 방향 짝(같은 벽을 반대쪽에서 본 사진)을 매칭해 회전을 알고 이동 방향만 RANSAC 으로 거름 → 조각 사이 3D 점 축척 비 + 고정점 구간별 동선/모델 거리로 동선 시간 검사(8% 넘으면 한국어 경고, 고정점별 추정 시간 오차, diagnose·report 표시) → 고정점 선 위 거리를 다시 나눈 `priors_retimed.json` 으로 그래프부터 한 번 더 | v4 고정점 +2 s: 126 → **0장 틀림** (seed 3개, 정합 +60 s). 좋은 동선·+1 m·돌려 찍기 경고 없음(2.3~4.2%), 결과 그대로, 짝 매칭 +7 s. 반대 방향 짝 1,300 → 290 통과, 가짜 0. 테스트 358 통과 (`experiments/anchored/RESULTS.md` 7절) | (커밋 안 함) |
| 11-28 | 도면 사진 불러오기: 영역 분할(복도·방 박스·문·믿음) + 마법봉(`/api/plan/wand`) + 합성 대피도 생성기, GUI 선택·삭제·촬영 안 함 | 합성 16장 복도 IoU 0.52→0.92, 헛것 8.1→1.3개, 문 95%. 실제 학생회관 사진 58조각→복도1+방22 (번호 방 19개 중 16개 맞음). `experiments/plan_import/RESULTS.md` | (커밋 전) |
| 11-29 | Fable 검토 4번 (지운 승인): diagnose 회전 튐(사진 하나만 튐 = 그 사진, 두 사진 사이 튐 = 양쪽, 문턱 max(15°, 둘레 회전 속도 x5)) + 3D 관측 부족(< min(30, 중앙값 x0.1)) + 사진별 재투영 오차 큼(> max(2 px, 중앙값 x3)) → data_clean 에서 뺌, 15% 넘게 걸리면 경고만. diagnose.json·report 표시 | 합성: 40° 돌린 사진 2장만 잡음, 걸음당 3° 부드러운 돌기는 안 잡음, 조각째 돈 곳은 경계 두 장. 테스트 +6 | (커밋 안 함) |
| 11-29 | Fable 검토 5번 (지운 아이디어 확장): 도면 벽을 축척·수평 기준으로 `walls/plan_align.py` — 마주 보는 맞춘 면 쌍으로 모델→도면 닮음 변환(축척·회전·이동, 잘못 잡은 면 빼기)을 맞춰 `planes.json plan_align` 에 기록, merge 가 도면 구간 PLY 에 곱함 (`walls.plan_align`, 기본 켬, 학습·snap 은 모델 좌표 그대로) | 합성 v4 (e2e_v4·v5 pv/pv_s1 4개): 축척 1.062, 맞춘 면 정답 오차 평균 23.2 → 6.3 cm (옆 벽 +5~7 → −1.3 cm, 천장 +11 → +2.5 cm, 끝 벽 +21/+94 → −9/−19 cm = 도면 자체 오차 10/20 cm), 카메라 도면 오차 중앙 0.31 → 0.08 m, 0.5 m 넘는 사진 91 → 0. 기울기는 원래 0.15° 라 거의 그대로(합성 1° 기울임은 0.02° 로). `experiments/plan_align/RESULTS.md` | (커밋 안 함) |
| 11-29 | 학습 쪽 (Fable 검토 a~d): Brush `--eval-every`·`--eval-save-to-disk`, LichtFeld `--eval` 을 --help 검사에 추가(앞부분만 맞는 옵션은 없음으로), `train.eval_split`(기본 true = 8장마다 1장 평가, 최종은 false), `examples/first_run/project.yaml`(기준선 먼저 + 사다리), `walls.snap`·`flatten` 자동 켬 없앰(근거 +0.24 dB 1회 = 잡음), 벽 비침 % (`walls/repair.wall_seethrough`, 광선 확인) 를 stats.json·report 에 | 테스트 통과 | (커밋 안 함) |
| 11-29 | 구간 촬영 범위: `sections/<name>/scope.json` (GUI 동선 탭 "범위" 도구로 방 클릭, `/api/sections/{name}/scope`) 또는 `project.yaml` `rooms` (둘 다 다르면 오류). walls 가 자동(카메라) 대신 씀, planes.json `rooms_source`. merge 가 도면 구간 둘 이상이면 범위 방 + 0.3 m 밖 스플랫을 뺌(문 둘레 1 m 남김, `merge.crop_to_scope` 기본 켬), layout.json `crop` 에 kept·dropped | 테스트 410 통과 (+8) | (커밋 안 함) |
| 11-29 | Fable 검토 승인분 (정합): `runner.run` timeout 이 무시되던 버그 수정 (출력 읽는 중에도 시간 넘으면 자식까지 끝냄: POSIX 프로세스 그룹, Windows taskkill /T). 2차 `register.pass2_priors`(false = 일반 mapper + 수평·제약 맞춤) 옵션 + 접힘 검사 `colmap/fold.py`(1 m 넘는 비율·잔차·순간이동·1차 회전 차) → 접히면 `--Mapper.random_seed` 바꿔 최대 `fold_retries` 2번, 접힌 시도는 옆으로, register.json `pass2_attempts` | 2차 seed 3개씩: v4 일반 mapper 8/9·pose_prior 7/9, **3배 촘촘 일반 mapper 1/3·pose_prior 3/3** → 기본 `pass2_priors: true` 유지(승인 요청은 false, 지운 결정 필요). 접힘 검사 43개 중 틀린 15개 모두 잡음, 맞은 28개 중 1개 오판. 새 기본 v4 정합 449 s (11-28 482 s). 테스트 +23 (전체 411 통과) (`experiments/e2e_v4/SPEED.md` 4·7절) | (커밋 안 함) |
| 11-29 | 후보 짝 거리 띠 `register.candidates: strata` (3 m 안 모두 + 12 m 까지 3 m 띠마다 6장에 1장 → matches_importer, 옵션). v4 3배 촘촘(781장) 렌더 + `fork_candidates.py` 로 1차까지 같게 비교 | 접힘 수 spatial 과 같음 (v4 1/3·1/3, 촘촘 2/3·2/3), 매칭 183 → 52 s, 촘촘 728 → 563 s. "가까운 300장이 먼 짝을 빠뜨려 접힘" 은 합성에서 확인 안 됨 → 기본은 spatial 유지 (`SPEED.md` 5·6절) | (커밋 안 함) |
| 11-29 | 실제 크기 자동 (지운: "실제 크기는 옵션, 몰라" + "순자 할매도 쓰게"): 도면 사진은 네 점만 → 문·복도 폭으로 대충 축척(`space/plan_scale.py`, `source.scale` estimated), 화면엔 "크기는 자동으로 맞춥니다." 한 줄·실측은 접힌 "실제 길이를 아시면 (선택)". 정합 뒤 바닥 위 카메라 높이로 k 재기(`colmap/scale_cue.py`) → register 가 바닥 z=0, walls 등은 천장·문 높이 x k, merge 가 building.ply 를 1/k 배 (`layout.json scale`). 실측 도면은 예전 그대로 | 합성 v4 도면 k 0.4~1.4: 틀린 사진 0, 크기 오차 −58~+46% → **−6.3~−0.6%** (남는 것 대부분 들고 찍은 높이 가정 1.4 vs 1.45). 사진 축척 추정은 거칠다: 합성 중앙 10~20%, 최대 116%, 실제 학생회관 대피도 약 0.5~0.6 배. 테스트 430 통과 (+19, `experiments/scale_auto/RESULTS.md`) | (커밋 안 함) |
| 11-29 | 추출 최대 장수 `extract.max_frames`(기본 1100, 근거: 예전 복도 1 정합 1,100장 OK, 2,878장 매칭 10 h+ 멈춤): 두 번 읽기(후보·움직임 → 솎아 고른 것만 저장), 시간 반·누적 움직임 반 좌표의 칸마다 가장 선명(강제 후보 x0.85) → 빈틈 > max(1.5 s, 2.5x길이/예산) 메우고 넘치면 빼기, done.json `thin`. path.json 고정점 point·s 둘 다면 point 쓰고 경고 (전엔 prior 멈춤) | 합성 후보 2,273장 → 1,100장 7 ms, 최대 빈틈 1.4 s, 회전 구간 비율 유지. 테스트 454 통과 (+12, `tests/test_a_extract_thin.py`). 실제 영상 미확인 | (커밋 안 함) |
| 11-29 | GUI 한 화면(포토샵식, 지운: "탭 나누지 말고 시스템이 알아서", "심플하게"): 탭 5개 → 위 막대(☰ 메뉴·만들기 ▶+진행 막대·완성본 보기) + 왼쪽 도구(V R D P M H, ⋯ 안 W S Z) + 가운데 캔버스(도면/입체/완성본 점) + 오른쪽 레이어(구간·눈·상태)·속성 + 아래 영상 시간 막대("여기 있었음 표시" = 고정점). 끌어다 놓기: 대피도 사진 → 도면 테두리 자동 찾기(`plan_import.auto_corners`)+초안, 영상 → videos/ 복사 + 구간 자동(`gui/workspace.py`, `/api/videos/upload`·`sections/add`·`project/switch`·`notices`·`results/points`). 자동 저장·Ctrl+Z, 길만 그려도 처음·끝 자동 표시, 할 일 안내·알림 | 실제 학생회관 대피도 사진: 네 점 없이 0개 → 자동 테두리로 방 21개·문 4개. Playwright 로 도구 전부·불러오기·영상 추가·실행 실패 알림·완성본 보기 확인 (`docs/img/gui_*.png`). 테스트 458 통과 (+16) | (커밋 안 함) |
| 11-30 | fill 벽 바탕층을 맞춘 벽 면 뒤 1.5 cm 에 (`fill.walls: fitted`, 기본 켬): 안 덮이고 본 칸만, 사진 투영 색 원판, 문 구멍 제외 | mini3dgs: 정상 B 0.00 / A −0.06 dB, 비침 0.94→0.64%, 벽 구멍 장면 +6.0 dB, 예전 벽 바탕층 −2.4 dB. 테스트 465 통과 (`experiments/wall_backdrop/RESULTS.md`) | (커밋 안 함) |
| 12-01 | 실제 영상(복도 1·2, RTX 5070) 고침 — 합치기·정리·GUI (지운 승인): merge 기본을 방 자르기 → **촬영 위치 나누기**(`merge.split: trajectory`, 카메라 중심이 수평으로 가까운 구간만, 이음부 0.5 m 안은 본 시점 많은 쪽, `split_bias` 손 보정, `crop_to_scope` 기본 끔). 도면 구간 **이음부 맞춤** `seams.py` (바닥 수평 3도·0.3 m, 벽 방향 → 도면 8도, 이음부 벽 단면 상호상관 이동 2.5 m), 문 ICP 는 수평만. `cleanup.enabled: auto` (Brush 만, LichtFeld 끔), fill 은 입력(fill.json source)이 바뀌면 다시. GUI 만들기 전 확인 창(`/api/run/plan`: "정합 처음부터 다시 (2시간~7시간)") | 합성 ㄱ자 두 구간: 5도+12 cm+0.4도+1.2 m 주입 이음부 오차 1.21 m → **0.3 cm** (예전 문 ICP 1.22 m, 바닥만 12 cm 일 때 ICP 가 기울기 0.15°·회전 0.41° 를 새로 만듦). 나누기: 먼 흐린 겹침 11,382 → 0, 구멍 0.14 → 0.23%; 배치가 틀린 채 방 자르기는 B 벽 29.5% 구멍. 한도 밖(3 m) 이동은 잘못 맞춤. 정리: 도면과 4.9도 어긋난 흰 벽에서 'air' 가 벽 칸 3% 를 지움. 실제 데이터 미확인 (PC_CHECKLIST 1⅜). 테스트 +15 (`experiments/real_fixes/RESULTS_merge.md`) | (커밋 안 함) |
| 12-01 | 실제 영상(복도 1·2) 고침 — 정합·진단 (지운 승인): **재방문 보정 단계** `register.refine_revisits`(기본 켬, 팀원 `1_refine_poses.py` 를 register 7) 로: db.db 먼 짝을 2차 모델의 같은 점 3D 거리 < 0.6 m 로 다시 고름(닮은 다른 곳 뺌) → 삼각측량+BA 80→4 px 5번(내부 파라미터 고정) → 원래 좌표, `refine.done`, 나빠지면 안 씀), 짝 검증 `verify_unknown: loose`(기준 없는 짝을 12장 보간 기준으로 검사, 없으면 지움; 동선 3 m + 진행 방향으로 살리기는 실험용 `verify_unknown_max_m`), 접힘 판정을 동선 오차에 맞춤(far_m = 3 x 동선 오차, 1차 조각 요 빼기) + 문제 구간 사진 번호를 register.json·로그에, `fold_retries` 자동(pose_prior_mapper 면 0)·같은 결과면 멈춤, diagnose 재방문 일관성(같은 점 3D 거리 + 에피폴라, 50장 묶음, 경고만) + 접힘 경고 옮김, COLMAP 로그 줄마다 flush | 재방문 합성(대충 그린 동선 0.83 m, 1차 구멍): 예전 방식이 실제로 만든 20 cm 이중상 → 보정만 2분에 0.2 cm, 진단은 3D 거리로 잡음(에피폴라는 0.5 px 로 못 봄). 기준 없는 짝을 살리면 접힘(keep 84, 3 m 87, 3 m+방향 0/91장) → 기본 안 살림, 1차 구멍이 길면 다시 지난 구간 66~73장 빠짐(남은 문제). 접힘 다시 매기기: 대충 그린 동선에서 맞은 모델 헛경고 22/22 → 0/22(재방문 장면 4/5 → 0/5), 진짜 접힘 21/21 유지. 실제 영상은 아직 (PC_CHECKLIST 1¼). 테스트 +15 (`experiments/real_fixes/RESULTS_register.md`) | (커밋 안 함) |

## 단계별 상세

### 핵심 아이디어 검증 1-2: 도면(동선)으로 카메라 순간이동 막기 — `experiments/prior_matching/RESULTS.md`
- 지금 방식(동선을 정합에 약한 제약으로만): 새 합성 복도 v4 에서 261장 중 121~132장. 효과 없음.
- **두 번 정합**(1차: 앞뒤 20장 + 동선 제약 → 1차 자세와 안 맞는 짝 삭제 → 2차): **255장 맞음, 틀림 0, 순간이동 0** (변형 15번 모두).
- 동선의 역할: 1차가 복도 끝에서 두 조각으로 끊겨도 같은 도면 좌표에 놓아 줘서, 떨어진 짝을 검증할 수 있게 함.
- 덤으로 찾은 것: COLMAP 4.2.1 sequential 기본값(quadratic_overlap 1)이 1·2·4·8… 장 간격만 이음 → 가짜 짝 원인. 일직선 동선은 축 둘레 기울기를 못 잡음(최대 175°) → 짐벌 수평으로 해결.
- src 반영 완료(register `pair_verify`). 한계: 합성 복도 1개, 방 안 제자리 회전 촬영 미시험, 실제 영상 미시험. 옵션 이름은 PC `-h` 확인 필요.

### 핵심 아이디어 검증 2-2: 버그 수정 + 후처리 뒤 짧은 재학습 — `experiments/wall_ab/RESULTS2.md`
- 고침: 벽 색 기준 넓이 가중(버그1), refine 가장 뒤쪽 층(버그2, 포스터 벽 4.5 → 0.5 cm), 흰 벽 맞추기(버그3, 8 → 12/12 면),
  repair 카메라 광선 덮임(버그5, A 메운 수 2,603 → 355, −2.83 → −0.67 dB). 테스트 267 → 275 통과.
- 12면 seed: B 38.26 → **38.86** dB (새 시점 34.81 → 36.04, 스침 26.90 → 28.78).
- 학습 뒤 후처리만: 여전히 손해 (B snap −4.4 dB). **후처리 + 1000 반복 재학습 > raw + 같은 재학습**:
  B snap+FT 테스트 +0.24 / 스침 +0.92 / 벽 두께 4.6 → 2.7 cm, A 부유물 지우기 묶음+FT +0.92 / 스침 +2.2.
- 기본값 변경: snap·repair·remove_behind·flatten 끔, cleanup [floaters]. Brush 0.3 은 `init.ply` + `--start-iter` 로 재학습 가능 (PC 확인 필요).

### 핵심 아이디어 검증 2: 벽 처리가 화질을 올리는가 (CPU 소형 3DGS, 흰 벽 복도+방) — `experiments/wall_ab/RESULTS.md`
| 단계 (초기 점 심기 B 기준, 누적) | 테스트 PSNR | 새 시점 | 비스듬히 20장 | 비침 |
| --- | --- | --- | --- | --- |
| A 초기 점만 | 35.23 | 31.55 | 23.41 | 1.11% |
| **B 초기 점 심기 (seed)** | **38.26** | **34.81** | **26.90** | 1.96% |
| B + 벽에 붙이기 | 36.72 | 33.74 | 26.41 | 3.63% |
| B + 정리 | 35.98 | 33.31 | 27.03 | 4.02% |
| B + 메우기(텍스처) | 35.92 | 33.27 | 26.90 | 3.90% |
- **도면 면에 초기 점 심기는 확실히 좋음: +3.0 dB (새 시점 +3.3, 비스듬히 +3.5).** 도면을 미리 잡은 효과가 숫자로 나온 부분.
- **학습 뒤에 고치는 단계는 기본값으로는 손해.** 벽에 붙이기 -1.6 dB (대부분 "납작하게"에서, 옮기기만은 -0.15),
  메우기 -0.8~-2.1 dB. 학습된 스플랫이 흰 벽을 벽 뒤 15 cm 넘는 곳 가우시안(불투명의 14%)으로도 그리고 있어서,
  붙이거나 지우면 그 조합이 깨짐. 벽 뒤 지우기는 안전장치(2%/20%) 덕분에 거의 안 지워 영향 작음 (끄면 -7 dB).
- 정리 중 부유물 지우기는 비스듬한 시점에 도움 (+0.8~+3.0 dB), 정면은 -0.6~-1.4 dB. 바늘·거대·SH 는 이 장면에선 영향 작음 (바늘 1.3% 뿐).
- 찾은 문제: ① 벽 색 기준이 가우시안 개수 중앙값이라 포스터 칸에서 '벽 색'이 포스터 색이 됨 (색 검사가 거꾸로)
  ② 튀어나온 포스터 점 때문에 면이 0.76도 기욺 ③ 흰 벽은 점이 없어 면 맞추기가 안 돼 정작 흰 벽엔 seed·snap·repair 가 안 들어감
  ④ repair 가 ±6 cm 밖에서 그려진 멀쩡한 벽을 구멍으로 봄.
- 한계: 작은 해상도·짧은 학습·시드 1개, 0.2 dB 이하는 잡음.
- 다음: 위 문제 수정 + "고친 뒤 짧게 다시 학습(fine-tune)"하면 손해가 이득으로 바뀌는지 실험. 결과 보고 기본값 정함.

### 핵심 아이디어 검증 1: 위치 제약이 순간이동을 막는가 (실제 COLMAP, 합성 실내 복도) — **지금 구현으로는 못 막음**
- 장면: 24 x 2.4 x 2.7 m 복도, 261장(갔다가 돌아옴, 멈춰 둘러보기, 천장·바닥 보기), 양 끝 8 m 를 180도 대칭으로 만들어 헷갈리게.
- 결과 (v3, 246장 등록 중 맞게 등록된 수): exhaustive 123 / sequential 123 / **exhaustive + 위치 제약 125** / 틀린 동선 + 제약 120.
  -> 제약을 줘도 복도 먼 쪽 절반이 가까운 쪽 위로 **접힌 채** 도면에 놓임. 맞게 등록된 사진이 안 늘어남.
- 이유: COLMAP pose_prior_mapper 의 제약은 번들 조정의 약한 항일 뿐, 사진을 붙이는 단계(PnP)·매칭 짝 고르기는 그대로.
  가짜 짝 7074개 중 6413개가 "갈 때와 올 때, 서로 반대 방향을 보는 사진" 사이. 수천 개의 틀린 대응을 제약이 못 이김.
- 좋은 점: 모델이 도면 좌표라 diagnose 의 "제약에서 1 m 넘게 멂" 검사가 틀린 사진 114장을 모두 찾음(오경보 16).
- find_teleports 는 튄 지점만 셈 -> 120장이 통째로 접혀도 5곳. 복도 1 의 "7~12곳" 도 실제 틀린 사진은 더 많을 수 있음.
- pycolmap incremental_mapping(use_prior_position) = CLI pose_prior_mapper (도면 좌표 정렬 포함) 확인. write_pose_priors 값 261장 일치.
- 한계: 합성 장면이 실제보다 어려울 수 있음 (가짜 짝을 정답으로 다 지워도 절반 가까이 틀림 -> 둘러보기·천장만 보기 구간의 기하가 약함).
- 다음: 동선으로 **매칭 짝 자체를 거르는** 방법(거리·방향)과 제약 세기를 Fable 과 같이 검토·실험 (아래).

### UI (GUI)
- 결과 화면에 [보고서 | 벽·정리 | 면 텍스처] 탭: 면 맞춤 표(5 cm 넘게 다르면 빨강), 도면 대 맞춘 벽 그림(이동 10배 화살표),
  벽에 붙이기·정리·메우기 통계. 면 텍스처 보기 + 출처(사진/메움/칠함) 겹쳐 보기.
- 프로젝트 화면에 벽 평탄화·정리 켬/끔, band, color_tol, 정리 단계 체크 -> project.yaml 해당 줄만 바꿔 저장 (주석 유지, 검사 후 저장).
- headless Chrome 으로 화면 표시 확인, 버튼 클릭·저장은 테스트로만.

### 학습 후 자동 정리 (cleanup) — 지운 요청 (줄무늬·부유물·얼룩 자동 처리)
- 순서: train → snap → **cleanup** → repair → fill. 도면 좌표가 아닌 구간에서도 돎. 결과 `splat_clean.ply`, 지운 것만 `removed_clean.ply`(확인용).
- 바늘 쪼개기: 긴 축/중간 축 > 10 을 비율 3 조각들로 (축 방향 알파 보존). 합성 벽 5° 비스듬히 볼 때 래스터 오차 0.077 -> 0.015, 정면 덮임 변화 ±3%.
  스플랫 수는 바늘 비율 11/13/16% 일 때 +77/91/112% (지운 지시: 제한 없음, PC VR 이라 지금은 괜찮음. 기록만).
- 부유물: 저장소 `tools/fill/clean_section.py` 기준 C(사진보다 앞 허공), D(관측 표면에서 17 cm 넘게 떨어진 허공) + 카메라 앞 안개,
  작은 떨어진 덩어리, 옅고 큰 고립 덩어리. 면에서 10 cm 안은 보호 (도면 면은 맞춘 면·못 맞춘 면 모두 보호용으로 넘김).
- 거대 스플랫: 옅으면 지우고 진하면 쪼갬. SH 튐: 고차 SH 가 밝기에 비해 지나치면 0.3 배.
- 300만 개 약 13초 (사진 기준 C 는 100장당 +19초).
- 주의: 도면 좌표가 아닌 구간은 축척을 몰라 미터 문턱이 근사치 (로그 경고).

### Fable 검토 (벽 처리 코드) -> 9개 모두 수정 (테스트 235 통과, 새 회귀 테스트 21개는 수정 전 코드에서 모두 실패 확인)
수학·규약(회전, 쿼터니언, 스케일 축, PLY 순서, 텍스처 방향)은 문제 없음. 실제 버그 8개 (재현 스크립트로 확인):
1. 맞추지 못한 면(도면 그대로)을 믿고 벽 뒤 지우기 -> 도면 천장 2.6 m / 실제 2.8 m 면 실제 천장 100% 삭제
2. 같은 원인으로 repair 가 실제 벽 6~8 cm 앞에 두 번째 벽을 만듦, seed 도 맞추지 못한 면에 심음
3. 설정을 꺼도 낡은 data_seed 로 학습 / 4. fill·merge 가 낡은 splat_repaired.ply 를 고름
5. 두 방이 공유하는 벽에서 한쪽 면이 반대편 면에 맞춰짐 / 6. 문 구멍이 꺾인 벽 조각 하나에만 뚫림
7. "도면 좌표인가" 판정이 단계마다 다름 / 8. planes.json 없을 때 repair 예외
+ 법선 쪽 축이 가장 긴 바늘은 4 mm 점이 됨 -> 바늘 쪼개기에 넘기도록
- 수정 요점: 정합 점으로 맞춘 면(fit)만 지우기·붙이기·심기·메우기에 씀. 지우기 상한(면 이웃 20%, 전체 2%), 바닥·천장은 실제 밀도 봉우리 확인,
  repair 는 ±0.3 m 안에 이미 덮였으면 구멍 아님, data_seed 는 원본 모델 정체(images.bin sha1) 확인 후에만, PLY 선택은 설정·시각 확인,
  등을 맞댄 공유 벽은 방 쪽으로 점 배정, 문 구멍은 구간 겹침, 도면 좌표 판정 통일, 방 안 비율 50% 미만이면 snap 건너뜀.

### 면 텍스처로 메울 색 정하기 — 지운 아이디어 (학습 후 포토샵 채우기처럼)
- `walls/facetex.py`: 벽 면을 1.5 cm 텍셀 이미지로 펼침. 색 우선순위 ① 실제 사진 투영(가림·입사각 검사, 사진별 노출 보정, 여러 장 중앙값)
  ② 어떤 사진에도 없는 곳은 PatchMatch(포토샵 내용 인식 채우기 계열) ③ 생성형 AI 는 나중.
- repair 가 새 스플랫 색을 이 텍스처에서 읽음. `walls/tex/<면>.png` 로 저장 -> 확인용 (고쳐도 다음 repair 에 반영되지만 필수 아님, 자동).
- 합성 측정 (6 x 2.6 m 벽, 타일 + 포스터, 사진 6장, 노출 0.85~1.18 배): 사진이 본 곳 PSNR 50.9 dB (노출 보정 없으면 38.0),
  메우기 오차(0~255) 사진 근처 PatchMatch 3.4 vs Telea 21.2, 좁은 통로로만 이어진 넓은 구멍은 무늬 위상이 틀림(26.5 vs 21.4, 한계).
- 시간: 사진 300장이면 약 50초 (디코드), PatchMatch 3 m² 1.4초.

### CPU 소형 3DGS (평가 도구) — `experiments/mini3dgs/`
- 순수 torch 래스터라이저(EWA, 타일, SH 2차) + 원본 3DGS 식 학습. 기울기를 수치 미분과 대조(상대 오차 < 1e-7).
- 상자 방 1500회: 테스트 PSNR 24.0 -> 32.6 dB, VR 식 새 시점 32.2 dB, 약 10분. 절대값은 실제와 비교 불가, 같은 설정 A/B 전용.

### 기존 아이디어 정확도 점검 (합성 실내) — `experiments/accuracy/RESULTS.md`
| 모듈 | 측정 | 고친 것 |
| --- | --- | --- |
| 동선 → 위치 | 오차 중앙값 0.20 m / 95% 0.47 m (멈춘 곳마다 고정점 2개). sigma 0.5/0.3 은 적절 | 방을 한 바퀴 돌아 입구 옆으로 나오면 끝 고정점이 선 시작에 붙던 버그 (오차 4.5 m -> 0.37 m) |
| 도면 사진 | 벽 오차 95% 0.10 -> 0.03~0.06 m, 복도 IoU 0.16 -> 0.98 | 색 화살표가 벽으로 잡힘, 바깥벽 0.1 m 안쪽, 계단 빗금이 벽을 끌어당김, 원근 보정 반 픽셀 |
| DXF·SVG | 닫힌 방 IoU 1.00 | (문 틈 있는 DXF 는 방이 안 닫힘 -> 제안) |
| 합치기 ICP | 이미 맞은 구간을 나빠지게 함 121/220 -> 8/220, 0.5 m 어긋남은 이제 거절 | MAX_CORR 0.3 -> 0.08 (두 벽면을 벽 두께만큼 붙이던 문제) |
| 보강(fill) | 메운 것은 구멍 안에만, 높이 = 도면 | (실제 바닥이 도면과 0.1 m 다르면 가라앉음 -> 제안) |

### 벽에 붙이기 수정 — 지운 의견 (액자 등 입체감 보호)
- band 6 cm -> **3 cm**, 그리고 **그 자리 벽 색과 비슷한 스플랫만** 붙임 (면을 1 m 칸으로 나눈 칸별 중앙값 색, 채널 최대 차이 0.12 이하).
- 테스트: 벽 2.5 cm 앞 갈색 액자 200개는 비트 그대로, 흰 벽 스플랫은 95% 넘게 붙음.
- 설정 `walls.band`, `walls.color_tol`.

### 면 메우기 (repair) — 지운 아이디어 (splat-repair 참고)
- 출처: github.com/NicolasDrum/splat-repair (Apache 2.0). `indoorgs/NOTICE`, `indoorgs/licenses/Apache-2.0.txt`, `walls/repair.py` 머리 주석에 고쳐 옮긴 함수 목록.
- 동작: 면마다 5 cm 칸으로 불투명 덮임(광학 깊이 합)을 재고, 덮임 < 0.5 인 칸(비치거나 빈 곳)을 둘레 0.25 m 의 멀쩡한 스플랫을
  **통째로 복사**(크기·회전·SH·불투명도)해 면 위에 놓음. 색은 면의 저주파 색 분포 차이만큼 보정(조명 얼룩 방지).
  학습 카메라가 볼 수 있던 칸만, 4 m² 넘는 구멍은 안 메움 (못 본 넓은 면을 지어내지 않도록).
- 파이프라인: train → snap(벽에 붙이기) → **repair** → fill. 결과 `splat_repaired.ply`, fill·merge 는 repaired > walls > splat 순.
- 합성 측정 (방 3개, 면 20개, 300만 개): 구멍 13.5 m² → 0 (카메라 없음) / 2.2 m² (복도 카메라 400대, 남은 곳은 카메라가 못 본 곳), 약 20초.
- 아직 확인 안 된 것: 실제 화질(PSNR·분홍 배경 비침)에 주는 효과 → CPU 소형 3DGS 로 측정 예정.

## 제안 (구현 안 함, 지운이 오면 물어볼 것)
- ICP: 법선이 반대인 짝 제외 / 바닥으로 높이·기울기만 맞추기 / 기본 끄기 (벽 0.1 m 는 어떤 문턱으로도 못 막음)
- fill: floor_z 를 walls/planes.json(정합 점으로 맞춘 바닥)으로 보정 — 실제 바닥이 도면과 0.1 m 다르면 메운 바닥이 가라앉음
- 동선 GUI "멈춤" 버튼(고정점 2개) 또는 영상에서 멈춘 구간 자동 제안
- diagnose far_from_prior 1 m -> 1.5 m (맞는 정합에서도 0.5~0.9% 빠짐) → 11-28 직접 맞춤 잔차 비례 문턱으로 대체 (아래)
- 도면 사진: 색 있는 픽셀은 벽 아님, 바깥 모서리 네 점이면 테두리 닿은 공간도 방으로
- DXF: 문 폭만 한 틈 잇기 또는 경고
- fill 덮임 반경에 학습 스플랫 크기 반영
- **바늘형 스플랫 쪼개기** (비스듬히 볼 때 줄무늬): 벽에 붙은 바늘형(긴 축/중간 축 > 10)을 같은 색의 짧은 스플랫 여러 개로 나눔. repair 기증자에서도 바늘 제외. (11-28 대화에서 물어봄, 답 대기)
- **[구현됨 11-28]** **축척 확인(e2e_v4)**: 마주 보는 벽이 둘 다 맞으면 도면 폭/맞춘 폭으로 동선 축척 오차 경고(이번 0.913). 먼 끝 벽은 탐색 범위를 거리에 비례해 넓히거나 옆 벽 축척으로 먼저 옮기기
- **[구현됨 11-28]** **far_from_prior 문턱을 직접 맞춤 잔차에 비례**하게 (1 m 는 맞는 사진 7% 뺌), diagnose 에 모델 뒤집힘 검사
- **도면에 없는 물체 보호**: repair 전에 칸을 사진에 다시 투영해 벽 색과 다르면(게시판·소화기 등) 메우지 않음.
- ~~**후처리 뒤 짧은 재학습 단계(finetune)**~~ **구현됨 (11-28, `stages/finetune.py`)**: snap(납작)·floaters 뒤 Brush `init.ply` + `--start-iter 30000 --total-steps 31000`, 학습률 끝값 고정으로 1000 반복. mini3dgs 에선 raw+재학습보다 +0.2~0.9 dB, 스침 +0.9~2.2 dB (RESULTS2 E). 옵션 이름은 PC 에서 `brush --help` 로 확인 필요. LichtFeld 는 밀도 조절 끄는 옵션 미확인. 넣으면 snap·flatten 기본값을 다시 켤 수 있음.

- 12-01 merge.far_crop (기본 켬): 실제 복도 1·2 에서 촬영한 곳 바깥 멀리 뜬 스플랫 → 합칠 때 도면 모든 방 + 1 m·바닥/천장 ±0.5 m 밖(도면 없으면 카메라 수평 8 m 밖)을 뺌. 방 단위 자르기(0.3 m)와 달리 벽 바로 바깥은 남김. tests/test_q_far_crop.py
- 12-02 LingBot-Map 2.0 (CC BY-NC) 자세 시험: 출력 읽기 `colmap/external_poses.py`, 비교 `colmap/pose_compare.py` + `experiments/lingbot/compare_poses.py`, `register.mode: external` (바깥 자세 → 짝 후보 → 자세 고정 삼각측량 → BA → 동선 맞춤 → 재방문 보정). 합성으로만 확인, 실습실 5090 WSL2 에서 실행 필요 (PC_CHECKLIST 1⅞). tests/test_r_external.py
- 12-02 사람이 고치기 GUI: 접힌 사진 구간 알림("#64~#105 → 체크포인트 하나 더") → 그 구간 보기(시간 막대 띠·길 강조) → "이 구간만 다시 맞추기"(`realign.py`, 매칭 그대로 짝 검증·2차부터), 이음부 2.5 m 넘게 어긋남 → "위치 손보기"(끌기 0.1 m·돌리기 1°, `manual_offset.json`, merge 가 자동 맞춤 앞에 곱함). tests/test_s_gui_fix.py
- 12-03 학습 사진 늘리기 (복도 1: 1,100장 중 약 820장만 학습 → 구멍·뜬 스플랫. 정합 안 됨 83 + "동선에서 멂" 75 + 평가 118):
  ① 앞뒤 프레임 재정합 `register.recover_neighbors` (기본 켬, `colmap/recover.py`): 빠진 사진·틀린 자세(순간이동·회전 튐) 사진을 앞뒤 정상 프레임으로
  예측(slerp·직선) → 짝을 앞뒤·예측 근처로 줄인 DB 사본에서 image_registrator → 예측 0.3 m·10°(+돌기 절반) 안만 받음 → 삼각측량·BA → 다시 판정.
  ② 진단은 동선·도면 거리로 안 뺌 (`diagnose.exclude_by_position: auto` = 접힘 판정일 때만 뺌). ③ `train.eval_split` 기본 false (최종 사진 전부, PSNR 은 true 로 따로).
  ④ report "사진 수" 표 (추출 → 정합 → 되살림 → 진단 → 학습). 5c5893e 고침: register anchored 동선 시간 검사·다시 나누기가 자동 끝 체크포인트를 영상 길이로 안 맞추던 것
  (`stages/prior.section_path`). 합성 결과 `experiments/real_fixes/RESULTS_recover.md`, 실제 확인 PC_CHECKLIST 1⁵⁄₁₆. tests/test_t_recover.py

- 12-04 far_crop 고침: 기준을 도면 모든 방(대피도 23개) → 찍은 방 + 모든 카메라 8 m 로 (안 찍은 방 자리 부유물), 뺀 개수가 늘 0 으로 기록되던 버그, 구간별 결과 merged/parts/<구간>.ply. tests/test_q_far_crop.py
- 12-04 LingBot 초기값 정합 #612~618 오류 고침: `register.external_clean` (바깥 자세의 갔다 온 구간 → 12장 이하 보간, 긴 것 uncertain + BA 전 먼저 등록, db 앞뒤 짝 회전 검사), 진단·재정합에 "갔다 온 구간" (둘레 중앙 걸음 기준). 합성 최종 틀림 81 → 0. `colmap/excursion.py`, `experiments/lingbot/RESULTS_fix.md`, tests/test_u_excursion.py
- 12-04 LingBot 자동 실행: 새 단계 `poses` (prior 와 register 사이, `register.mode: external` + 직접 준 바깥 자세 없을 때) 가 `tools.lingbot_*` 로 infer.py 를 돌려 `sections/<s>/external/lingbot` (Windows: --no-compile + flashinfer_shim). check·init·GUI '빠른 정합 (LingBot, 비상업용)' 토글·시간 추정. 기본 two_pass 그대로. `lingbot.py`, `stages/poses.py`, tests/test_v_lingbot.py
- 12-04 합치기 이음부 사진 맞춤 `merge.seam_image_align` (기본 켬): 이음부 사진을 앞 구간 모델에 image_registrator + 묶음 조정으로 붙여 B→A 닮음 변환, M_B = M_A S (벽 선·ICP 대신, 안 되면 예전). 합성 도면 거칠기(축척 1.1·1.5도·15 cm) 이음부 65 → 1.7 cm (벽 선 61 cm). 겹침 띠 불투명도 섞기는 안 함 (겹친 벽 2배, 반투명 그대로). `colmap/seam_register.py`, `experiments/real_fixes/RESULTS_seam_image.md`, tests/test_v_seam_image.py
- 12-04 새 시점 비침: 학습 시점 광선만 보던 "벽 비침 %" 옆에 "새 시점 비침 % (벽/바닥, 덮임<0.5·<0.9)" (repair.novel_views/novel_seethrough, stats.json wall_seethrough.novel, 보고서 열), fill 원판 판정 `fill.wall_judge: novel` + 맞춘 바닥·천장도 (`wall_floor_ceiling`), 기존 PLY 용 experiments/seethrough/measure.py (CPU, 그림), LichtFeld `--bg-mode random`·MRNF opacity_decay 조사 (PC_CHECKLIST 1⁹⁄₁₆). 근거 experiments/seethrough/RESULTS.md
- 12-04 LingBot 바깥 자세 정리 2차: 실제 복도 1(긴 구간 오탐, 1042→910)·복도 2(고개 돌림 보간 67장 25~46° 틀림) 보고 `external_clean`·`external_clean_db` 기본 끔, 켜도 회전만 튄 구간은 안 고침·위치 구간은 DB 확인 때만, 긴 구간은 DB 강한 증거 때만; 진단·재정합은 회전만 구간 경고만; 새 `external_guard` (마무리 뒤 자세 vs 처음 바깥 자세, 둘레보다 0.5 m·15° 벗어난 사진 → 앞뒤 프레임 재정합). 합성 BA 뒤 흐름 9장: 끔 5장 0.99 m 남음 → 켬 0장 2 cm. `colmap/excursion.py`, `experiments/lingbot/RESULTS_fix.md` 2차, README 9절, tests/test_u_excursion.py
- 12-04 LingBot 정합 3차: `register.finish_guard` (기본 켬, external·anchored 의 ba/windowed/none) — 관측 부족으로 뺀 사진을 예측(처음 자세를 모델에 맞춤/앞뒤 보간) 근처 짝만 남긴 db_pre/db_final 로 붙이고 0.3 m·10° 넘게 벗어나면 뺌, BA 전에도 먼저 붙여 빈틈 메움, BA 마다 덩어리 1 m 흐름이면 그 BA 안 씀. 합성 seed 1 흐름(#108~#201 최대 2.9 m)의 원인은 빈틈+2번째 BA 였음 → 3번 모두 마무리 뒤 틀림 0, 최종 276장 1~2 cm, 깨끗한 경우 등록 수 그대로. `stages/register.py`, `colmap/excursion.py`, `experiments/lingbot/RESULTS_fix.md` 3차, README 9절, tests/test_w_finish_guard.py

- 12-04 train.extra_args: 학습기 명령 끝에 옵션 덧붙이기 (같은 이름 --x= 기본 옵션은 빠짐). LichtFeld --bg-mode=random 비침 시험용
- 12-05 LingBot 깊이 (REVIEW N2·N3·N4, 합성만, `experiments/lingbot/RESULTS_depth.md`): `register.lingbot_depth`(기본 끔) — poses 가 `--no-depth` 를 빼고 4장마다
  깊이를 float16 으로 간추림(`indoorgs_depth.npz`), register 끝 `depth_step` 이 깊이 화소 → 원래 사진 좌표 → 모델 카메라 광선 x 프레임 축척(정합 점 기준, 모자라면 둘레 자세 축척)
  → `colmap/depth_points.npz` + 바닥·천장 RANSAC → register.json `depth_planes` (`ceiling_height_model`, merge 축척엔 아직 안 씀). 덮임 지도 `coverage.py` +
  `experiments/coverage/new_views.py` (면 칸 x 시점 칸, 추가 사진의 새 덮임 %, 구멍 예상 그림). `walls.depth_seed`(기본 끔) — 면과 4 cm 안·SfM 적은 칸에만, SfM 의 20% 까지.
  합성 v4 복도 (축척 흐름 6%, 잡음 1~3%, 반사 바닥): 바닥·천장 0.02~0.03 cm, 천장 높이 0.05 cm, 카메라 높이 0.4 cm (전체 축척 하나면 2.1 cm·1.3 cm), 거울상 후보 −2.68 m 는 안 고름.
  사진 4장마다 → 8장마다: 구멍 예상 7 → 31%. 깊이 초기 점 759개 (SfM 20%) 면 거리 중앙 0.4 cm·최대 2.2 cm, SfM 2개 이상 칸·바닥 아래 0. tests/test_x_depth.py (18개)
- 12-04 N1 VR 시점 비침 (`walls/vrview.py`, REVIEW 2-2): 막힘 = 면 ±5 cm 만 (면 맞춤 오차는 중심을 ±10 cm 까지 옮김), 면 뒤 5~50 cm 는 '뒤쪽 안개가 가림'(바닥 '바닥 아래 거울상') 으로 따로,
  시점 = 동선 둘레 1 m 격자 눈높이 1.6·1.2 m 에서 벽 정면·바닥 수직 아래·천장·8방향. 덮임<0.5·<0.9, 면 종류별, 최악 면. 합성: 벽 <0.9 Bh 59.5% 대 B 8.1% (예전 39.8 대 6.0),
  seed 없는 A 는 예전 15.5% → 65.4% (벽이 면 뒤 안개로 그려짐, 한 눈 렌더로는 안 보임). 300만 개 6면 47초. stats.json `wall_seethrough.vr`, 보고서 'VR 시점 비침' 열,
  `measure.py --vr` (그림 = VR 시점 전체 | 면 ±5 cm 만), `walls.vr_seethrough`·`vr_band`. 실제 PLY·사용자 눈 검증은 아직 (PC_CHECKLIST 1¹⁹⁄₃₂). experiments/seethrough/RESULTS_vr.md, tests/test_x_vrview.py
- 12-04 N5 크기·평가: `scale.known_length` (줄자 복도 폭·천장 높이·문 높이·두 점, 있으면 merge 크기를 이것만으로, 항목별 남은 차이 기록, 없으면 예전 그대로) +
  merge 뒤 구간끼리 천장 높이·복도 폭 2% 일치 검사 (`layout.json scale.consistency`, 보고서 빨간 경고). `colmap/known_length.py`, tests/test_x_known_length.py.
  `train.eval_list` (기본 null = 예전, "auto" = 프레임 순번 8의 배수 / 목록): 학습기(Brush·LichtFeld 모두 이름순 i % 8, 목록 옵션 없음 — 소스 확인)가 고정 사진을 고르게
  `data_eval/` (이름 앞 순번 붙인 사진 링크 + 같은 자세) 로 학습, Brush PSNR 은 고정 목록만 평균. LichtFeld 는 metrics.csv 평균이라 목록 밖 몇 장 섞임. `trainers/evalsplit.py`, tests/test_x_evalsplit.py
- 12-05 `train.lichtfeld_overrides` (기본 {} = 예전): B3 의 손 작업("key 'iterations' not found" → 이전 training_config.json optimization 139키에서 opacity_decay 만 0)을 자동으로.
  바탕 = `train.lichtfeld_template` > 이 구간(→ 다른 구간) 최근 LichtFeld 실행 training_config.json (overrides 실행 제외), 아는 키만·형식 같게, 명령이 정하는 키는 거부,
  켜기만 하는 옵션(--pose-opt --eval --headless --enable-mip --gut --ppisp --bilateral-grid) 키는 명령과 맞춤, strategy 다르면 거부 → run/lichtfeld_config.json + `--config=`.
  v0.5.4.3 소스 확인: 필수 12키(.json_required), json 다음 명령줄 값 옵션이 덮음, dry run 없음(training_config.json 은 --eval 실행만). eval/stats.json 기록.
  복도 2 에서 opacity_decay 0 재확인 권장 (아직 기본 아님). `trainers/lichtfeld.py`, `stages/train.py`, tests/test_y_lichtfeld_config.py
- 12-05 길 없이 진행 (방 3~6, 길·체크포인트 안 그림): `sections[].import_model` = 예전 COLMAP 정합(4차 `<N>b/data`)을 다시 정합 없이 data/ 로 가져옴
  (extract·prior·poses 건너뜀, register.json mode import, 사진 하드 링크·원본 읽기만, 왜곡 카메라면 image_undistorter). merge 가 layout_v4(y-down) 입력을
  z-up 으로 바꾸고(x=X, y=Z, z=-Y, 도면 있을 때만 = 예전 도면 없는 결과는 그대로) 찍은 방 중심으로 예전 건물 → 도면 회전·이동을 추정, 이음부 사진 맞춤이 복도에 붙임.
  배치 없는 구간은 찍은 방 한 번으로 방 힌트(짐벌 수평·카메라 높이 축척·벽 방향 4개 점수·문 근처 시작). `register.mode: external` 인데 길이 없으면 prior 건너뜀.
  layout.json `input_matrix_4x4` 로 다시 merge 때 손 위치 두 번 곱하던 것 막음, scope.json 이 바뀌면 merge 다시. GUI: "가져온 정합으로 진행 / 길 없이 진행 (LingBot)" +
  "이 영상은 어느 방?" 버튼, 할 일 3단계가 길을 안 요구. 합성: 시작 배치 0.5~0.6 m·1.3° (방 힌트 0.4 cm·물건 30% 4 cm) → 이음부 맞춤 한도 안 (가짜 맞춤, 실제는 PC_CHECKLIST 1¹⁵⁄₃₂).
  `colmap/import_model.py`, `placement.py`, `experiments/import_layout/RESULTS.md`, tests/test_y_import_layout.py
