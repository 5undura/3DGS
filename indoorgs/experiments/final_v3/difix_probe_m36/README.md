# final_v3 difix_probe_m36 — Difix 비침 보정 확인 (12-10, 학습 없음)

`PC_CHECKLIST.md` 5¾ 항목의 결과. merge36 에서 비치는 곳이 많은 20개 시점을 렌더해 Difix3D 로 고쳐 봄 (`experiments/difix_probe/difix_probe.py`).

- 첫 실행(12-10)은 모델 내려받기 SSL 오류로 fix 단계 실패 → SSL 고친 뒤 다시 실행한 것이 이 폴더 (`f237d40`). 시점 고르기 104.6분, Difix 자체는 9~14초.
- 숫자 (`difix_stats*.json`, 0~1 화소 변화량):

| 모델 | 비침 화소 변화 | 멀쩡한 화소 변화 | 고친 뒤에도 어두운 비침 |
|---|---|---|---|
| difix_ref (참고 사진 씀) | 0.034 | 0.037 | 38% |
| difix (참고 없음) | 0.028 | 0.030 | 39% |

- 판정: **접음**. 통과 기준은 "비침 변화 ≫ 멀쩡한 곳 변화" 였는데 둘이 거의 같음. 비친 곳을 벽으로 메우지 못하고 전체를 조금씩만 바꿈 (`sheet_*.png`: 렌더 | 비침(분홍) | Difix | 실제 사진).
- 결론은 `docs/RND_HISTORY.md`·`docs/TECH_REPORT.md` 의 Difix3D 줄(보류)과 같음.
