# English UI check (2026-12-07, code 2798ebd)

- `indoorgs status C:\3DGS\final_v2` (`indoorgs_status.txt`) and `indoorgs --help` (`indoorgs_help.txt`): English, exit 0, no errors.
  Status from the old Korean logs is read correctly (register/diagnose/train/fill done, merge done, report pending = 22/23).
- GUI (`indoorgs gui C:\3DGS\final_v2 --port 8770`): menus, buttons, panels, Stages & Logs in English. Stage table matches the CLI (`gui_stages_logs_old_korean_log.png`).
- Korean that is still shown (all of it is stored data, not UI text):
  - Notices: old `diagnose.json` notes written by the Korean version (`gui_notices_korean_left.png`).
  - corridor12 "Captured rooms: 복도, 복도, 복도" = room names in `floorplan/plan.json`. Floor-plan underlay image text.
  - Log viewer shows old Korean log lines as written.
- Only console error: 404 `/api/sections/<name>/video` (imported sections have no video; expected).
- LichtFeld help, option grep and the J2 command line: `../lichtfeld_help/`.
