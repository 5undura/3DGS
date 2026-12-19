# GUI review (2026-12-19)

Review of the local web GUI (`src/indoorgs/gui/static`) done with the impeccable critique method: a design
review on the live GUI with synthetic projects (empty, one hall with a route, a finished build), plus an automatic
detector scan. Mode: Operate (a task tool). The fixes listed at the end went into the same change.

## Verdict

The UI looked machine-made. It was not the usual purple-gradient dashboard; it was a Blender/Photoshop grey editor
shell put together from borrowed parts (the source even said "Blender-style", "Photoshop-style"):

- neutral greys with Blender's exact blue accent, seven unrelated signal colours on top, and raw Tailwind colours
  (`#22c55e #f59e0b #a855f7`) in the texture legend;
- ten font sizes with half pixels (9 to 20 px), nine corner radii (2 to 14 px);
- Unicode glyphs as icons (`☰ ▶ × ✓ ↻ ＋`) next to real SVG tool icons;
- stock parts: a floating "Step 1/4" card, pill badges, five translucent cards with wide shadows, a bright green
  call-to-action, coloured bars down one side of notices;
- Title Case on every button and internal names in labels (`project.yaml`, `walls.enabled`, `Trainer_preset`).

The plan canvas (room outlines, door ticks, a cyan walking route with numbered time checkpoints, a scale bar) was
the one authored part. Direction taken: let the drawing language own the product. The route cyan becomes the only
accent in the chrome; amber stays for doors and handles.

Heuristic score before: 22/40 (help and documentation 1/4).

## Practicality (does it get the job done)

Walked through the real jobs a user has, counting steps and noting where they stall.

| Job | Before | Where it stalls |
|---|---|---|
| First build from nothing | menu → typed folder path → drop plan → accept → drop videos → route per section → checkpoints at turns → Build → 1–2 browser confirms → wait | typed path only; multi-GB videos copied through the browser while "use in place" hides under Advanced; a missing video still counts as done |
| Set a checkpoint at a turn | scrub the timeline, recognise the place in a 170×96 px frame, click the route | the frame is too small to recognise where you stand |
| Watch a 1–8 h build | one text line and a 5 px bar in the header | no elapsed time, no estimate, no stage list; nothing in the tab title when the tab is in the background |
| Build fails | notice "See Advanced > Stages & Logs" | three clicks to reach the log; the log is not pre-selected |
| Rebuild one section | Menu > Advanced > Stages & Logs > Run Section | no action on the section row |
| Remove a wrongly added video | not possible | the section stays forever |
| Hand the PLY to Unity | result view shows a relative path | no absolute path, no copy, no open folder, no size |
| Find a shortcut or filming advice | not possible | no help anywhere |

## Findings and what was done

P1
1. Native `confirm()` in five places → one in-app confirmation sheet; the Build sheet lists sections, stages and the time estimate.
2. Errors raised from a dialog appeared behind it → toasts are top-layer popovers, and the open/add dialogs show the error under the field.
3. Raw, cut-off error text ("video file or photo folder not found:") → full sentences that name the problem and the fix.
4. A missing video counted as done and Build stayed enabled → a section counts only when its video/photos exist; the row says "Video missing"; Build explains why it is off.
5. No way to remove or rename a section → row menu with Build this section, Rename, Remove (files are kept; the section folder moves to `<name>_skip`).
6. Result view was a dead end → result header with the absolute path, Copy path, Open folder, file size and point count, and a note that this is a point preview.
7. Header and layer badge disagreed → both read the same status (a section with a result PLY shows "Built").
8. No help → Help dialog (shortcuts, how to film, where the docs are).
9. Floor plan looked mandatory → marked optional with "Skip"; steps count what is required.

P2
10. Refusals shown as green success toasts → three levels (info, success, error).
11. Guide card covered the drawing → docked at the top of the right panel.
12. Tools and timeline stayed live in 3D/Result → hidden outside Plan.
13. Build was always the loudest element → Build is accent only when the project is buildable; after a build "View result" leads; the guide's step button is the primary button.
14. One menu with three jobs, no Redo → grouped File / Edit / View, Redo and Fit added, Results out of Advanced.
15. Menu had no Esc or roles → `role=menu/menuitem`, Esc, arrow keys.
16. Stage table cut off → scrolls horizontally with a sticky section column and readable stage names.
17. Settings and results leaked file names and config keys → plain headings; keys moved into tooltips.
18. Secondary text about 3:1 → all text ≥ 4.5:1; nothing under 11 px.
19. State by colour only → word or icon added ("Missing", "Time needed").
20. Project open needed a typed path → folder browser and recent projects; non-English paths are warned about as you type.
21. Video preview too small → enlarge button; enlarged automatically while the Checkpoint tool is on.
22. 18 px unlabeled "×" → 24 px buttons with labels.
23. Thin build progress → stage and section, elapsed time, estimate, progress in the tab title, "you can close this tab" note.

P3
24. Size and radius sprawl → tokens: 11/12/13/15/20 px, radii 4/8 px.
25. Hard-coded hex in HTML/JS → CSS variables.
26. Glyph icons → one SVG icon set.
27. Title Case → sentence case.
28. Room names overprinted by checkpoints → room names sit at the room's top-left.
29. Red/green axis lines read as errors → muted grey axes.
30. Unexplained "Captured rooms", "Sigma", "Adjust position" → one-line help each.
31. Tooltips only on hover → also on keyboard focus.
32. 1 px focus ring → 2 px with offset.
33. One-sided coloured bars on notices and checks → full tint with a leading dot.

Detector (before): 18 findings in the static files (low contrast ×3, tiny text ×6, wide shadows ×5, flat type
scale, side bars ×2, one false broken-image hit on an image set at runtime).
