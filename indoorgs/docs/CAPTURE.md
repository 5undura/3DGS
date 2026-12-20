# How to film for IndoorGS

IndoorGS does not require a capture protocol, but these habits make registration and the automatic building link
much more reliable. They come from what failed on the validation building (white walls, dark rooms, look-alike
corridors).

## Split the building into sections

- **One video per section**: a corridor, a room, or a short chain of small rooms. About 3–8 minutes each.
  IndoorGS keeps up to 1,100 sharp frames per video (`extract.max_frames`).
- **Sections must overlap.** Without a floor plan, each section is attached to an earlier one by matching photos
  from the first and last 15% of both captures, so start each video where the previous one ended and film the same
  few metres again. The link step then joins sections where their cameras come close (within 2.5 m) and where the
  same features are seen from both sides.
  - Film every doorway from both sections: walk up to the door, look through it, look back.
  - Start or end each room video in the corridor it opens to. This also tells the automatic placement which way
    the room faces.
- Keep one capture session per building. Do not mix videos filmed on different days with furniture moved, or with
  different lighting, into one project.

### Small home or flat: one clip or several?

Each video (or photo folder) is exactly one section; IndoorGS does not cut one file into several sections.

- **One continuous clip through a few small rooms works**: it becomes a single section, registered and trained as
  one piece, and the result is `merged/building.ply` (link and joint run only with 2+ sections). Keep it in the
  3–8 minute range above: a longer clip is thinned to `extract.max_frames` (1,100) frames, so each room gets fewer.
- **Longer walks or many rooms: split them**, one clip per room or per stretch, each starting where the last one
  ended (overlap a few steps, film the doorway from both sides). Stop and restart the recording, or cut one long
  file into overlapping parts with a video editor.
- Neither has been tested on a real home yet; the validation building used one clip per corridor or room.

## Moving the camera

- **Walk slowly** and turn slowly. Fast head turns blur frames and break the frame-to-frame chain.
- **Keep the camera level** (a gimbal camera like the Osmo Pocket helps; a phone held upright in both hands works
  too). The up direction and the roll of long straight corridors come from level frames.
- Hold it at a steady height. Scale is estimated from an assumed camera height of 1.4 m above the floor
  (`register.route_free_camera_height`), unless you measure one length (see below). Keep some floor in view.
- Phones: one orientation for the whole section is steadiest (all landscape or all portrait). Photos held the other
  way are kept with their own camera; photos of any other size are left out of the section.
- Point at walls at an angle, not straight on. Include corners, door frames, signs, furniture: anything with
  texture.
- Coming back through a place you already filmed is good. It closes loops and removes drift.

## Light and scene

- Lights on. **Lock exposure and white balance** (AE/AWB lock, or manual ISO and shutter) for the whole capture, and
  use the same settings for every section. Auto exposure that changes between frames or sections shows up as
  brightness seams; `train.exposure` / `joint.exposure` can even out what is left, but locking it is better.
  Avoid filming straight into windows.
- No people walking through, no moving doors during a take.
- Glass, mirrors and shiny floors have not been tested and will likely produce ghost geometry.

## Optional extras

- **Floor plan** (evacuation map photo, DXF or SVG): used as a weak hint for room positions and doors. A photo of
  a map is never treated as exact. Drag it into the web UI (`indoorgs gui`).
- **Rough walking route**: drawn on the plan in the UI. Each frame gets a ±0.5 m hint that helps reject wrong
  matches between look-alike corridors. Optional.
- **One measured length** gives true scale. A corridor width or ceiling height measured with a tape is enough:
  ```yaml
  scale:
    known_length:
      - {kind: corridor_width, value_m: 2.41, section: corridor}
      - {kind: ceiling_height, value_m: 2.65}
  ```
  Other kinds (`door_height`, `points`) and details: `src/indoorgs/colmap/known_length.py`.

## Camera settings

- 4K or 1080p, 24–60 fps. Validation used 4K video from a gimbal camera (DJI Osmo Pocket 3). Phone video and photo
  folders go through the same pipeline but have only been tested on synthetic data so far.
- Photos instead of video: about one photo per step, each overlapping the last by more than half.
- Turn off digital stabilization modes that crop or warp the frame if your camera allows it. A gimbal is better.
- Fixed white balance if possible.

### Phone video

Frames are read with OpenCV (`cv2.VideoCapture`, its built-in FFmpeg). Phone video has not been tested on a real
capture, so treat the points below as precautions. `indoorgs check` opens every video and says when one cannot be
read; after `indoorgs run <project> --until extract`, look at a few images in `sections/<name>/frames`.

- **Codec**: H.264 ("Most Compatible" on iPhone) is the safe choice. H.265 / HEVC often does not play in the web
  UI's video preview (the browser cannot decode it; the timeline still works). Whether extraction decodes it depends
  on the OpenCV build: untested.
- **Rotation**: IndoorGS does not read the rotation tag itself; it uses the frames as OpenCV returns them. Untested:
  check that the extracted frames are upright. Keep one orientation for the whole clip.
- **Frame rate**: new extractions record each kept frame's timestamp from the video (frames/done.json `times_s`),
  and route priors use it, so variable frame rate (common on phones) no longer shifts route checkpoint times.
  Frames extracted by an older version keep frame number / nominal fps until `--rerun extract`. Frame thinning
  (extract.max_frames) still spaces frames by frame number. A video reporting no usable frame rate (0, NaN,
  over 1000 fps) is refused; re-save it at constant frame rate. Use a fixed frame rate if the camera app offers it.
- **Stabilization**: see above (cropping / warping modes off if possible). The effect of phone stabilization on
  registration is untested.
- **HDR**: IndoorGS does no HDR conversion (no tone mapping). When ffprobe is installed, extract warns about HLG
  or PQ (HDR10) video: its colors can look washed out. Film SDR (turn HDR / Dolby Vision video off), or convert to
  SDR first. HDR clips are otherwise untested.
