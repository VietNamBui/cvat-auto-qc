# Sample data (DMS / OMS)

Each folder holds 10 consecutive frames (native frame rate, no skipped frames) cut from a
free stock video. File names keep the frame index in the source clip.

| Folder | Content | Source clip | Frames | Size |
|---|---|---|---|---|
| `dms_drowsy_driver_48746/` | DMS: driver seen from the dashboard side, drowsy (eyes half closed, head nodding) | [Mixkit #48746 "Drowsy man falling asleep at the wheel"](https://mixkit.co/free-stock-video/drowsy-man-falling-asleep-at-the-wheel-48746/) | 38–47 (25 fps, from 1.52 s) | 1280×720 |
| `oms_front_occupants_41582/` | OMS: cabin seen from the back seat, driver and front passenger | [Mixkit #41582 "Road trip as a couple aboard a van"](https://mixkit.co/free-stock-video/road-trip-as-a-couple-aboard-a-van-41582/) | 48–57 (23.976 fps, from 2.0 s) | 1280×720 |

## License

Both clips are under the **Mixkit Stock Video Free License** (free for commercial and
personal use, no attribution required). The license does not allow redistributing the
clips/frames as stock material on their own: keep these frames for internal testing of
the QC tool, do not publish them as a dataset.

## Re-creating the frames

Downloaded from `https://assets.mixkit.co/videos/<id>/<id>-720.mp4`, then
`ffmpeg -i <id>.mp4 -vf "select=between(n\,FIRST\,FIRST+9)" -fps_mode passthrough frame_%04d.jpg`.
