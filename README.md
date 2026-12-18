# surveillance_camera_v1 (pisurveil)

Repository: https://github.com/likelystudying/surveillance_camera_v1

A home surveillance camera for the Raspberry Pi. It watches one view (a front
door, a driveway, a garden), records a short clip when something moves, and
serves a local web page to review the clips. Motion detection is classical
image processing: frame differencing and background subtraction, with zones,
privacy masks and a simple centroid tracker. The camera does not try to tell
what or who moved; it only answers "did something move, where, and which
way".

Everything runs in simulation: a numpy-based simulated camera and mock peripherals stand
in for the real devices, so the whole stack can be developed and tested on any
machine.

```
camera (simulated | Picamera2)
   |
   v
privacy masks --> night mode / IR --> motion detector --> recorder --> EventStore (PNG + SQLite)
                                         |  zones            |              |
   mock rig: IR LED, PIR sensor,         |  tracker          v              v
   status LED, tamper switch, thermometer              system log     web UI / JSON API / CLI
```

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest                                       # 244 tests, ~20 s
pisurveil run --demo -n 60                   # headless, simulated time
pisurveil serve --port 8080                  # then open http://127.0.0.1:8080
```

`pytest` also works from a fresh checkout without installing (the test config
adds `src` to the path). Only `numpy` is needed at runtime. The web layer uses
the standard library's `http.server`, PNG encoding uses `zlib`, and the index
is `sqlite3`.

## How detection works

Each frame is converted to grey, downscaled and blurred. A detector produces a
per-pixel foreground mask, which is cleaned with a morphological open and
close, limited to the active zones, and split into connected regions. Small
regions are dropped. If more than `max_changed_fraction` of the view changes at
once, the frame is treated as a lighting change (lights on, IR switching, a
knock on the mount) and the detector re-settles instead of reporting motion.

| Detector | Idea | Strengths | Weaknesses |
|---|---|---|---|
| `frame_diff` | Absolute difference with the previous frame | No warm-up, reacts instantly | Only edges of uniform objects change; stopped objects vanish |
| `running_average` | Difference from an exponentially weighted average | Whole objects, absorbs slow lighting drift | One global threshold |
| `gaussian_background` (default) | Per-pixel mean and variance, flag beyond `sigma_k` deviations | Noisy areas such as foliage get a wider band | Needs warm-up; slow to forget a background that contained an object |

`pisurveil benchmark` runs each detector on a scripted scene with known object
positions, a lighting step and flicker. On the default configuration:

| Detector | Hit rate | False alarm rate | Mean box IoU |
|---|---|---|---|
| frame_diff | 0.649 | 0.012 | 0.422 |
| running_average | 0.991 | 0.000 | 0.780 |
| gaussian_background | 0.982 | 0.000 | 0.621 |

## Events

The recorder is a small state machine: `idle -> pending -> recording ->
post_roll -> cooldown -> idle`. Motion must persist for `trigger_frames` frames
before an event opens, the last `pre_roll_frames` frames are kept so the clip
starts slightly before the trigger, and the event closes after
`post_roll_frames` quiet frames or at `max_event_frames`. Each event stores its
frames (with motion boxes drawn), a contact-sheet preview, the zones that
fired, and the tracks with their direction of travel.

Storage keeps a SHA-256 for every file (`pisurveil verify`). The retention
policy removes the oldest closed events beyond `max_events`, `max_megabytes`
or `max_age_days`; events marked as kept are skipped.

## Configuration

See [configs/default.toml](configs/default.toml) and
[configs/front_door.toml](configs/front_door.toml). Unknown keys are rejected.

```toml
[detection]
method = "gaussian_background"   # frame_diff | running_average | gaussian_background
sigma_k = 3.0
require_pir = false              # only open an event if the PIR sensor agrees

[[zones]]                         # normalised (x, y) polygon
name = "path"
kind = "include"                  # or "exclude"
points = [[0.0, 0.55], [0.6, 0.55], [0.6, 1.0], [0.0, 1.0]]

[[privacy_masks]]                 # blacked out before analysis, storage and display
name = "neighbour"
points = [[0.85, 0.0], [1.0, 0.0], [1.0, 0.4], [0.85, 0.4]]

[schedule]
mode = "windows"                  # always | never | windows
[[schedule.windows]]
days = ["mon", "tue", "wed", "thu", "fri"]
start = "08:30"
end = "17:30"
```

A manual arm or disarm overrides the schedule until the scheduled state next
changes. Windows that end before they start run past midnight.

## CLI

| Command | What it does |
|---|---|
| `pisurveil serve [--host H] [--port P] [--no-monitor]` | Run the monitor and the web UI |
| `pisurveil run [-n N] [--demo] [--arm]` | Process N frames headless in simulated time |
| `pisurveil events [--zone Z] [--kept]` | List events |
| `pisurveil show <id>` / `delete <id>` / `export <id> [-o file.zip]` | One event |
| `pisurveil purge` | Apply the retention policy |
| `pisurveil verify` | Check stored files against their hashes; exit 1 on a mismatch |
| `pisurveil selftest` | Self-test the peripherals |
| `pisurveil benchmark [-m METHOD] [-n N]` | Compare detectors on the scripted scene |
| `pisurveil config` | Print the effective configuration |

Global options: `-c CONFIG.toml`, `--data DIR`, `-v`.

## Web API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | 503 if a device is faulted or the enclosure is open |
| GET | `/api/status` | Monitor, detector and recorder state |
| GET | `/api/live.png?boxes=1` | Latest (privacy-masked) frame |
| POST | `/api/arm`, `/api/disarm` | Manual override; `DELETE /api/schedule/override` clears it |
| GET | `/api/schedule` | Mode, windows, next change |
| POST | `/api/monitor/start`, `/stop`, `/step` | Background loop, or `{"frames": N}` synchronously |
| GET | `/api/events?limit&offset&since&until&zone&kept&reviewed` | List events |
| GET | `/api/events/{id}`, `/preview.png`, `/frames/{n}.png`, `/export.zip` | One event |
| POST / DELETE | `/api/events/{id}` | `{"kept", "reviewed", "note"}` / delete |
| POST / GET | `/api/snapshots`, `/api/snapshots/{id}.png` | Stills |
| GET | `/api/log?since&kind&level` | System log |
| GET | `/api/stats`, `/api/verify`; POST `/api/retention/purge` | Maintenance |
| GET / POST | `/api/hardware`, `/selftest`, `/{name}/fault`, `/tamper` | Peripherals and fault injection |
| GET | `/api/detectors`, `/api/zones` | Configuration |
| POST | `/api/sim/object`, `/api/sim/light` | Simulator controls |

Errors are JSON `{"error": ..., "status": ...}`: 400 bad input, 404 unknown id,
405 wrong method, 409 conflict (device fault, event still recording), 413 body
too large. The server binds to `127.0.0.1` by default and has no
authentication, so keep it on a trusted network or put it behind a reverse
proxy with authentication before exposing it.

## Layout

```
src/pisurveil/
  camera/       interface, simulated outdoor scene, Picamera2 adapter
  hardware/     device interfaces, mock IR LED / PIR / LED / tamper / thermometer, Rig
  detection/    detectors, zones and privacy masks, centroid tracker
  storage/      PNG codec, EventStore (files + SQLite)
  services/     Monitor loop, EventRecorder, ArmingSchedule, SystemLog, Application
  web/          router, API handlers, HTTP server, static UI
  imaging.py    numpy image operations (blur, morphology, labelling, polygons)
  benchmark.py  detector comparison on a scripted scene
  cli.py
configs/        example TOML configs
tests/          unit and end-to-end tests
```

## Running on a real Pi

`camera/picamera2_backend.py` adapts the camera interface to Picamera2
(`pip install -e '.[pi]'`, `backend = "picamera2"`). The peripherals are mock
only for now; real GPIO drivers for the IR LED, PIR sensor, status LED and
tamper switch need implementations of the interfaces in `hardware/base.py`.

## Privacy

Recording people outside your own property can be regulated where you live.
Use include zones and privacy masks to keep public footpaths and neighbours'
windows out of the analysed and stored image. All data stays on the device;
the software makes no outbound network connections.

## License

MIT. See [LICENSE](LICENSE).
