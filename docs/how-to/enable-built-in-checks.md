# Enable the built-in quality checks

**Goal:** run HFlow's packaged checks over your episodes, and gate on the ones
you want to reject episodes for, without writing the checks yourself.

HFlow ships its checks as plain functions in
[`hflow.checks`](../../src/hflow/checks.py). They are written in exactly the
shape you would write your own, so reading one is the fastest way to learn the
[porting pattern](../PORTING.md) -- and registering one is a single line.

## Some of them already run

A handful run on every episode without being registered, so a new pipeline
records a baseline of evidence before anyone has opted into anything:

```python
app = hflow.App("my-pipeline")  # already measuring, before any @app.check
```

That set is `hflow.checks.DEFAULT_CHECKS`: `episode_duration`,
`timestamp_regularity`, `camera_frame_stats`, `keyframe_interval`,
`content_digest`, and `media_digest`. Recordings without cameras get fewer
measurement keys. For camera checks that use [`Episode.video()`](../PORTING.md#dialect-2-an-mp4-path),
including `camera_frame_stats`, use protobuf `foxglove.CompressedVideo`
streams with at least two frames and a positive median frame interval.

HFlow owns explicit versions for these automatic registrations. Once you
register or wrap a check yourself, the version in your pipeline is the one
that controls compatibility.

Checks that send data to a network service are deliberately not automatic.
The recommended
[real-episode tutorial](../tutorials/evaluate-an-egocentric-episode.md) shows
how to keep this deterministic baseline and explicitly add HFlow's hosted
hand-visibility and active-manipulation checks.

To change the set, pass it:

```python
app = hflow.App("my-pipeline", default_checks=())  # no automatic baseline

app = hflow.App(  # everything except one you configure yourself, below
    "my-pipeline",
    default_checks=[c for c in hflow.checks.DEFAULT_CHECKS if c is not camera_frame_stats],
)
```

Registering one of them yourself replaces the automatic copy rather than
colliding with it, which is how a default gets a gate or `critical=True`. And
if you wrap one under a name of your own, the automatic copy stands down: it
is recorded as `superseded`, naming the step that superseded it, so the catalog
never shows a check version claiming measurements it did not supply. That is a
status of its own rather than `skipped`, because standing down this way is
permanent while a quarantine skip lifts as soon as its critical check is
retuned -- and `hflow dataset create` and re-ingest planning both have to tell
those apart.

## Register the rest

A check is registered by calling `app.check(version="1")` with the function. No wrapper is
needed when the defaults suit you:

```python
import hflow
from hflow.checks import (
    action_integrity,
    camera_frame_stats,
    idle_fraction,
    joint_discontinuity,
    required_topics,
    timestamp_regularity,
)

app = hflow.App("my-pipeline")

# timestamp_regularity, camera_frame_stats, episode_duration, keyframe_interval
# content_digest, and media_digest already run.
app.check(version="1")(joint_discontinuity)
app.check(version="1")(idle_fraction)
app.check(version="2")(action_integrity)
```

To pass configuration, bind it -- either with `functools.partial` or a wrapper,
whichever reads better to you. A `functools.partial` has no `__name__`, so it
needs `name=`; a wrapper takes its name from the function. The version is
explicit, so bump it when a retuned number makes the new measurements or
verdicts incompatible with the old ones. These replace the bare registration of
the same check rather than adding to it:

```python
import functools

# Instead of `app.check(version="1")(timestamp_regularity)` above:
app.check(version="1", name="timestamps")(
    functools.partial(timestamp_regularity, tolerance_s=0.005)
)


# Instead of `app.check(version="1")(camera_frame_stats)`:
@app.check(version="1")
async def camera_health(ep: hflow.Episode) -> hflow.CheckResult:
    return await camera_frame_stats(ep, expected_hz={"/wrist_cam/compressed": 30.0})


@app.check(version="1")
async def topic_inventory(ep: hflow.Episode) -> hflow.CheckResult:
    return await required_topics(ep, topics=["/joint_states", "/imu"])
```

Registering two steps of your own under one name is refused, because both
copies would record the same measurement keys and the catalog would keep only
one of them. A default is the exception: registering or wrapping one of those
supersedes it, as above.

HFlow compares your step's measurements with the keys each automatic
check would emit. If any keys overlap, it marks that default as
`superseded`. For example, a wrapper around `camera_frame_stats` can
supply custom thresholds without a second decode by the default.

To run only your wrapper for that measurement, you can also remove the
default explicitly.

```python
app = hflow.App(
    "my-pipeline",
    default_checks=[c for c in hflow.checks.DEFAULT_CHECKS if c is not camera_frame_stats],
)
```

Registering a built-in under its own name replaces the default. This also
works with `functools.partial`.

[`examples/stress/synthetic.py`](../../examples/stress/synthetic.py) registers
several this way over a generated corpus, if you want a running reference.

## What each one measures

Checks record evidence, never verdicts, so all of these produce measurements you
query later rather than pass/fail decisions baked into your corpus.

| Check | Answers |
|---|---|
| `timestamp_regularity` | Are message intervals regular, and are populated camera streams aligned with the state stream? Empty camera topics still report a sample count of zero. |
| `camera_frame_stats` | Blackout, freeze, exposure, and stored frame count versus the rate the stream claims -- all from one decode pass. Black runs and freezes also land as `black:<topic>` and `freeze:<topic>` intervals. |
| `joint_discontinuity` | Does any joint move faster than a limit you set? |
| `idle_fraction` | How much of the episode had nothing moving? |
| `camera_signal_quality` | Coding range, range-gated exposure, impulse noise and stillness. |
| `camera_stability` | How much footage is shaky rather than deliberately moving. Needs the `motion` extra. |
| `action_integrity` | Are the recorded values sound? NaN and infinity are counted separately from stalls, which require repeated finite samples. Also checks for dimensions that never move. |
| `trajectory_metrics` | How far and fast did it move, how much stood still, was it still settling when recording stopped? |
| `trajectory_segments` | When inside the episode did it hold still, change direction sharply, or hit peak speed? |
| `keyframe_interval` | How far apart are [delimited H.264 keyframes](../PORTING.md#checks-on-encoded-messages) on the recording clock? |
| `camera_fps_conformance` | Did the camera run at the rate the corpus says it should? |
| `required_topics` | Did the recording declare every topic the rig should produce, and how many messages did each carry? |
| `action_rate` | What message rate did each action topic run at? |
| `episode_duration` | How long is it, for corpus-relative length cuts. |
| `content_digest` | Did this same recording arrive twice? |
| `media_digest` | Did this same *footage* arrive twice, even re-stamped or with different telemetry? |

`episode_duration` uses the recorded times of topics with positive summary
counts by default. Pass `topics=` to select topics explicitly, including
topics without summary counts. Explicit selections honor edits to loaded
channel timestamps.

When you run just the automatic checks, `camera_frame_stats` measures
blackout, freeze and exposure on every frame and skips the extra work for
signal quality. When you run the full defaults and contact sheets in one
`App.process` call, FFmpeg can extract contact sheet samples in the same
decode. Separate META and MEDIA runs extract those samples during MEDIA.

Direct calls and pipelines with custom checks or enrichments compute the
full set of measurements. With matching settings, `camera_frame_stats` and
`camera_signal_quality` share one FFmpeg decode per camera. HFlow stores
[cached measurements](../VIDEO_PRIMITIVES.md#automatic-camera-checks)
beside the MP4 in the episode workdir. Adding signal quality after a run
that saved only the automatic summary requires a full decode.

On hosts with at least eight visible logical CPUs, one episode per Python
process can measure two camera MP4s concurrently. Other episodes measure
one camera at a time. HFlow prepares the MP4s sequentially and keeps the
selected topic order when collecting results. The second FFmpeg process
can increase CPU and memory use during that step.

For `camera_frame_stats`, an empty camera topic reports only
`{topic}/message_count=0`; no video statistics or instrument provenance are
emitted unless a selected camera has messages. `camera_signal_quality` does the
same with `{topic}/signal_frame_count=0`.

Three need a topic or a rate you have to supply: `required_topics` and
`action_rate` take `topics=`, and `camera_fps_conformance` needs `nominal_fps=`
to compare against. The joint-stream checks default to `/joint_states`; pass
`topic=` for anything else, and skip them entirely on a corpus with no state
streams (human egocentric video, for instance -- see
[the egocentric example](../../examples/egocentric/)).

One check needs a dependency the core install does not carry:
`camera_stability` uses optical flow and so needs OpenCV, which ships in the
optional `motion` extra (`uv add 'hflow[motion]'`). Everything else here
runs on the core install. Enabling it without the extra raises at the first
episode with the install command in the message, rather than failing obscurely.

`camera_stability` reads hand-held footage as almost continuously unstable, and
that is the report to expect on it rather than a sign the check is broken. Its
rule is not a number anyone picked: a frame pair counts as unstable when its
shake rate beats the deliberate camera movement in that same pair and clears
the instrument's resolution floor of one pixel per frame. A camera in someone's
hand crosses that floor constantly, by fractions of a degree. That is real
motion, and it is not what a person means by a shaky camera.

Two knobs raise the bar, both off by default so the instrument's own rule
stands:

```python
import functools

from hflow.checks import camera_stability

# Instead of `app.check(version="1")(camera_stability)`:
app.check(version="1", name="camera_stability")(
    functools.partial(camera_stability, shake_threshold_dps=3.0, unstable_min_duration_s=0.25)
)
```

`shake_threshold_dps` is a minimum shake rate a pair must clear on top of the
resolution floor, so raising it moves every measurement: `unstable_share` and
`unstable_s` count the same pairs the intervals do.

`unstable_min_duration_s` drops unstable runs shorter than it **from the
intervals only**. Raise it and the intervals get shorter and fewer while
`unstable_share` and `unstable_s` do not move at all. That asymmetry is worth
knowing before you tune, because someone who raises the duration and watches
the share will conclude the knob does nothing.

A few degrees per second and a quarter second of run is a reasonable starting
point for hand-held work, and leaves the spans a viewer would point at. Read
`unstable_share` next to `coverage_share` either way: footage no transform
could be fitted to is reported as unclassified rather than as steady.

The trajectory checks report in the stream's own units. If your dimensions share
no unit -- a gripper width beside a shoulder angle -- pass `dimension_scales=`,
one positive divisor per dimension, and `{topic}/scale_source` will record that
you did. There is deliberately no auto-scaling from the episode's own observed
range: a near-still episode has a tiny range, so dividing by it would inflate
that episode's sensor jitter into apparent motion, inverting the metric on
exactly the episodes worth catching.

Both trajectory checks discard duplicate and backward timestamps relative to
the last accepted timestamp, keeping samples aligned in their original order.

## Gate on one

Recording evidence is the default because the same measurements should support
different policies later. When you do want an episode *rejected*, attach a gate
at registration rather than rewriting the check. HFlow ships a recommended one:

```python
@app.check(version="1", critical=True, gate=hflow.checks.RECOMMENDED_CAMERA_INTEGRITY)
async def camera_health(ep: hflow.Episode) -> hflow.CheckResult:
    return await camera_frame_stats(ep)
```

With `critical=True`, a failed gate quarantines the episode. HFlow keeps
the recording and skips later user checks, enrichments and media generation.
Automatic checks can still report diagnostics such as duration and content
digests. Without `critical=True`, a failure adds a `failed:<check>` tag and
processing continues.

To use your own numbers, build a gate of your own -- same shape:

```python
STRICTER = hflow.Gate(
    accept_when=(
        hflow.Threshold("*black_frame_pct", hflow.Comparison.AT_MOST, 5.0),
        hflow.Threshold("*freeze_total_s", hflow.Comparison.AT_MOST, 1.0),
    )
)
```

Patterns are globs over measurement keys, which carry their topic, so one
threshold covers every camera. By default *every* matching key must hold; pass
`hflow.Aggregation.ANY_KEY` for "at least one camera is usable" instead.

## Plan the order of your checks

- **Run essential measurements before the gate.** Checks without resource
  requirements run first. Within each group, user checks run in registration
  order. Skipped checks reduce [coverage](../CATALOG.md#coverage-denominators).
- **Check for missing measurements.** If a threshold cannot be evaluated
  and no other threshold fails, the gate abstains and records
  `gate-unevaluated:<pattern>`. Any failed threshold still rejects the result.
- **Bump the check version when you retune a threshold.** This lets curation
  select the intended policy.

## Confirm it ran

```bash
uv run python my_pipeline.py
```

The dev loop prints every measurement per check, with `*` for evidence-only,
`+` for a passing gate, and `x` for a failing one. Record a run and the same
facts land in the catalog for querying:

```python
report = await app.process(episode_path, record=True)
```

Then query them, keeping in mind that measurement keys carry their topic and so
need double quotes in SQL:

```sql
SELECT episode_id, "/wrist_cam/compressed/black_frame_pct" AS black_pct
FROM episodes WHERE status = 'ok' AND black_pct < 5.0
```

## One packaged check that is not in this list

`hflow.mediapipe_hands.mediapipe_hand_detection` also ships with HFlow, and is
deliberately not one of them: it runs a model rather than computing a
signal statistic. Everything above -- evidence-only results, explicit
versions, gates you attach -- works the same way for it, but it needs an opt-in
extra and a downloaded model asset, and what it records is what MediaPipe
*detected*, which is a weaker claim than what was in the frame. See
[Measure hand presence with MediaPipe](./measure-hand-presence-with-mediapipe.md),
particularly the limitations.

## See also

- [Add existing robotics quality checks](../PORTING.md) -- for the checks HFlow
  does not ship, including the accessors your own code will want.
- [Query quality evidence and create a manifest](../CATALOG.md) -- the view
  surface, the measurement-key naming rules, and coverage denominators.
- [Architecture: quality checks and curation](../ARCHITECTURE.md) -- why checks
  record evidence and gates are optional policy.
