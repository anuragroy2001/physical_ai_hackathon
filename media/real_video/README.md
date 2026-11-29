# media/real_video

Real-arm runs for the UI's **Real** page: one folder per run, each video next to its own graph log. Add one with

```sh
cd real_robot
uv run python ../ui/add_episode.py real --video ~/Movies/run3.mp4 --run runs/20261130-101500 --trace ../ui/runs/20261130-101450.jsonl
```

`--run` is pick_gap's run directory of that run; `--trace` its `ui/gap_watch.py` trace (optional, but without it
the graph timing is estimated from step durations). `--offset 4.5` if the video starts 4.5 s after the run.
The script checks that the trace belongs to the run and that the run fits in the video, converts the video
to H.264, and writes `<id>/episode.json`. Sim runs go to `media/sim_rollout/` the same way (`add_episode.py sim`).
