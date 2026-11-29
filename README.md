# physical_ai_hackathon

Team **Robocups**'s entry for the Hebbian Physical AI Hackathon.

Language models are good at deciding what to do and bad at doing it: put one in the loop for every move and the robot is slow, and one wrong guess ends the run. So we let Gemini 4 think once and the robot act on its own. Given a plain-English instruction like "tidy the table: keep what is useful, bin the rubbish", Gemini writes a small graph of skills (find, pick, place, verify) with a route for every outcome, including the failures, and judges what each object on the table is. From there everything runs locally on the SO-101 through the [Hebbian RUA](https://github.com/Hebbian-Robotics/rua) SDK: SAM 3 finds the objects and bins, the arm moves, and when a grasp misses, the graph sends the robot back to look again instead of giving up. We also built a MuJoCo copy of our cell that speaks the same RUA API, so the same graphs run there unchanged, a pipeline that turns scans of real objects into simulation assets, and a live view that shows the graph lighting up step by step as the robot works.

## Team Robocups

- Lionel
- Anurag
- Yi Zhuo
- Chaitanya

## Repository layout

| Folder | What it holds |
| --- | --- |
| [`real_robot/`](real_robot/README.md) | The agent, calibration and station scripts for the real arm |
| [`sim_robot/`](sim_robot/README.md) | MuJoCo simulation of the task, run as a RUA station |
| [`ui/`](ui/README.md) | Live view and recorded runs (Sim / Real / 3D) |
| [`tooling/`](tooling/README.md) | Camera, 3D capture, SAM 3D and MuJoCo export utilities |
| `media/` | Demo video, real and sim recordings, reconstruction assets |
