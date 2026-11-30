# Submission candidates

Each scene directory contains its synchronized Gaussian world, stand-alone tour and matched comparison. In the comparisons, the independent-view baseline appears on the left and the synchronized version appears on the right. All three videos follow the same 97 camera poses at 12 fps.

| Scene | Gaussian world | Tour | Before and after | Prompt-to-3D images |
| --- | --- | --- | --- | --- |
| Alpine Pasture at Golden Hour | [NPZ](meadow/world.npz) | [MP4](meadow/tour.mp4) | [MP4](meadow/comparison.mp4) | [Workflow](../figures/unified/meadow/workflow.jpg) |
| Tea Terraces at Golden Hour | [NPZ](ghibli-tea-valley/world.npz) | [MP4](ghibli-tea-valley/tour.mp4) | [MP4](ghibli-tea-valley/comparison.mp4) | [Workflow](../figures/unified/ghibli-tea-valley/workflow.jpg) |
| An Evening on Indigo Lane | [NPZ](anime-indigo-lane/world.npz) | [MP4](anime-indigo-lane/tour.mp4) | [MP4](anime-indigo-lane/comparison.mp4) | [Workflow](../figures/unified/anime-indigo-lane/workflow.jpg) |

Indigo Lane's right turn at 5.00 s shows why the fixed-coordinate join score increases. The marked samples cross a white wall and dark wood in the synchronized render. [Annotated frame](../figures/unified/anime-indigo-lane/join-diagnostic.jpg) · [Diagnostic measurements](../evidence/unified/indigo-lane-join-diagnostic.json)

[Report draft](../writeup-draft.pdf) · [Configuration and prompts](../inputs/unified-scene.json) · [Project and replay guide](../README.md)
