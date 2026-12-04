# Representative results

The two tours advance through the village scenes while sweeping from left to right over 289 frames at 24 fps. Open the companion PLY in SuperSplat to inspect the same Gaussian scene. The matched benchmark uses 97 shared camera poses at 12 fps and plays the independent-view baseline on the left.

| Scene | Tour | SuperSplat | Gaussian world | Matched benchmark |
| --- | --- | --- | --- | --- |
| Tea Terraces at Golden Hour | [MP4](ghibli-tea-valley/tour.mp4) | [PLY](ghibli-tea-valley/scene.ply) | [NPZ](ghibli-tea-valley/world.npz) | [MP4](ghibli-tea-valley/comparison.mp4) |
| An Evening on Indigo Lane | [MP4](anime-indigo-lane/tour.mp4) | [PLY](anime-indigo-lane/scene.ply) | [NPZ](anime-indigo-lane/world.npz) | [MP4](anime-indigo-lane/comparison.mp4) |

The illustrated model workflow follows the Tea Terraces result. [Six-stage workflow figure](../figures/unified/ghibli-tea-valley/workflow-detail.jpg) · [Detailed workflow guide](../README.md#tea-terraces-workflow)

Indigo Lane's right turn at 5.00 s on the matched benchmark shows why the fixed-coordinate join score increases. The marked pixels cross a white wall and dark wood in the synchronized render. [Annotated benchmark frame](../figures/unified/anime-indigo-lane/join-diagnostic.jpg)

[Pasture comparison](../comparison/meadow/comparison.mp4) · [Tour keyframes](../inputs/candidate-tour.json) · [Source and data package](../README.md#source-and-data-package) · [Project and reproduction guide](../README.md)
