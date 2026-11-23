Mean share of edit pixels: seen 0.486, occluded 0.167, outside 0.347, nodepth 0.000, seen_now_locked 0.562, occluded_now_locked 0.017, outside_now_locked 0.086, nodepth_now_locked 0.000

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.0520 (n=16) | 0.1516 (n=16) | 0.7913 (n=16) | 0.1396 (n=16) | 0.0370 (n=16) | 0.0737 (n=16) | 0.1286 (n=16) | 0.1471 (n=16) | 0.3686 (n=16) | 0.3444 (n=16) |
| target | - | - | - | - | - | 0.0319 (n=8) | 0.0397 (n=8) | 0.0547 (n=8) | 0.0564 (n=8) | 0.8870 (n=8) |
| telea-poisson+select | 0.0527 (n=8) | 0.1511 (n=8) | 0.7957 (n=8) | 0.1398 (n=8) | 0.0370 (n=8) | 0.0481 (n=8) | 0.0902 (n=8) | 0.1111 (n=8) | 0.3361 (n=8) | 0.4139 (n=8) |
