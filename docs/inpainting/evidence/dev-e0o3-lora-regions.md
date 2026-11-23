Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.649, occluded_now_locked 0.528, outside_now_locked 0.019, nodepth_now_locked 0.107

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.1847 (n=48) | 0.1726 (n=48) | 0.7607 (n=48) | 0.2043 (n=48) | 0.1519 (n=48) | 0.0730 (n=48) | 0.1474 (n=48) | 0.1030 (n=48) | 0.1697 (n=48) | 0.5254 (n=48) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| telea-poisson+select | 0.1856 (n=24) | 0.1710 (n=24) | 0.7528 (n=24) | 0.2044 (n=24) | 0.1519 (n=24) | 0.0713 (n=24) | 0.1447 (n=24) | 0.0999 (n=24) | 0.1673 (n=24) | 0.5272 (n=24) |
