Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.217, occluded_now_locked 0.244, outside_now_locked 0.002, nodepth_now_locked 0.270

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.1721 (n=48) | 0.1735 (n=48) | 0.9738 (n=48) | 0.1541 (n=48) | 0.1667 (n=48) | 0.0757 (n=48) | 0.1589 (n=48) | 0.1259 (n=48) | 0.1792 (n=48) | 0.4737 (n=48) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| telea-poisson+select | 0.1752 (n=24) | 0.1731 (n=24) | 1.0072 (n=24) | 0.1560 (n=24) | 0.1704 (n=24) | 0.0722 (n=24) | 0.1504 (n=24) | 0.1163 (n=24) | 0.1715 (n=24) | 0.5189 (n=24) |
