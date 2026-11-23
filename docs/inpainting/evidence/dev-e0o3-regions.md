Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.649, occluded_now_locked 0.528, outside_now_locked 0.019, nodepth_now_locked 0.107

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.1859 (n=48) | 0.1822 (n=48) | 0.9753 (n=48) | 0.2112 (n=48) | 0.1519 (n=48) | 0.0723 (n=48) | 0.1446 (n=48) | 0.0958 (n=48) | 0.1756 (n=48) | 0.5040 (n=48) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| telea-poisson+select | 0.1854 (n=24) | 0.1816 (n=24) | 0.9835 (n=24) | 0.2104 (n=24) | 0.1519 (n=24) | 0.0707 (n=24) | 0.1412 (n=24) | 0.0921 (n=24) | 0.1706 (n=24) | 0.5147 (n=24) |
