Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.649, occluded_now_locked 0.528, outside_now_locked 0.019, nodepth_now_locked 0.107

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.1870 (n=96) | 0.1844 (n=96) | 1.0371 (n=96) | 0.2115 (n=96) | 0.1519 (n=96) | 0.0729 (n=96) | 0.1460 (n=96) | 0.0957 (n=96) | 0.1786 (n=96) | 0.5006 (n=96) |
| hybrid-poisson | 0.1834 (n=48) | 0.1896 (n=48) | 0.9514 (n=48) | 0.2112 (n=48) | 0.1519 (n=48) | 0.0740 (n=48) | 0.1498 (n=48) | 0.0942 (n=48) | 0.1920 (n=48) | 0.4652 (n=48) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| telea-poisson+select | 0.1875 (n=24) | 0.1855 (n=24) | 1.0573 (n=24) | 0.2134 (n=24) | 0.1519 (n=24) | 0.0725 (n=24) | 0.1438 (n=24) | 0.0953 (n=24) | 0.1825 (n=24) | 0.5054 (n=24) |
| hybrid-poisson+select | 0.1842 (n=24) | 0.1883 (n=24) | 0.9479 (n=24) | 0.2110 (n=24) | 0.1519 (n=24) | 0.0735 (n=24) | 0.1487 (n=24) | 0.0914 (n=24) | 0.1907 (n=24) | 0.4839 (n=24) |
