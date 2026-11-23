Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.649, occluded_now_locked 0.528, outside_now_locked 0.019, nodepth_now_locked 0.107

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.1870 (n=96) | 0.1844 (n=96) | 1.0371 (n=96) | 0.2115 (n=96) | 0.1519 (n=96) | 0.0729 (n=96) | 0.1460 (n=96) | 0.0957 (n=96) | 0.1786 (n=96) | 0.5006 (n=96) |
| hybrid-poisson | 0.1829 (n=96) | 0.1890 (n=96) | 0.9062 (n=96) | 0.2116 (n=96) | 0.1519 (n=96) | 0.0735 (n=96) | 0.1491 (n=96) | 0.0972 (n=96) | 0.1889 (n=96) | 0.4699 (n=96) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| telea-poisson+select | 0.1850 (n=24) | 0.1809 (n=24) | 1.0098 (n=24) | 0.2110 (n=24) | 0.1519 (n=24) | 0.0701 (n=24) | 0.1400 (n=24) | 0.0878 (n=24) | 0.1658 (n=24) | 0.5338 (n=24) |
| hybrid-poisson+select | 0.1836 (n=24) | 0.1903 (n=24) | 0.9340 (n=24) | 0.2113 (n=24) | 0.1519 (n=24) | 0.0708 (n=24) | 0.1459 (n=24) | 0.0996 (n=24) | 0.1941 (n=24) | 0.5001 (n=24) |
