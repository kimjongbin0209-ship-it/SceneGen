Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.000, occluded_now_locked 0.000, outside_now_locked 0.000, nodepth_now_locked 0.000

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.2202 (n=48) | 0.2330 (n=48) | 0.6320 (n=48) | 0.3314 (n=48) | 0.3314 (n=48) | 0.0791 (n=48) | 0.1799 (n=48) | 0.1530 (n=48) | 0.2058 (n=48) | 0.4081 (n=48) |
| telea-poisson | 0.1871 (n=48) | 0.1698 (n=48) | 0.5875 (n=48) | 0.1434 (n=48) | 0.1434 (n=48) | 0.0770 (n=48) | 0.1566 (n=48) | 0.1188 (n=48) | 0.1805 (n=48) | 0.4919 (n=48) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| base+select | 0.2166 (n=24) | 0.2329 (n=24) | 0.6111 (n=24) | 0.3293 (n=24) | 0.3293 (n=24) | 0.0754 (n=24) | 0.1773 (n=24) | 0.1466 (n=24) | 0.2007 (n=24) | 0.4210 (n=24) |
| telea-poisson+select | 0.1844 (n=24) | 0.1688 (n=24) | 0.5977 (n=24) | 0.1431 (n=24) | 0.1431 (n=24) | 0.0748 (n=24) | 0.1540 (n=24) | 0.1191 (n=24) | 0.1797 (n=24) | 0.4912 (n=24) |
