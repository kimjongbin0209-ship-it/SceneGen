Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.217, occluded_now_locked 0.244, outside_now_locked 0.002, nodepth_now_locked 0.270

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| nearest-hard | 0.1712 (n=48) | 0.1644 (n=48) | 0.6981 (n=48) | 0.1844 (n=48) | 0.1804 (n=48) | 0.0748 (n=48) | 0.1639 (n=48) | 0.1342 (n=48) | 0.1783 (n=48) | 0.4699 (n=48) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| nearest-hard+select | 0.1752 (n=24) | 0.1647 (n=24) | 0.6916 (n=24) | 0.1844 (n=24) | 0.1811 (n=24) | 0.0725 (n=24) | 0.1538 (n=24) | 0.1218 (n=24) | 0.1664 (n=24) | 0.4902 (n=24) |
