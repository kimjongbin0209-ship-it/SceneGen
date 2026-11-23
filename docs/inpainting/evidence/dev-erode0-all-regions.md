Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.673, occluded_now_locked 0.544, outside_now_locked 0.020, nodepth_now_locked 0.115

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.1802 (n=48) | 0.1757 (n=48) | 0.9861 (n=48) | 0.2202 (n=48) | 0.1519 (n=48) | 0.0725 (n=48) | 0.1427 (n=48) | 0.0870 (n=48) | 0.1679 (n=48) | 0.5001 (n=48) |
| telea-s085-poisson | 0.1831 (n=24) | 0.1934 (n=24) | 1.6199 (n=24) | 0.2341 (n=24) | 0.1519 (n=24) | 0.0726 (n=24) | 0.1466 (n=24) | 0.0885 (n=24) | 0.1804 (n=24) | 0.4846 (n=24) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| telea-poisson+select | 0.1813 (n=24) | 0.1775 (n=24) | 0.9896 (n=24) | 0.2200 (n=24) | 0.1519 (n=24) | 0.0709 (n=24) | 0.1412 (n=24) | 0.0830 (n=24) | 0.1618 (n=24) | 0.5269 (n=24) |
