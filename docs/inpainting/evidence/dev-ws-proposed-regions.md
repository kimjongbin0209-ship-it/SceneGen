Mean share of edit pixels: seen 0.131, occluded 0.338, outside 0.514, nodepth 0.017, seen_now_locked 0.745, occluded_now_locked 0.733, outside_now_locked 0.017, nodepth_now_locked 0.229

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.1705 (n=42) | 0.1646 (n=42) | 0.8490 (n=42) | 0.2168 (n=42) | 0.1503 (n=42) | 0.0773 (n=42) | 0.1534 (n=42) | 0.1000 (n=42) | 0.1693 (n=42) | 0.5136 (n=42) |
| target | - | - | - | - | - | 0.0130 (n=21) | 0.0192 (n=21) | 0.0259 (n=21) | 0.0274 (n=21) | 0.9781 (n=21) |
| telea-poisson+select | 0.1713 (n=21) | 0.1642 (n=21) | 0.8342 (n=21) | 0.2166 (n=21) | 0.1507 (n=21) | 0.0764 (n=21) | 0.1524 (n=21) | 0.0948 (n=21) | 0.1700 (n=21) | 0.5049 (n=21) |
