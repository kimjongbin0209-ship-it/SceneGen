Mean share of edit pixels: seen 0.131, occluded 0.338, outside 0.514, nodepth 0.017, seen_now_locked 0.745, occluded_now_locked 0.733, outside_now_locked 0.017, nodepth_now_locked 0.229

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.1719 (n=42) | 0.1713 (n=42) | 1.0234 (n=42) | 0.2214 (n=42) | 0.1504 (n=42) | 0.0780 (n=42) | 0.1547 (n=42) | 0.1004 (n=42) | 0.1741 (n=42) | 0.4791 (n=42) |
| target | - | - | - | - | - | 0.0130 (n=21) | 0.0192 (n=21) | 0.0259 (n=21) | 0.0274 (n=21) | 0.9781 (n=21) |
| telea-poisson+select | 0.1720 (n=21) | 0.1710 (n=21) | 1.0165 (n=21) | 0.2212 (n=21) | 0.1504 (n=21) | 0.0763 (n=21) | 0.1527 (n=21) | 0.0961 (n=21) | 0.1656 (n=21) | 0.5197 (n=21) |
