Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.649, occluded_now_locked 0.528, outside_now_locked 0.019, nodepth_now_locked 0.107

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| poisson | 0.1856 (n=48) | 0.1939 (n=48) | 1.0485 (n=48) | 0.2802 (n=48) | 0.1519 (n=48) | 0.0725 (n=48) | 0.1480 (n=48) | 0.0929 (n=48) | 0.2008 (n=48) | 0.3983 (n=48) |
| telea-poisson | 0.1859 (n=48) | 0.1822 (n=48) | 0.9736 (n=48) | 0.2113 (n=48) | 0.1519 (n=48) | 0.0723 (n=48) | 0.1446 (n=48) | 0.0956 (n=48) | 0.1752 (n=48) | 0.5042 (n=48) |
| hybrid-poisson | 0.1823 (n=48) | 0.1883 (n=48) | 0.8611 (n=48) | 0.2120 (n=48) | 0.1519 (n=48) | 0.0730 (n=48) | 0.1485 (n=48) | 0.1001 (n=48) | 0.1861 (n=48) | 0.4743 (n=48) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| poisson+select | 0.1865 (n=24) | 0.1967 (n=24) | 1.0821 (n=24) | 0.2814 (n=24) | 0.1519 (n=24) | 0.0709 (n=24) | 0.1465 (n=24) | 0.0939 (n=24) | 0.1987 (n=24) | 0.4053 (n=24) |
| telea-poisson+select | 0.1848 (n=24) | 0.1829 (n=24) | 0.9815 (n=24) | 0.2104 (n=24) | 0.1519 (n=24) | 0.0708 (n=24) | 0.1414 (n=24) | 0.0927 (n=24) | 0.1722 (n=24) | 0.5152 (n=24) |
| hybrid-poisson+select | 0.1833 (n=24) | 0.1892 (n=24) | 0.8542 (n=24) | 0.2103 (n=24) | 0.1519 (n=24) | 0.0714 (n=24) | 0.1473 (n=24) | 0.1019 (n=24) | 0.1891 (n=24) | 0.4775 (n=24) |
