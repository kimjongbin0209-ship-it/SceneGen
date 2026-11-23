Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.649, occluded_now_locked 0.528, outside_now_locked 0.019, nodepth_now_locked 0.107

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.1859 (n=48) | 0.1822 (n=48) | 0.9753 (n=48) | 0.2112 (n=48) | 0.1519 (n=48) | 0.0723 (n=48) | 0.1446 (n=48) | 0.0958 (n=48) | 0.1756 (n=48) | 0.5040 (n=48) |
| telea-s055-poisson | 0.1860 (n=48) | 0.1748 (n=48) | 0.7709 (n=48) | 0.2054 (n=48) | 0.1519 (n=48) | 0.0732 (n=48) | 0.1474 (n=48) | 0.0976 (n=48) | 0.1727 (n=48) | 0.5012 (n=48) |
| telea-s040-poisson | 0.1858 (n=48) | 0.1720 (n=48) | 0.6545 (n=48) | 0.2021 (n=48) | 0.1519 (n=48) | 0.0734 (n=48) | 0.1480 (n=48) | 0.0994 (n=48) | 0.1808 (n=48) | 0.4950 (n=48) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| telea-poisson+select | 0.1854 (n=24) | 0.1816 (n=24) | 0.9835 (n=24) | 0.2104 (n=24) | 0.1519 (n=24) | 0.0707 (n=24) | 0.1412 (n=24) | 0.0921 (n=24) | 0.1706 (n=24) | 0.5147 (n=24) |
| telea-s055-poisson+select | 0.1850 (n=24) | 0.1747 (n=24) | 0.7777 (n=24) | 0.2046 (n=24) | 0.1519 (n=24) | 0.0716 (n=24) | 0.1454 (n=24) | 0.0950 (n=24) | 0.1673 (n=24) | 0.4910 (n=24) |
| telea-s040-poisson+select | 0.1858 (n=24) | 0.1728 (n=24) | 0.6569 (n=24) | 0.2021 (n=24) | 0.1519 (n=24) | 0.0722 (n=24) | 0.1474 (n=24) | 0.1010 (n=24) | 0.1833 (n=24) | 0.5013 (n=24) |
