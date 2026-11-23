Mean share of edit pixels: seen 0.166, occluded 0.356, outside 0.462, nodepth 0.016, seen_now_locked 0.649, occluded_now_locked 0.528, outside_now_locked 0.019, nodepth_now_locked 0.107

| arm | seen_rgb_mae | generated_rgb_mae | generated_sharpness_ratio | edge_gradient_error | original_edge_error | preserved_depth_rel | seam_depth_rel | seen_depth_rel | generated_depth_rel | generated_depth_within10 |
|---|---|---|---|---|---|---|---|---|---|---|
| telea-poisson | 0.1859 (n=48) | 0.1822 (n=48) | 0.9753 (n=48) | 0.2112 (n=48) | 0.1519 (n=48) | 0.0723 (n=48) | 0.1446 (n=48) | 0.0958 (n=48) | 0.1756 (n=48) | 0.5040 (n=48) |
| telea-cfg3-poisson | 0.1858 (n=48) | 0.1805 (n=48) | 0.9128 (n=48) | 0.2090 (n=48) | 0.1519 (n=48) | 0.0724 (n=48) | 0.1457 (n=48) | 0.0963 (n=48) | 0.1745 (n=48) | 0.5030 (n=48) |
| telea-cfg7-poisson | 0.1867 (n=48) | 0.1839 (n=48) | 1.0454 (n=48) | 0.2134 (n=48) | 0.1519 (n=48) | 0.0725 (n=48) | 0.1462 (n=48) | 0.1020 (n=48) | 0.1724 (n=48) | 0.5149 (n=48) |
| target | - | - | - | - | - | 0.0127 (n=24) | 0.0192 (n=24) | 0.0271 (n=24) | 0.0291 (n=24) | 0.9680 (n=24) |
| telea-poisson+select | 0.1854 (n=24) | 0.1816 (n=24) | 0.9835 (n=24) | 0.2104 (n=24) | 0.1519 (n=24) | 0.0707 (n=24) | 0.1412 (n=24) | 0.0921 (n=24) | 0.1706 (n=24) | 0.5147 (n=24) |
| telea-cfg3-poisson+select | 0.1857 (n=24) | 0.1801 (n=24) | 0.9241 (n=24) | 0.2087 (n=24) | 0.1519 (n=24) | 0.0713 (n=24) | 0.1440 (n=24) | 0.0888 (n=24) | 0.1697 (n=24) | 0.5133 (n=24) |
| telea-cfg7-poisson+select | 0.1833 (n=24) | 0.1825 (n=24) | 1.0691 (n=24) | 0.2125 (n=24) | 0.1519 (n=24) | 0.0707 (n=24) | 0.1437 (n=24) | 0.0954 (n=24) | 0.1708 (n=24) | 0.5312 (n=24) |
