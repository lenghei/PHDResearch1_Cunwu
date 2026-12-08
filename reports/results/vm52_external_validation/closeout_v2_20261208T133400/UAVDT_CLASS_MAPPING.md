# Shared vehicle protocol
Official source: [UAVDT benchmark](https://sites.google.com/view/grli-uavdt/) and [Du et al., ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/papers/Dawei_Du_The_Unmanned_Aerial_ECCV_2018_paper.pdf).
Toolkit SHA256: 1e565da8c2a035bf1e56b1322de76c74b73702ea3b0f918f45debf69c2b26799.
Original DET gt_whole categories 1 car, 2 truck, 3 bus. Collapse these three into a shared vehicle category. D04 retains all native10 predictions through the original class-aware multi-label NMS, then selects car/truck/bus (zero-based indices [3, 5, 8]); exclude van (no documented equivalence), other classes and SOT.

Primary metric: VOC all-points AP at IoU 0.70 (actual evalRes.m default), original frame-specific strict containment ignore rule. Python equivalent verified against the archived official FRCNN full PR curve: 0.000000 pp AP discrepancy, full PR arrays identical. Not official server score, not native10 Tiny AP or COCO AP50:95.
Object-size, occlusion and out-of-view supplemental strata use non-target GT neutral matching at .70 with official global ignore. Official object-attribute code indexes the category column for all attributes and has inconsistent ignore labels; we do not label supplemental scores as official attribute scores. COCO AP50:95 not claimed.
