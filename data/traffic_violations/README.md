# 违规车辆识别训练与检验数据集

位于 `data/traffic_violations/`（与 `data/construction_ppe/`、`data/construction_videos/` 同级），包含真实公开道路与违停场景图片及多场景交通视频，用于违规车辆识别功能的训练、调试与效果检验。

## 目录结构
- `images/`：14 张高清真实交通/违停场景图片，涵盖：
  - `sidewalk_parking`（机动车占用人行道违停）
  - `crosswalk_blocking`（占用人行横道/斑马线）
  - `no_parking_sign`（禁停标志附近违停）
  - `fire_hydrant_parking`（消防栓旁违停）
  - `red_light_intersection`（红灯路口通行/越线场景）
- `videos/`：3 段 1280×720 13～15 秒 H.264 MP4 真实交通视频：
  - `01_intersection_traffic_light.mp4`（路口红绿灯与车流）
  - `04_motorcycle_scooter_traffic.mp4`（摩托车/电动车道路通行）
  - `05_highway_multi_lane_traffic.mp4`（多车道高速车流与实线场景）
- `manifest.json`：完整文件清单、分辨率、时长与 Wikimedia Commons 原始来源记录。
