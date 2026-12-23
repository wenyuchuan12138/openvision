# 违规车辆识别训练与检验数据集

位于 `data/traffic_violations/`（与 `data/construction_ppe/`、`data/construction_videos/` 同级），包含真实公开道路与违停场景图片及多场景交通视频，用于「静动状态 Token → 中国交规」违规车辆识别功能的训练、调试与效果检验。

## 目录结构
- `images/`：45 张高清真实交通/违停场景图片，涵盖三大类：
  - **静态违停类**：人行道违停、斑马线违停、禁停标志附近违停、消防栓旁违停、违规停放等；
  - **动态行驶违规类**：红灯路口通行、斑马线行人交互、多车道实线/高速车流、摩托车/电动车骑行等；
  - **正常合规对照类**：合法泊位停放与正常道路通行对照图（用于验证静动 Token 门控无误报）。
- `videos/`：5 段 720p H.264 MP4 真实交通视频（13～15 秒）：
  - `01_intersection_traffic_light.mp4`
  - `02_crosswalk_pedestrian_cars.mp4`
  - `03_urban_road_lane_vehicles.mp4`
  - `04_motorcycle_scooter_traffic.mp4`
  - `05_highway_multi_lane_traffic.mp4`
- `manifest.json`：完整文件清单、分类标签、分辨率、时长与 Wikimedia Commons 原始来源记录。
