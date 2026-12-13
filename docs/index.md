---
layout: home
hero:
  name: Go2 Locomotion
  text: 四足机器人速度跟踪
  tagline: 在 MuJoCo 中复现 Unitree Go2 平地小跑，比较速度奖励、陀螺仪漂移和足端摩擦辨识对运动控制的影响。
  actions:
    - theme: brand
      text: 阅读项目文档
      link: /project/
    - theme: alt
      text: 复现实验
      link: /project/reproduction
    - theme: alt
      text: 命令速查
      link: /project/commands
features:
  - title: 跟踪误差下降了多少
    details: 同一平地漂移测试中，水平速度 RMSE 从 0.548 降至 0.154 m/s。查看六组消融和转向代价。
    link: /project/results
  - title: 如何使用最终策略
    details: 了解 progress42 的 47 维输入、12 维动作、归一化和独立推理验证。
    link: /project/policy
  - title: 如何批量做消融
    details: 分清 ablation、adaptive 和 study，查看各阶段需要什么、写到哪里以及何时可以复用结果。
    link: /project/batch-commands
  - title: 辨识更准，控制更好吗
    details: 比较单帧和一秒历史的估计误差，再看 1,260 个闭环回合为何仍选用原来的 47 维策略。
    link: /project/adaptation
  - title: 如何核对原始轨迹
    details: 从截图追溯到姿态帧，用 50 Hz 记录重算一次侧推超时。
    link: /project/evidence
  - title: 如何定位实现
    details: 从 train、eval 和 study 追踪到配置、领域规则、仿真后端和原始记录。
    link: /project/architecture
---
