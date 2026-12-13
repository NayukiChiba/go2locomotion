# 武汉大学课程报告

在项目根目录运行 `uv sync --extra course --extra play`。准备含中文组件、Fandol、latexmk、XeLaTeX、Biber 和 biblatex-gb7714-2015 的 TeX Live。构建会用 gh 在本目录的 whu-thesis 子目录独立检出固定提交 4f116f0。共享层通过上游类关闭学位专用页面。模板保持原样。macOS 若通用 Biber 无法自动提取 ARM 版本，构建仅在忽略的 build 内提取本机架构。

```bash
source .venv/bin/activate
python main.py report
python main.py verify
python main.py freeze
python main.py package
```

报告需要闭环统计和独立推理回合。输出位于 `outputs/course/reports/`。冻结需要完整实验包，含干净环境短训与 Drive 哈希，清单为 `outputs/runs/identification/freeze.json`。冻结清单覆盖代码、环境配置、日志、模型、真值轨迹和实验图表。报告与说明单独由包内 SHA256SUMS 校验。归档内的 model 和 figures 是便于阅读的副本。压缩包使用固定时间戳，使用相同输入重复构建可逐字节核对。

未提供身份时生成 `匿名-赛道 A.zip`。仅本地可建立已忽略的 `whu-reports/identity.local.json`，以字符串字段 `id` 和 `name` 保存学号和姓名。重跑 package 即按课程格式命名。此文件不会进入压缩包或 Git。提交前由作者核对报告、署名和文件名，按指定渠道提交。
