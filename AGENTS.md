# AGENTS.md

《强化学习与机器人控制》课程项目，围绕腿足机器人仿真、强化学习训练与实验验证。项目使用 Python 3.13 和 uv，Ruff 负责代码检查与格式化，课程文档使用 VitePress。

开始处理任务前，先阅读与改动相关的规范。目录、运行入口和命令以本仓库的实际实现为准。

| 规范 | 适用事项 |
| --- | --- |
| [项目架构与组织](.agent/project-standards.md) | 模块职责、依赖方向、功能归属和应用入口 |
| [对外接口与兼容性](.agent/interfaces.md) | 公开入口、输入输出、错误处理和接口变更 |
| [配置管理](.agent/configuration.md) | 模块配置、加载顺序、路径解析和密钥来源 |
| [命名规范](.agent/naming.md) | 代码标识符、目录、配置键和外部字段 |
| [文档与代码注释](.agent/documentation.md) | 项目文档、公开成员、文档字符串和注释 |
| [Git 提交规范](.agent/git-commits.md) | 提交主题、正文和页脚 |

## 项目技能

项目技能放在 `.agent/skills/`。处理相关任务前，阅读对应的 `SKILL.md`，再按需查看其中引用的说明和脚本。

| 技能 | 适用事项 |
| --- | --- |
| [SwanLab Skill](.agent/skills/swanlab-skill/SKILL.md) | 用 SDK 记录实验，用 CLI 查询指标及日志，以及绘制和比较实验曲线 |

## 项目结构

```text
main.py                   # 项目唯一运行入口
src/go2locomotion/
├── domain/               # Go2 仿真、训练与观测噪声的领域规则
├── application/          # 应用用例及依赖接口
├── api/                  # 组装公开应用操作
├── infrastructure/       # 第三方仿真框架适配
└── launchers/            # CLI、TUI 或 Web 启动适配和 args/ 参数定义
configs/                  # 按模块维护的运行配置
├── __init__.py           # 显式导出公共路径与各模块配置
├── _loader.py            # YAML 加载、环境覆盖和路径解析
├── paths.yaml            # 配置目录、dotenv 文件和公共路径
├── experiments/          # 按实验设定的训练参数
├── go2_baseline.yaml     # Go2 基线任务、设备和验证参数
├── go2_training.yaml     # PPO 分段训练及观测噪声参数
└── swanlab.yaml          # 实验记录的工作空间和项目配置
docs/
├── index.md              # 项目文档首页
├── project/              # 运行、架构、策略和实验结果
├── course/               # 课程全流程与核对表，含 requirements/ 和 plan/
├── deployment/           # 云端环境、日志和续训操作指南
└── .vitepress/           # 站点配置与文档导航
notebooks/
└── colab/                # Colab Go2 训练与续训入口
tests/
├── colab/                # GPU 和 Google Drive 验证 notebook
└── swanlab/              # 实验登录及指标上传验证 notebook
```

- 在所需环境中从根目录执行 `python main.py <command>`。业务代码放在 `src/go2locomotion/`，按职责区分领域、应用、基础设施、接口和启动层。依赖从外层指向内层。
- `README.md` 提供仓库简介和开发入口。项目使用和复现说明放在 `docs/project/`。课程材料从 `docs/course/` 进入，课程要求集中在 `docs/course/requirements/`，实验环境操作说明集中在 `docs/deployment/`。
- 核对课程约束时，从[课程全流程](docs/course/index.md)进入。配置 Colab、挂载 Drive、记录实验或恢复训练时，查阅[环境部署指南](docs/deployment/colab.md)。

## 配置管理

- 运行参数按职责分别写入模块 YAML。字段和非敏感默认值在 YAML 中维护。给现有模块新增字段时编辑对应的 YAML。
- `configs/__init__.py` 负责加载和公开导出。调用方直接使用 `from configs import paths` 或导入对应模块的 `*_config`。
- 配置目录、dotenv 文件和公共路径由 `configs/paths.yaml` 管理，相对路径基于仓库根目录解析。
- 模块参数按默认 YAML、选定的实验 YAML、`.env`、进程环境变量和显式启动参数的顺序覆盖。个人账号和 API Key 等凭据由环境或被 Git 忽略的 `.env` 提供。提交 notebook 前检查源代码和输出中的个人信息及凭据。

## 开发与验证

- 在仓库根目录用 `uv sync` 同步依赖。运行依赖声明在 `pyproject.toml` 的 `[project].dependencies`，开发工具维护在 `[dependency-groups].dev`。
- 运行 `uv run ruff check .` 和 `uv run ruff format --check .`。格式检查覆盖 Python、notebook 和 Markdown 中的 Python 代码块。
- 文档修改后，用 Node.js 22 或更新版本执行 `npm --prefix docs ci` 和 `npm --prefix docs run docs:build`。部署由 GitHub Pages 工作流处理。
- Colab 和 SwanLab notebook 用于交互验证。按单元格顺序执行，记录实际经过的验证步骤。配置变更后重启 kernel 再读配置。

## Git 提交

按职责拆分独立提交。配置功能、部署说明、环境验证和仓库规范分别归入对应的提交。使用 Conventional Commits，主题和正文使用中文，正文以至少两条简明说明交代改动及原因。
