import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'Go2 四足机器人强化学习运动控制',
  description: 'Go2 强化学习运动控制的安装、复现、模型接口与实验结果',
  lang: 'zh-CN',
  base: process.env.DOCS_BASE || '/',
  themeConfig: {
    nav: [
      { text: '项目文档', link: '/project/', activeMatch: '^/project/' },
      { text: '命令速查', link: '/project/commands' },
      { text: '环境部署', link: '/deployment/colab', activeMatch: '^/deployment/' },
      { text: '课程资料', link: '/course/', activeMatch: '^/course/' }
    ],
    sidebar: {
      '/course/': [
        {
          text: '课程资料',
          items: [
            { text: '课程全流程', link: '/course/' },
            { text: '四份论文与图表索引', link: '/course/reports' },
            { text: '论文与提交核对表', link: '/course/checklist' }
          ]
        },
        {
          text: '作业要求',
          collapsed: false,
          items: [
            { text: '作业总览', link: '/course/requirements/' },
            { text: '赛道与选题', link: '/course/requirements/tracks' },
            { text: '技术与实验要求', link: '/course/requirements/technical' },
            { text: '进度与评分', link: '/course/requirements/schedule' },
            { text: '提交与学术规范', link: '/course/requirements/submission' },
            { text: '常见问题', link: '/course/requirements/faq' },
            { text: '参考论文', link: '/course/requirements/references' },
            { text: '术语表', link: '/course/requirements/glossary' }
          ]
        },
        {
          text: '课程阶段计划',
          collapsed: false,
          items: [
            { text: '阶段进展与路线图', link: '/course/plan/' },
            { text: 'M1 环境跑通', link: '/course/plan/m1-environment' },
            { text: 'M1 进展说明', link: '/course/plan/m1-progress' },
            { text: 'M2 基线与改进方案', link: '/course/plan/m2-baseline' },
            { text: 'M3 速度跟踪与消融', link: '/course/plan/m3-experiments' },
            { text: 'Go2 对照实验记录', link: '/course/plan/go2study' },
            { text: 'M4 最终提交', link: '/course/plan/m4-submission' }
          ]
        }
      ],
      '/project/': [
        {
          text: '运行与查阅',
          items: [
            { text: '项目总览', link: '/project/' },
            { text: '安装与复现步骤', link: '/project/reproduction' },
            { text: '命令速查与单次运行', link: '/project/commands' },
            { text: '批量实验命令', link: '/project/batch-commands' }
          ]
        },
        {
          text: '控制原理与实现',
          items: [
            { text: '控制任务、奖励与 PPO', link: '/project/control' },
            { text: '观测、动作与模型加载', link: '/project/policy' },
            { text: '代码结构与配置', link: '/project/architecture' }
          ]
        },
        {
          text: '实验与证据',
          items: [
            { text: '基线、配对设计与评分', link: '/project/protocol' },
            { text: '六组消融与结果解读', link: '/project/results' },
            { text: '摩擦辨识与闭环验证', link: '/project/adaptation' },
            { text: '数据、截图与逐帧复算', link: '/project/evidence' },
            { text: '研究依据与软件来源', link: '/project/references' }
          ]
        }
      ],
      '/deployment/': [
        {
          text: '训练环境',
          items: [
            { text: '本地 NVIDIA GPU', link: '/deployment/local-gpu' },
            { text: 'Google Colab', link: '/deployment/colab' },
            { text: '批量实验与回放', link: '/deployment/go2study' }
          ]
        },
        {
          text: 'Colab 操作指南',
          items: [
            { text: '在 VS Code 连接 Colab GPU', link: '/deployment/colab/connect-gpu' },
            { text: '挂载 Google Drive', link: '/deployment/colab/mount-drive' },
            { text: '用 SwanLab 记录实验', link: '/deployment/colab/swanlab' },
            { text: '跑通保存和断点续训', link: '/deployment/colab/resume-training' },
            { text: '接入正式机器人训练', link: '/deployment/colab/robot-training' }
          ]
        }
      ]
    },
    outline: {
      label: '本页目录',
      level: [2, 3]
    },
    docFooter: {
      prev: '上一页',
      next: '下一页'
    },
    search: {
      provider: 'local'
    }
  }
})
