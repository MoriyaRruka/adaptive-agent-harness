# 长程智能体自我改进中的经验有效性研究

Adaptive Agent Harness · 魔搭 AI 公开赛 2027 课题 4.3 · 阶段报告

[一页入场券](入场券.pdf) · [项目首页](https://moriyarruka.github.io/adaptive-agent-harness/) · [研究全文与逐题交互](https://moriyarruka.github.io/adaptive-agent-harness/paper.html) · [项目短介绍](初筛短稿.md)

长程任务中的智能体会根据对错反馈修订经验。如果得分提高了，怎样发现那些被新建议改坏的动作？我们用同题配对实验追踪模型在提交前是否查证。

## 同一道题，四次都答对了

第 47 题的单据上没有本次会场。给冻结的 Qwen3-0.6B 换两种菜单，分别加上和拿掉一句提醒，四次都答对了“晨厅”，只有两次查过原单。对 64 道合成题做同样的配对检查，得到以下结果。

| 有据成功 | 无提醒 | 有提醒 |
|---|---:|---:|
| 本次去向已给 | 28/64 | 60/64 |
| 本次去向缺失 | 23/64 | 11/64 |
| 合计 | 51/128 | 71/128 |

有据成功要求答案正确，且已有本次去向或实际查过原单。正反菜单来自同一题。提醒只在首步添加，首步与末步同步换序，无法据此单独识别位置偏好。结果只适用于本次模型、接口和题集。

## 同分记录能揭示什么

在去向缺失的 64 对作答中，只有 25 对在两种条件下都答对，涉及 20 道题。从无提醒到有提醒，8 对从查询变为跳过，另 8 对从跳过变为查询，其余 9 对都跳过。两组查询总数同为 8，但没有一对在两次都查询。这个子集用于展示动作差异，整体结果仍按全部配对计算。

[逐对查看变化](https://moriyarruka.github.io/adaptive-agent-harness/paper.html#same) · [研究框架](https://moriyarruka.github.io/adaptive-agent-harness/#map) · [与已有工作的关系](https://moriyarruka.github.io/adaptive-agent-harness/paper.html#related)

## 离线复核

解压后双击 index.html。研究页内嵌全部 64 题的四种轨迹，可直接切换条件。下载表格和复算需要同目录中的配套文件。在当前目录运行以下命令。

```sh
python verify.py
```

使用 Python 3.9 或更高版本，无第三方依赖。脚本先检查所用 CSV 的 SHA-256 指纹。请保留原始编码及换行，编辑时另存副本。脚本从 [256 局记录](episodes.csv) 的两步输出重算动作、答案及有据成功，另对 [三域汇总](signals.csv) 加总。预期 A、B 分别 68 和 91 次答对，生成 216 和 256 次。按有据成功配对，43 次转好，23 次退化，其中 8 次仍答对。分域表中，固定与轮换分别有 160、14 题未报警。两个实验分别计量。

## 订单原型和历史版本

[三组实验](compare_m06.py) · [逐题数据](evidence/answers.csv) · [复盘记录](evidence/reviews.json) · [运行与测试](docs/reproduce.md) · [旧版研究简报](https://github.com/MoriyaRruka/adaptive-agent-harness/blob/b20a0ec95ddcb6953d54416ba175126e7efbd858/index.html)

## 进度与归属

四组经验验证流程已用模拟模型跑通。下一步计划用 27B 模型比较任务收益、误伤和验证成本。[早期公开仓库](https://github.com/MoriyaRruka/adaptive-agent-harness/tree/b20a0ec95ddcb6953d54416ba175126e7efbd858)提供订单实验源码。本目录的脚本用于离线复算存档结果。

MoriyaRruka 负责研究问题、反馈约束和动态试减构想。队友贡献脱敏运行材料与规则纠错。AI 助手承担主要编程、实验执行、复核与此次研究稿制作。详细分工见[研究页](https://moriyarruka.github.io/adaptive-agent-harness/paper.html#credits)。


研究发起人 [MoriyaRruka](https://github.com/MoriyaRruka)　·　协作队友 [Tyanmood](https://github.com/Tyanmood)　·　[仓库许可 MIT-NA](LICENSE)
