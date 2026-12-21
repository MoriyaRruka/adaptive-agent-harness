# 复核记录与重新运行

[返回项目首页](../README.md) · [实验设计与版本](experiment.md)

想核对首页的数字，直接看第 2 步。想自己调用模型，再看第 4 步。

在项目根目录打开终端，确认 `python` 使用 Python 3.12。前 3 步都能离线运行，无需安装第三方库或配置密钥。

## 1. 运行程序测试

```bash
python -X utf8 -B -m unittest discover -q
```

正常情况下，终端会显示 59 项测试通过和 `OK`。这些测试检查订单环境、判分、模拟请求、分组及错误处理。

## 2. 复核保存的实测记录

```bash
python -X utf8 -B -m doctest docs/reproduce.md
```

**没有输出就代表检查通过。** 想逐项查看结果，可以在命令末尾加上 `-v`。

上面的命令会自动运行下面的示例，逐条核对题库、提交记录和卡片版本。你不用再复制下面的代码。它能检查记录是否相互吻合，无法还原模型当时为什么这样作答。

```pycon
>>> import csv, json
>>> from pathlib import Path
>>> from compare_m06 import CASE_IDS, GROUPS, load_dataset
>>> from order_harness import grade
>>> data = load_dataset(Path("m06_cases.json").read_text(encoding="utf-8"))
>>> cases = {case.id: case for case in data.cases}
>>> with open("evidence/answers.csv", encoding="utf-8", newline="") as f:
...     rows = list(csv.DictReader(f))
>>> reviews = json.loads(Path("evidence/reviews.json").read_text(encoding="utf-8"))
>>> [(r["case_id"], r["group"]) for r in rows] == [("seed", "seed")] + [(c, g) for c in CASE_IDS for g in GROUPS]
True
>>> all(r["unit"] == cases[r["case_id"]].unit and grade(data.columns, cases[r["case_id"]], r["expected_yuan"]) for r in rows)
True
>>> all(grade(data.columns, cases[r["case_id"]], r["submitted_yuan"]) == bool(int(r["correct"])) for r in rows)
True
>>> [sum(int(r["correct"]) for r in rows[1:] if r["group"] == g) for g in GROUPS]
[0, 1, 1]
>>> sum(int(r["answer_lookups"]) for r in rows[1:])
0
>>> [(r["after_case"], r["version"]) for r in reviews]
[('seed', 1), ('yuan-a', 2), ('yuan-b', 3), ('fen', 4)]
>>> [[r["card_version"] for r in rows if r["group"] == g] for g in GROUPS]
[['', '', ''], ['1', '1', '1'], ['1', '2', '3']]
>>> [sum(s["operation"] == "lookup" for s in r["steps"]) for r in reviews]
[1, 1, 1, 1]

```

## 3. 查看实验计划和固定规则模拟

```bash
python -X utf8 -B compare_m06.py
python -X utf8 -B order_harness.py
```

第一条只输出分组、模型、题目和 `"live": false`。第二条运行早期固定规则模拟器，查完两列再计算，示例 A、B、A2 的提交分别为 20.00、2000.00、13.25。这里使用 [example.json](../example.json)，与首页模型实验使用的 [m06_cases.json](../m06_cases.json) 不同。

## 4. 可选的在线实验

此步骤会向魔搭推理服务发送合成任务和复盘内容，消耗配额并可能产生费用。需要对指定模型的调用权限。请先在自己的进程环境中安全配置 `MODELSCOPE_API_TOKEN`，勿把实际值写入代码、命令历史或仓库。无需为前三步配置。

```bash
python -X utf8 -B compare_m06.py --live --out run-local.jsonl
```

使用尚不存在的文件名，程序拒绝覆盖旧日志。每次答题或复盘请求的最大输出为 4096 token。固定调用 `Qwen/Qwen4-35B-A3B`，不切换服务。底层单题客户端还保留一个可选的其他服务配置，M06 不使用它。

完成时摘要应包含 `"stop_reason": "finished"` 和 `"incomplete": false`。若输出截断、限流重试耗尽或未取得有效判分，请保留中断状态，勿把缺失结果填成答错。原始 JSONL 仅供本地核查，默认不纳入版本控制。模型采样和服务可用性会变化，无需期待逐字复现原卡片或分数。
