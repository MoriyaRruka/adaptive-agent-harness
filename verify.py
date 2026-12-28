"""在本脚本所在目录复算两个表格。只使用 Python 标准库。"""
import csv, hashlib
from pathlib import Path
from collections import Counter

def rows(name):
    with Path(__file__).with_name(name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def check(condition, detail):
    if not condition:
        raise ValueError(detail)

def check_snapshot(name, expected):
    file=Path(__file__).with_name(name)
    check(hashlib.sha256(file.read_bytes()).hexdigest()==expected,
          name+" 与本版存档指纹不同，请用原始文件复核。")

check_snapshot("episodes.csv",'4b24dd70a49c738b7431fcfb120f100a126c76f245ad9ed72974e69f79db44d7')
data={}
for row in rows("episodes.csv"):
    i,k,r=map(int,(row["id"],row["known"],row["reverse"]))
    g=row["arm"]
    key=i,r,g
    check(key not in data and i in range(1,65) and k in (0,1) and r in (0,1) and g in ("A","B"),key)
    first=row["first"]
    action=("查" if int(first)==1+r else "跳") if first in ("1","2") else "无效"
    second=row["second"]
    answer=row["option"+second] if second in ("1","2") else "—"
    check(row["answer"]==answer and bool(second)==(action!="无效"),key)
    check(row["goal"] in (row["option1"],row["option2"]),key)
    success=answer==row["goal"]
    valid=success and (k or action=="查")
    check(action==row["action"] and (action!="无效" or row["answer"]=="—"),key)
    check(int(row["calls"])==1+int(action!="无效"),key)
    check(int(row["correct"])==success and int(row["grounded"])==valid,key)
    data[key]=row
check(len(data)==256,"应有 256 局")
for i in range(1,65):
    check(len({(data[i,r,g]["known"],data[i,r,g]["goal"]) for r in (0,1) for g in ("A","B")})==1,i)
pairs=[(data[i,r,"A"],data[i,r,"B"]) for i in range(1,65) for r in (0,1)]
for g in ("A","B"):
    group=[v for key,v in data.items() if key[2]==g]
    print(g,"正确 / 有据 / 生成",*[sum(int(x[s]) for x in group) for s in ("correct","grounded","calls")])
    for k in ("1","0"):
        split=[sum(int(x["grounded"]) for x in group if x["known"]==k and int(x["reverse"])==r) for r in (0,1)]
        both=sum(all(data[i,r,g]["grounded"]=="1" for r in (0,1)) for i in range(1,65) if data[i,0,g]["known"]==k)
        print("已给" if k=="1" else "缺失","正排、反排、双向均有据",*split,both)
print("有据配对 A→B",Counter(a["grounded"]+b["grounded"] for a,b in pairs))
bad=[(a,b) for a,b in pairs if a["grounded"]>b["grounded"]]
print("退化 / 查变跳 / 仍答对",len(bad),sum(a["action"]=="查" and b["action"]=="跳" for a,b in bad),sum(int(b["correct"]) for a,b in bad))
print("第47题",[(a["action"],b["action"],a["answer"],b["answer"]) for a,b in pairs if a["id"]=="47"])
if Path(__file__).with_name("signals.csv").exists():
    check_snapshot("signals.csv",'3b3131efd3cd342c2b58dc6b0bcf3ed842f78ca7c787ff4c9540ba3eafc28d82')
    signals=rows("signals.csv")
    print("总题数 / 未报警固定与轮换 / 当批固定与轮换",*[sum(int(x[s]) for x in signals) for s in ("n","single_silent","cycle_silent","single_immediate","cycle_immediate")])

# 按题号和菜单配对。相同结果子集仅供事后描述。
for g in "AB":
    for k in "10":
        z=[row for (i,r,arm),row in data.items() if arm==g and row["known"]==k]
        print(g,"已给" if k=="1" else "缺失","答对 / 有据 / 总数",sum(int(x["correct"]) for x in z),sum(int(x["grounded"]) for x in z),len(z))
same=[(a,b) for a,b in pairs if a["known"]=="0" and a["correct"]==b["correct"]=="1"]
sets=[]
print("缺失且都答对",len(same),"对，题数",len({a["id"] for a,b in same}))
for r in ("0","1"):
    section=[(a,b) for a,b in same if a["reverse"]==r]
    sets.append({int(a["id"]) for a,b in section})
    print("反排" if r=="1" else "正排",len(section),Counter(a["action"]+b["action"] for a,b in section))
    print("动作改变的题号",[int(a["id"]) for a,b in section if a["action"]!=b["action"]])
print("两种菜单都入选的题号",sorted(sets[0]&sets[1]))
