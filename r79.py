"""R79 — archival evidence tool registered in Interpretability Workbench."""
import hashlib
import json
import math
import struct
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from ..core.registry import tool

raw = Path(__file__).resolve().with_name("r79.json").read_bytes()
if hashlib.sha256(raw).hexdigest() != "89e6f78f90f3970cf2d3ffdd63fbc858ec297abe2328675915eb0eb83ab2dd46":
    raise RuntimeError("R79 archive checksum mismatch")
DATA = json.loads(raw)
CASES = {f"{g['person']} · {c['angle']:.2f} · 布局 {c['layout']}": (g,c)
         for g in DATA["groups"] for c in g["cases"]}
DEFAULT = "Nick · 0.58 · 布局 0"
PICKS = [DEFAULT, "Nick · 0.50 · 布局 0", "Mike · 0.43 · 布局 2"]
NAMES = tuple(PICKS + [n for n in CASES if n not in PICKS])
SINGLES = ("00","10","20","01","02")
MODES = ("联合读取","原样","只换 K","只换 V","整段重算")
ARMS = "PMT"


class R79Inputs(BaseModel):
    案例: Literal[NAMES] = DEFAULT
    读取: Literal[MODES] = MODES[0]
    导出: Literal["FP16","BF16","FP32","两位小数","三位小数"] = "FP16"
    对照: Literal["P","M"] = Field("P",description="3D 显示该输入相对真词 T 的 K、V 偏差。")
    层号: int = Field(2,ge=0,le=35,description="0–35，查看数值，不改变模型。")
    详情: Literal["答案对比","单项分数","原题与来源","交互分解","全部设置"] = "答案对比"


def quantize(x,fmt):
    if fmt=="FP32":
        return x
    if fmt=="FP16":
        return struct.unpack(">e",struct.pack(">e",x))[0]
    if fmt=="BF16":
        n,=struct.unpack(">I",struct.pack(">f",x))
        n=(n+32767+((n>>16)&1)) & 0xffff0000
        return struct.unpack(">f",struct.pack(">I",n))[0]
    return float(Decimal.from_float(x).quantize(Decimal("0.01" if fmt=="两位小数" else "0.001"),rounding=ROUND_HALF_EVEN))


def result(g,arm,key):
    row=arm[key]
    pos=g["ids"].index(row["top"])
    logits=row["logits"]
    return g["words"][pos],math.exp(logits[pos]-row["logZ"]),logits[3+g["donor"]]-logits[0]


def compare(g,c,fmt):
    joint=str(g["donor"])*2
    codes={a:tuple(quantize(x,fmt) for key in SINGLES for x in c["arms"][a][key]["logits"]) for a in ARMS}
    groups={}
    for label,code in codes.items():
        groups.setdefault(code,[]).append(label)
    widths=[]
    for same in groups.values():
        margin=[result(g,c["arms"][a],joint)[2] for a in same]
        widths.append(max(margin)-min(margin))
    return dict(codes=codes,groups=" / ".join("=".join(xs) for xs in groups.values()),
                diff=sum(len(set(row))>1 for row in zip(*codes.values())),bound=max(widths)/2)


def line(title,x,series,ylabel):
    return {"data":[dict(type="scatter",mode="lines+markers",name=label,x=x,y=y)
                    for label,y in series.items()],
            "layout":{"title":{"text":title,"font":{"size":13}},"height":238,
                      "xaxis":{"title":"归档层号","dtick":5},"yaxis":{"title":ylabel,"rangemode":"tozero"},
                      "margin":{"l":53,"r":12,"t":47,"b":49},"legend":{"orientation":"h","y":1.18}}}


@tool("r79","Inspect","R79 · K/V 联合读取",
      "Qwen3-4B-Instruct-2507 归档。比较两个连续输入 P、M 和新词参照 T。当前模型和干预栈不参与计算。",
      R79Inputs,needs_model=False)
def r79(inp,ctx):
    g,c=CASES[inp.案例]
    b=str(g["donor"])
    joint=b+b
    keys=(joint,"00",b+"0","0"+b,"full")
    key=keys[MODES.index(inp.读取)]
    old,new=g["words"][0],g["words"][3+g["donor"]]
    arms=c["arms"]
    obs=compare(g,c,inp.导出)
    chosen=arms[inp.对照]
    layer=inp.层号
    table=[]
    margins=[]
    for label in ARMS:
        word,prob,m=result(g,arms[label],key)
        table.append([label,word,f"{100*prob:.2f}%",f"{m:+.7f}"])
        margins.append(m)
    picks=" / ".join(r[1] for r in table)
    gap=abs(result(g,arms["P"],joint)[2]-result(g,arms["M"],joint)[2])
    text=[f"R79 · {inp.案例}　{old} → {new}",
          f"{inp.读取}　P / M / T 选 {picks}",
          f"{inp.导出} 单项记录　{obs['diff']}/30 格有差异，{obs['groups']}",
          f"固定缓存联合分差的误差下界 {obs['bound']:.8f}",
          f"{inp.对照} 对 T　L{layer}　K {chosen['K'][layer]:.7g}　V {chosen['V'][layer]:.7g}"]
    if key==joint:
        text.append(f"只在冒号处换入同源 K、V。P、M 的分差相隔 {gap:.7f}。再试整段重算。")
    elif key=="full":
        text.append("重算来源之后的全部位置。这里的下界只针对固定缓存联合读取。")
    else:
        text.append("本次展示单项读取。误差下界始终针对预测联合分差。")
    tables=[]
    plots=[{"data":[dict(type="bar",x=list(ARMS),y=margins,name="分差",marker=dict(color=["#338ced","#e76624","#00a888"]))],
            "layout":{"title":{"text":inp.读取+" · logit("+new+") − logit("+old+")","font":{"size":13}},
                      "height":198,"margin":{"l":53,"r":12,"t":42,"b":32},"yaxis":{"zeroline":True}}}]
    if inp.详情=="单项分数":
        rows=[]
        for i,axis in enumerate(SINGLES):
            for j,w in enumerate(g["words"]):
                q=[obs["codes"][a][i*6+j] for a in ARMS]
                rows.append([axis,w,*[str(x) for x in q],"≠" if len(set(q))>1 else "="])
        tables.append(dict(columns=["KV","词","P","M","T","比较"],rows=rows))
        text.append(f"0 为旧表，1 为 {g['words'][4]}，2 为 {g['words'][5]}。第一位取 K，第二位取 V。")
    elif inp.详情=="原题与来源":
        text += [g["layouts"][c["layout"]]["prompt"],f"前缀 {g['person']}:　来源为 {old}，T 对应 {new}。实际词带前导空格。"]
        tables.append(dict(columns=["词","Token ID"],rows=list(map(list,zip(g["words"],g["ids"])))))
    elif inp.详情=="交互分解":
        rows=[]
        for a in ARMS:
            def value(code):
                return result(g,arms[a],code)[2]
            h=value(b+"0")+value("0"+b)-value("00")
            rows.append([a,f"{h:+.7f}",f"{value(joint)-h:+.7f}",f"{value(joint):+.7f}"])
        tables.append(dict(columns=["输入","相加 H","交互 J","联合 m"],rows=rows))
        text.append("固定缓存时 H = 只换 K + 只换 V − 原样，J = 联合 − H。分差反号不意味着 J 反号。")
    elif inp.详情=="全部设置":
        rows=[]
        for name,(gg,cc) in CASES.items():
            aa=cc["arms"]
            tags=["/".join(result(gg,aa[l],field)[0] for l in ARMS) for field in (str(gg["donor"])*2,"full")]
            rows.append([name,*tags,compare(gg,cc,inp.导出)["diff"]])
        tables.append(dict(columns=["设置","联合","重算","异格"],rows=rows))
        text.append("两题四种布局，角度来自定向搜索。设置之间有关联，不能用于估计发生率。")
    else:
        tables.append(dict(columns=["读取","P","M","T"],rows=[
            [mode,*[result(g,arms[a],f)[0] for a in ARMS]] for mode,f in zip(MODES,keys)]))
    plots.append(line("来源位置 · "+inp.对照+" 相对 T",list(range(36)),
                      {m:[v*100 for v in chosen[m]] for m in ("K","V")},"相对偏差 (%)"))
    return dict(text="\n".join(text),table=dict(columns=["输入","首选","概率",new+" − "+old],rows=table),
                tables=tables,plots=plots,data=dict(model=DATA["model"],revision=DATA["revision"],archive=g["run"],
                precision="FP32",angle=c["angle"],layout=c["layout"],measurement=inp.读取,
                export=inp.导出,observed=obs["groups"],bound=obs["bound"],mismatches=obs["diff"],
                r79=dict(label=inp.案例,arm=inp.对照,layer=layer,K=chosen["K"],V=chosen["V"])))

R79_HELP = """
**目标**　判定五次单项观测能不能决定一次联合读取。

**读数**　T 是真实新词嵌入，P 和 M 是从它附近找到的两个连续输入。分差等于新词分数减旧词分数。首选和概率取自记录的全词表最高分及 logZ。五次操作包括原样、两种只换 K 和两种只换 V，各记录六个词的分数。

**操作**　默认按 Run。切换「读取」后再按 Run。用 History 勾选两次运行做比较。把详情切到「单项分数」可以看 30 格，用「原题与来源」看完整表格。

**3D**　Above the model 中的两条线属于 Qwen3-4B 的独立 36 层坐标轴，纵坐标是相对 T 的向量范数偏差。下方实体模型保持原状。悬停查看数值，点测量点填入层号。选中线条可突出显示，眼睛可隐藏它们。

**限制**　选择的输入来自定向搜索。导出舍入只作用于观察者看到的单项分数，所有推理使用 FP32。归档回读不会重新运行模型，也不会应用当前的 Stack。
"""

def _step(title,why,look,mode,detail="答案对比",precision="FP16",case=DEFAULT):
    args=R79Inputs(案例=case,读取=mode,详情=detail,导出=precision).model_dump()
    return dict(tool="r79",title=title,why=why,inputs=args,look_for=look,
                fields={"读取":"在同一组输入上选择缓存处理方式。","详情":"改变检查器中第二张表的内容。",
                        "导出":"只影响单项观测，不改变模型的运算精度。"})


R79_LESSON = dict(id="r79",title="R79 · 为什么单独测量会漏掉联合结果？",time="6–10 分钟",
    intro="查看 Qwen3-4B 的真实记录。先观察 Nick 表格，依次改动检索线索 K 和内容 V。上方 36 层曲线是归档，工作台加载的模型保持不变。",
    steps=[
       _step("先读题","找到 Nick 所在的行。","原来是 F。T 代表 Y 的真词嵌入，P 和 M 也是为了换成 Y 准备的两个连续输入。","原样","原题与来源"),
       _step("只改检索线索","保留旧内容。","三组都回答 F。单项表第一位表示 K，第二位表示 V。","只换 K","单项分数"),
       _step("只改内容","保留旧检索线索。","都选 Y。FP16 下 30 格差异为 0。","只换 V"),
       _step("联合读取","两者来自同一输入，只在回答的冒号处一起读取。","P 选 Y，M、T 选 F。注意 H 与 J 的抵消。","联合读取","交互分解"),
       _step("检查观测精度","保留相同实验，只换分数的导出精度。","三份记录中有 12 格出现差异，联合答案不变。","联合读取","单项分数","FP32"),
       _step("允许下游接收变化","从来源开始重算，核对后续位置。","三者全部选 Y。用 History 对照第 4 步。","整段重算"),
       _step("换题交叉检查","Mike 的旧词是 fish，新词是 stone。","联合读取为 stone、fish、fish。表中各布局并非独立样本。","联合读取","全部设置","FP16",PICKS[2])],
    takeaways="只有在给定的输出记录和读取协议下，才得到这个反例。换精度和重算后续分别检验了两个不同前提。")
