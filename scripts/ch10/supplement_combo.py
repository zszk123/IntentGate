"""ch10 定向补数:给红线未过的类目补「一句话多个诉求」的组合样本,只进训练集。
背景:错例复核显示模型在多诉求句上只判出主诉求、漏掉次要诉求(「用两天就坏了,当时是活动价买的」
漏质量问题)。组合样本要求同时字面命中「弱类目 + 任一其他类目」,生成后交预标器独立复核:
两个类目都被预标出来才收录,标签以预标结果为准(字面提到几个诉求就打几个标签)。
运行:python -u scripts/ch10/supplement_combo.py(需聊天上游)。产物 supplement_combo.jsonl
由 build_dataset 并入训练集;已存在的 train.jsonl 会直接追加,省得重跑一遍改写增强。"""
import asyncio
import json
import pathlib
from collections import Counter

import openai
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field, ValidationError

from app.core.llm import structured
from app.core.taxonomy import LABEL2ID, TOPIC_NAMES, terminology_table
from scripts.ch10.prelabel import prelabel_batch

OUT = pathlib.Path(__file__).parent / "supplement_combo.jsonl"
DATA = pathlib.Path("data/ch10/dataset")
WEAK = ("质量问题", "尺码", "退换货", "商品信息")     # 上一轮红线未过的类目
PER_PAIR, PER_SINGLE = 3, 10                         # 每个「弱类目×其他类目」组合 / 每个弱类目的单诉求句
LLM_ERRORS = (OutputParserException, ValidationError, openai.APIError)

GEN_PROMPT = """你是电商客服语料造数员。为猫用品电商「喵喵优选」(卖猫粮、冻干、猫零食、猫砂盆、\
猫抓板、猫窝、猫爬架、猫碗、逗猫棒、项圈等)生成 {n} 条模拟用户问题,每条都要字面命中:{target}

17 类权威术语表:
{terminology}

要求:
1. 每条一句独立、语义完整的口语化用户问题,长短语气多样,贴近真实客服提问,彼此不重复。
2. 诉求都由用户自己说出来,别只靠暗示;用口语描述诉求,不要直接报类目名(类目名本身就是日常说法的除外)。
3. 可以带一点情绪、错别字或方言。"""


class _Item(BaseModel):
    text: str = Field(description="一条模拟用户问题")


class _Items(BaseModel):
    items: list[_Item] = Field(description="生成的问题列表")


async def gen(target: str, n: int) -> list[str]:
    """生成 n 条并补足缺额;连续失败直接抛,造不齐就不写盘。"""
    chain = structured(_Items)                       # 造数要多样性,沿用默认温度
    out: list[str] = []
    for attempt in range(5):
        try:
            r: _Items = await chain.ainvoke(GEN_PROMPT.format(
                n=n - len(out), target=target, terminology=terminology_table()))
        except LLM_ERRORS:
            await asyncio.sleep(3 * (attempt + 1))
            continue
        out += [it.text.strip() for it in r.items if it.text and it.text.strip()]
        if len(out) >= n:
            return out[:n]
    raise RuntimeError(f"{target} 连续多次没造够 {n} 条,只得到 {len(out)} 条")


async def main() -> None:
    seen = {json.loads(l)["text"] for name in ("train", "val", "test")
            for l in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    sem = asyncio.Semaphore(6)
    combos = [(a, b) for a in WEAK for b in TOPIC_NAMES if b != a]
    specs = combos + [(a,) for a in WEAK]

    async def one(spec: tuple[str, ...]) -> list[tuple[str, set[str]]]:
        async with sem:
            if len(spec) == 2:      # 谁主谁次要多样化,免得模型学成「弱类目只在句首才算」
                target = (f"「{spec[0]}」和「{spec[1]}」两个诉求"
                          f"(谁主谁次要多样化,不要总把「{spec[0]}」放在句首)")
                texts = await gen(target, PER_PAIR)
            else:
                texts = await gen(f"「{spec[0]}」这一个诉求(只限这一类,别带出别的诉求)", PER_SINGLE)
            return [(t, set(spec)) for t in texts]

    cand = [g for group in await asyncio.gather(*map(one, specs)) for g in group if g[0] not in seen]
    labels = await prelabel_batch([t for t, _ in cand])      # 预标器独立复核
    kept: list[dict] = []
    for (text, need), lbs in zip(cand, labels, strict=True):
        if need <= set(lbs) and text not in seen:            # 诉求没凑齐的不收,免得把噪声喂给模型
            seen.add(text)
            kept.append({"text": text, "labels": sorted(lbs, key=LABEL2ID.get)})
    counts = Counter(lb for s in kept for lb in s["labels"])
    print(f"候选 {len(cand)} 条,预标复核通过并收录 {len(kept)} 条;"
          + " ".join(f"{k}={v}" for k, v in counts.most_common()))
    OUT.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in kept), encoding="utf-8")
    with (DATA / "train.jsonl").open("a", encoding="utf-8") as f:
        # 原文件末行若没有换行符,新记录会直接粘在最后一行后面(实测踩过:两条例挤成一行)
        if not (DATA / "train.jsonl").read_bytes().endswith(b"\n"):
            f.write("\n")
        f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in kept)
    print(f"已写 {OUT} 并追加进训练集")


if __name__ == "__main__":
    asyncio.run(main())
