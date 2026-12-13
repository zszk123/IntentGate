"""ch10 标注复核:按预标的标注铁律逐条检查数据集标签,只修正有依据的错标。
背景:红线评测的错例复核发现两类系统性错标——多诉求句漏标次要诉求(「开线了想换,运费你们出吧」
只标了运费)、「其他」误标(问材质被标成其他)。考题答案本身有错,红线就量不准模型。
复核口径与 prelabel.PRELABEL_PROMPT 的铁律同源,不另立规则;验证/测试只改标签,题目一条不换。
运行:
  python -u scripts/ch10/relabel_review.py           调大模型出提案,落 reports/label_review.jsonl
  python -u scripts/ch10/relabel_review.py --apply   按提案文件改写数据集(不再调模型)
自动采纳的只有两类:补漏标的类目、摘掉与具体类目并存的「其他」;要删具体类目的提案只记录不执行。"""
import argparse
import asyncio
import json
import pathlib
from collections import Counter

import openai
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field, ValidationError

from app.core.llm import structured
from app.core.taxonomy import LABEL2ID, terminology_table

DATA = pathlib.Path("data/ch10/dataset")
CORPUS = pathlib.Path("data/ch10/corpus_labeled.jsonl")
REPORT = pathlib.Path("data/ch10/reports/label_review.jsonl")
SPLITS = ("train", "val", "test")
BATCH_SIZE = 20
LLM_ERRORS = (OutputParserException, ValidationError, openai.APIError)

REVIEW_PROMPT = """你是电商客服主题标注复核员。逐条检查下面用户问题的已有标签是否符合术语表和标注铁律。

术语表(类目:边界说明(示例)):
{terminology}

标注铁律:
1. 字面提到几个诉求就打几个标签,一个不多一个不少。「买大了想退」→ 尺码+退换货;\
「这鞋买大了一码」→ 只标尺码,不许因为「可能要退」就脑补退换货。
2. 近邻边界:修归保修维修、退归退换货;运费管钱、物流管货;价保是补差价、优惠活动是券和满减。
3. 方言、口语、错别字要看穿字面认诉求:「俺买的那玩意儿咋还没到俺这疙瘩」是物流;「退活」是「退货」的错字。
4. 都对不上才标「其他」;命中任一具体类目就不能再带「其他」。

复核口径:
- 漏标:句中字面提到了某个诉求,已有标签里却没有 → 写进 add。
- 错标:已有标签与句意对不上 → 写进 remove。
- 标签没问题、或拿不准的条目不要列出;类目名取术语表原文。

待复核问题:
{items}"""


class _Fix(BaseModel):
    idx: int = Field(description="待复核问题的序号")
    add: list[str] = Field(description="漏标的类目名,取术语表原文")
    remove: list[str] = Field(description="错标的类目名")
    reason: str = Field(description="依据:对应术语表哪条边界说明")


class _Fixes(BaseModel):
    fixes: list[_Fix] = Field(description="只列需要修正的条目,标签没问题的不要列")


def _load(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _dump(path: pathlib.Path, samples: list[dict]) -> None:
    path.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples),
                    encoding="utf-8")


def _revise(labels: list[str], fix: _Fix) -> tuple[list[str], list[str]]:
    """按提案改标签,返回 (新标签, 不自动执行、留给人看的删除项)。"""
    new = labels + [lb for lb in dict.fromkeys(fix.add) if lb in LABEL2ID and lb not in labels]
    if "其他" in new and len(new) > 1:      # 命中具体类目就不能再带「其他」
        new.remove("其他")
    manual = [lb for lb in fix.remove if lb in labels and lb != "其他"]
    return new, manual


async def review(rows: list[dict], concurrency: int = 8) -> dict[int, _Fix]:
    """逐批复核,返回 {行号: 修正提案}。任何一批连续失败都直接抛出:漏复核的行等于被默认「没问题」。"""
    chain = structured(_Fixes, temperature=0)    # 评审链路取 0,同一份题复核结果要可复现
    sem = asyncio.Semaphore(concurrency)

    async def one(chunk: list[dict]) -> list[_Fix]:
        items = "\n".join(f"{i}. 问题:{r['text']} | 已有标签:{'、'.join(r['labels'])}"
                          for i, r in enumerate(chunk, 1))
        prompt = REVIEW_PROMPT.format(terminology=terminology_table(), items=items)
        async with sem:
            for attempt in range(3):
                try:
                    r: _Fixes = await chain.ainvoke(prompt)
                    return r.fixes
                except LLM_ERRORS:
                    await asyncio.sleep(3 * (attempt + 1))
        raise RuntimeError(f"一批 {len(chunk)} 条连续三次复核失败,首条:{chunk[0]['text'][:20]}…")

    chunks = [rows[i:i + BATCH_SIZE] for i in range(0, len(rows), BATCH_SIZE)]
    fixes: dict[int, _Fix] = {}
    for c, chunk_fixes in enumerate(await asyncio.gather(*map(one, chunks))):
        for f in chunk_fixes:
            if 1 <= f.idx <= len(chunks[c]):
                fixes[c * BATCH_SIZE + f.idx - 1] = f
    return fixes


def apply(records: list[dict]) -> None:
    """按提案改写数据集,题目与划分不动;语料是数据集的源,同步修正,免得下次重建又带出旧错标。
    提案的旧标签与现文件对不上的条目跳过并提示,防止改错行。"""
    plan = {r["text"]: (r["old"], r["new"]) for r in records if r["new"] != r["old"]}
    for name in SPLITS:
        path = DATA / f"{name}.jsonl"
        samples = _load(path)
        changed = skipped = 0
        for s in samples:
            if s["text"] not in plan:
                continue
            old, new = plan[s["text"]]
            if s["labels"] != old:
                skipped += 1
                continue
            s["labels"] = new
            changed += 1
        _dump(path, samples)
        print(f"{name}: 改写 {changed} 条" + (f",跳过 {skipped} 条(标签已变化)" if skipped else ""))
    corpus = _load(CORPUS)
    synced = 0
    for s in corpus:
        if s["text"] in plan and s["labels"] == plan[s["text"]][0]:
            s["labels"] = plan[s["text"]][1]
            synced += 1
    _dump(CORPUS, corpus)
    print(f"语料同步修正 {synced} 条")


async def main(apply_mode: bool) -> None:
    if apply_mode:
        apply(_load(REPORT))
        return
    data = {n: _load(DATA / f"{n}.jsonl") for n in SPLITS}
    rows = [{"split": n, **s} for n, samples in data.items() for s in samples]
    records = []
    for i, fix in sorted((await review(rows)).items()):
        new, manual = _revise(rows[i]["labels"], fix)
        if new != rows[i]["labels"] or manual:
            records.append({"split": rows[i]["split"], "text": rows[i]["text"],
                            "old": rows[i]["labels"], "new": new,
                            "manual_remove": manual, "reason": fix.reason})
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                      encoding="utf-8")
    for n in SPLITS:
        recs = [r for r in records if r["split"] == n]
        print(f"{n}: 复核 {len(data[n])} 条,修正 {sum(r['new'] != r['old'] for r in recs)} 条,"
              f"待人工确认 {sum(bool(r['manual_remove']) for r in recs)} 条")
    adds = Counter(lb for r in records for lb in r["new"] if lb not in r["old"])
    print("补标分布:" + " ".join(f"{k}={v}" for k, v in adds.most_common()))
    print(f"提案已落 {REPORT};过目确认后加 --apply 改写数据集")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="不调模型,直接按已确认的提案文件改写数据集")
    asyncio.run(main(ap.parse_args().apply))
