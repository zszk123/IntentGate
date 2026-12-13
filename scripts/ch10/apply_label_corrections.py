"""应用人工裁决的标注修正；默认只预览，--apply 才写盘。

只修改标签，不修改样本文本及 train/val/test 划分。每次修改写入复核报告，
并同步原始语料和组合补充语料中同文本、同旧标签的记录。
"""
import argparse
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "ch10"
PROPOSALS = DATA / "reports" / "label_review.jsonl"
REPORT = DATA / "reports" / "label_corrections.jsonl"
SPLITS = ("train", "val", "test")

# 复核后拒绝自动补标的提案；未列出的补标提案默认采纳。
REJECT_ADD = {
    6, 10, 11, 12, 29, 38, 47, 51, 57, 65, 66, 69, 70, 73, 74, 75,
    87, 89, 90, 97, 103, 105, 106, 115, 116, 119, 121, 131, 132, 143,
    144, 146, 147, 157, 158, 159, 161, 166, 168,
    174, 175, 176, 177, 178, 180, 181, 186, 188, 190, 192, 197, 199,
    201, 203, 209, 210, 211, 212, 213, 214, 215, 216, 226, 229, 230,
    232, 234, 236, 238, 239, 240,
}
# 自动删标必须逐项确认，防止复核模型把“字面提及”误删。
ACCEPT_REMOVE = {
    27, 32, 36, 55, 61, 64, 67, 100, 101, 102, 130, 151, 155,
    93, 94, 189, 204, 221, 224,
}
# 部分采纳或同时增删的提案，直接给出人工确定的最终标签。
OVERRIDES = {
    20: ["支付", "优惠活动"],
    53: ["运费", "退换货"],
    71: ["订单修改"],
    107: ["质量问题", "运费"],
    126: ["支付"],
    142: ["退换货", "保修维修"],
    150: ["退换货"],
    163: ["退换货"],
    169: ["订单修改"],
    179: ["保修维修", "退换货"],
    194: ["尺码", "退换货", "运费"],
    222: ["商品信息"],
    225: ["质量问题", "物流", "保修维修"],
    231: ["运费", "退换货"],
}
# 提案未覆盖的测试集错标，按同一口径人工覆盖。
TEXT_OVERRIDES = {
    "猫抓板有瑕疵，我要退货，顺便把发票给我开一下。": ["退换货", "发票"],
    "猫抓板用两天就坏了，当时是活动价买的，能补个新的不？": ["退换货"],
    "这个猫窝开线了，我买的时候用了券，现在换货还能用券吗？": ["退换货", "优惠活动"],
}

DEFECT = re.compile(r"坏|破|裂|开胶|开线|瑕疵|色差|漏|断|发霉|虫|变质|异味|掉毛|歪|划痕|毛刺|散架|起球|不转|合不|晃|松了|塌了|漏气|哈喇味")
# 明确拿质量说事时才允许“毛病 + 退换/维修”同时保留质量问题。
QUALITY_EMPHASIS = re.compile(r"质量问题|质量太差|质量真|质量也|质量能|质量.{0,4}差|破玩意儿|残次品|瑕疵吧|毛病吧")
SAFETY = re.compile(r"虫子|发霉|变质")


def load(path):
    """读取 JSONL，并保留记录顺序。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save(path, rows):
    """统一以换行结尾，避免后续追加产生粘连行。"""
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def revised(labels):
    """命中具体类目后，按标注铁律移除兜底的“其他”。"""
    result = list(dict.fromkeys(labels))
    if len(result) > 1 and "其他" in result:
        result.remove("其他")
    return result


def build_plan(proposals):
    """把提案编号转换为最终标签计划，并检查提案边界。"""
    if len(proposals) != 240:
        raise ValueError(f"提案数量应为 240，实际为 {len(proposals)}")
    plan = {}
    for number, proposal in enumerate(proposals, 1):
        text, old = proposal["text"], proposal["old"]
        if number in OVERRIDES:
            new = OVERRIDES[number]
        elif number in REJECT_ADD:
            new = old
        else:
            new = proposal.get("new", old)
            if number in ACCEPT_REMOVE:
                new = [label for label in new if label not in proposal.get("manual_remove", [])]
        new = revised(new)
        if new != old:
            if text in plan and plan[text][0] != old:
                raise ValueError(f"同文本提案旧标签冲突：{text}")
            plan[text] = (old, new, f"提案 P{number}")
    return plan


def normalize_quality(row):
    """统一毛病缘由句：仅作为退换/维修缘由时，不额外标质量问题。"""
    labels = row["labels"]
    if "质量问题" not in labels or not DEFECT.search(row["text"]):
        return None
    if not {"退换货", "保修维修"}.intersection(labels):
        return None
    if QUALITY_EMPHASIS.search(row["text"]) or SAFETY.search(row["text"]):
        return None
    return [label for label in labels if label != "质量问题"]


def main():
    parser = argparse.ArgumentParser(description="应用 ch10 人工标注裁决")
    parser.add_argument("--apply", action="store_true", help="实际写盘；缺省仅预览")
    args = parser.parse_args()
    proposals = load(PROPOSALS)
    plan = build_plan(proposals)
    datasets = {name: load(DATA / "dataset" / f"{name}.jsonl") for name in SPLITS}
    original_sizes = {name: len(rows) for name, rows in datasets.items()}
    changes = []

    # 先应用逐条提案，再应用提案外的人工覆盖，最后统一质量问题口径。
    for split, rows in datasets.items():
        for row in rows:
            old = row["labels"]
            decision = plan.get(row["text"])
            if decision and old == decision[0]:
                row["labels"] = decision[1]
                changes.append({"split": split, "text": row["text"], "old": old, "new": row["labels"], "reason": decision[2]})
            override = TEXT_OVERRIDES.get(row["text"])
            if override and row["labels"] != override:
                previous = row["labels"]
                row["labels"] = revised(override)
                changes.append({"split": split, "text": row["text"], "old": previous, "new": row["labels"], "reason": "测试集手工覆盖"})
            normalized = normalize_quality(row)
            if normalized is not None and normalized != row["labels"]:
                previous = row["labels"]
                row["labels"] = normalized
                changes.append({"split": split, "text": row["text"], "old": previous, "new": normalized, "reason": "统一质量问题缘由句口径"})

    if original_sizes != {name: len(rows) for name, rows in datasets.items()}:
        raise ValueError("改写前后数据集行数不一致")
    if not args.apply:
        counts = {name: sum(change["split"] == name for change in changes) for name in SPLITS}
        normalized = sum(change["reason"] == "统一质量问题缘由句口径" for change in changes)
        manual = sum(change["reason"] == "测试集手工覆盖" for change in changes)
        print(f"预览：计划 {len(plan)} 条，实际修改 {len(changes)} 条；分布 {counts}")
        print(f"其中质量问题口径统一 {normalized} 条，测试集手工覆盖 {manual} 条；行数 {original_sizes}")
        for change in changes[:10]:
            print("待修改：", json.dumps(change, ensure_ascii=False))
        return

    for name, rows in datasets.items():
        save(DATA / "dataset" / f"{name}.jsonl", rows)

    # 追加复核记录，保留中断续跑或补充裁决的完整审计轨迹。
    history = load(REPORT) if REPORT.exists() else []
    save(REPORT, history + changes)
    # 同一样本可能经历“提案 + 口径统一”多步修改，语料直接同步数据集最终标签。
    changed_texts = {change["text"] for change in history + changes}
    final_by_text = {row["text"]: row["labels"] for rows in datasets.values() for row in rows if row["text"] in changed_texts}
    for path in (DATA / "corpus_labeled.jsonl", ROOT / "scripts" / "ch10" / "supplement_combo.jsonl"):
        relative = path.relative_to(ROOT)
        rows = load(path)
        synced = 0
        for row in rows:
            if row["text"] in final_by_text and row["labels"] != final_by_text[row["text"]]:
                row["labels"] = final_by_text[row["text"]]
                synced += 1
        save(path, rows)
        print(f"同步 {relative}：{synced} 条")
    counts = {name: sum(change["split"] == name for change in changes) for name in SPLITS}
    print(f"已写盘：{counts}，复核记录 {REPORT}；行数保持 {original_sizes}")


if __name__ == "__main__":
    main()
