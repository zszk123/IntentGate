"""统一退换、维修、尺码诉求的字面标注口径；--apply 才写盘。"""
import argparse
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "ch10"
REPORT = DATA / "reports" / "action_label_corrections.jsonl"
SPLITS = ("train", "val", "test")
DEFECT = re.compile(r"坏|破|裂|开胶|开线|瑕疵|色差|漏|断|发霉|虫|变质|异味|掉毛|歪|划痕|毛刺|散架|起球|不转|合不|晃|松了|塌了|漏气|哈喇味")
QUALITY_EMPHASIS = re.compile(r"质量问题|质量太差|质量真|质量也|质量能|质量.{0,4}差|破玩意儿|残次品|瑕疵吧|毛病吧")
# 明确询问或抱怨质量时才补标；假设性差评、正面评价和已撤回的问法不补。
QUALITY_ASSERT = re.compile(r"算.{0,3}质量问题|质量问题吧|质量(?:太差|也.{0,3}差|真(?:不咋地|不行|不敢恭维|让人无语|拉胯)|能退|还能)")
QUALITY_RETRACTED = re.compile(r"不纠结|就想找个人聊聊")
SAFETY = re.compile(r"虫子|发霉|变质")
SIZE = re.compile(r"改个码|改码|换个码|(?:改|换)成[A-Za-z]码|码数|买大了|买小了|偏码|尺寸.{0,4}不合适|尺码.{0,4}不合适|门洞太窄|太窄|勒脖子|勒得慌|适合(?:几|多少)斤|(?:能承受|能承重|承重|承受|能装下).{0,10}斤")
INDEPENDENT = re.compile(r"想退|要退|申请退货|打算退货|准备退货|想换|要换|申请换货|打算换货")
DIRECT_RETURN = re.compile(r"退掉|退活吧|能退|可以退|咋退|怎么退|换货|能换|可以换|咋换|怎么换|补个新的|直接换新|退款")
CONDITIONAL = re.compile(r"退货的话|退活的话|如果退货|要是退货|若退货|退货运费|退货邮费|换货的运费|换货邮费|退换货的运费")
REPAIR = re.compile(r"想修(?!改)|要修(?!改)|能修(?!改)|可以修(?!改)|保修|维修|配件")
NO_REPAIR = re.compile(r"不想修|不太想自己修|不打算修")
REPLACEMENT_REPAIR = re.compile(r"换个新的送来|补个新的送来|换个?(头|底座|配件|零件|羽毛)")
REPLACEMENT_CHOICE = re.compile(r"换新.{0,8}还是|还是.{0,8}换新")
NON_RETURN = re.compile(r"退.{0,3}差价|差价.{0,4}能退|退.{0,3}点钱|积分.{0,6}能换|换(个|一下|下)?.{0,2}(电话号码|手机号|电话|地址|邮箱)|换绑|退款.{0,12}运费险|运费险.{0,12}退款")


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def decide(row):
    """根据明确字面诉求返回最终标签，不推测未提及的售后动作。"""
    text = row["text"]
    labels = list(row["labels"])
    non_return = bool(NON_RETURN.search(text))
    independent = bool(INDEPENDENT.search(text)) and not non_return
    conditional = bool(CONDITIONAL.search(text)) and not independent
    replacement_repair = bool(REPLACEMENT_REPAIR.search(text)) and not REPLACEMENT_CHOICE.search(text)
    direct_return = bool(DIRECT_RETURN.search(text)) and not replacement_repair and not non_return
    # 已明确是维修/换配件时，“能换吗”不脑补成整件换货；换新与保修二选一除外。
    if "保修维修" in labels and not independent and not REPLACEMENT_CHOICE.search(text) and "换货" not in text:
        direct_return = False
    if "库存补货" in labels and not re.search(r"退货|换货|退款", text):
        independent = False
        direct_return = False
    # 跨类目场景必须有明确退换货字样，避免把换快递、换支付方式、退差价误判为退换货。
    explicit_goods_action = bool(re.search(r"退货|换货|退掉|退活吧|退款", text))
    if {"价保", "支付", "账号", "物流", "库存补货", "会员积分", "发票"}.intersection(labels) and not explicit_goods_action:
        independent = False
        direct_return = False
    if not DEFECT.search(text) and not {"保修维修", "尺码", "退换货"}.intersection(labels) and not explicit_goods_action:
        direct_return = False
    repair = (bool(REPAIR.search(text)) or replacement_repair) and not NO_REPAIR.search(text)
    size = bool(SIZE.search(text))
    # 未发货订单仅修改尺码时，“可以换成 S 码”不等于整件换货。
    if "订单修改" in labels and size and not independent and not explicit_goods_action:
        direct_return = False

    if conditional and "退换货" in labels and len(labels) > 1:
        labels.remove("退换货")
    if (independent or (direct_return and not conditional)) and "退换货" not in labels:
        labels.append("退换货")
    if REPLACEMENT_CHOICE.search(text):
        if "退换货" not in labels:
            labels.append("退换货")
        repair = True
    if NO_REPAIR.search(text) and "保修维修" in labels:
        labels.remove("保修维修")
    elif repair and "保修维修" not in labels:
        labels.append("保修维修")
    if size and "尺码" not in labels:
        labels.append("尺码")
    if QUALITY_ASSERT.search(text) and not QUALITY_RETRACTED.search(text) and "质量问题" not in labels:
        labels.append("质量问题")
    if "运费" not in labels and re.search(r"运费|邮费|快递费", text):
        labels.append("运费")

    has_action = bool({"退换货", "保修维修"}.intersection(labels))
    if "质量问题" in labels and not QUALITY_EMPHASIS.search(text) and not SAFETY.search(text):
        if (has_action and DEFECT.search(text)) or (size and not DEFECT.search(text)):
            labels.remove("质量问题")
    if len(labels) > 1 and "其他" in labels:
        labels.remove("其他")
    return labels


def main():
    parser = argparse.ArgumentParser(description="统一 ch10 售后动作标注")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    datasets = {name: load(DATA / "dataset" / f"{name}.jsonl") for name in SPLITS}
    sizes = {name: len(rows) for name, rows in datasets.items()}
    changes = []
    for split, rows in datasets.items():
        for row in rows:
            new = decide(row)
            if new != row["labels"]:
                changes.append({"split": split, "text": row["text"], "old": row["labels"], "new": new})
                row["labels"] = new
    counts = {name: sum(item["split"] == name for item in changes) for name in SPLITS}
    print(f"{'写盘' if args.apply else '预览'}：{counts}，行数保持 {sizes}")
    if not args.apply:
        for item in changes:
            if item["split"] == "test":
                print("测试集待修正：", json.dumps(item, ensure_ascii=False))
        return

    for name, rows in datasets.items():
        save(DATA / "dataset" / f"{name}.jsonl", rows)
    history = load(REPORT) if REPORT.exists() else []
    save(REPORT, history + changes)
    changed_texts = {item["text"] for item in changes}
    final = {row["text"]: row["labels"] for rows in datasets.values() for row in rows if row["text"] in changed_texts}
    for path in (DATA / "corpus_labeled.jsonl", ROOT / "scripts" / "ch10" / "supplement_combo.jsonl"):
        rows = load(path)
        synced = 0
        for row in rows:
            if row["text"] in final and row["labels"] != final[row["text"]]:
                row["labels"] = final[row["text"]]
                synced += 1
        save(path, rows)
        print(f"同步 {path.relative_to(ROOT)}：{synced} 条")


if __name__ == "__main__":
    main()
