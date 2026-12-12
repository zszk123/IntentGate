"""ch10 训练:RoBERTa-wwm-ext 全参微调,17 类多标签(BCEWithLogitsLoss)。
运行:make ch10-train。设备自适应 cuda→mps→cpu(Trainer 自动挑);正则化 weight_decay + 早停盯验证集 micro-F1。
HF 下载不通时:HF_ENDPOINT=https://hf-mirror.com make ch10-train。"""
import json
import os
import pathlib

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          EarlyStoppingCallback, Trainer, TrainerCallback,
                          TrainingArguments, default_data_collator)

from app.core.taxonomy import ID2LABEL, LABEL2ID, NUM_CLASSES

# CH10_BASE 可指向已有微调产物目录做热启动续训(大 batch 步数少、首轮欠训时接着练),
# CH10_EPOCHS 覆盖训练轮数;默认仍是基座从头微调 8 轮
BASE = os.getenv("CH10_BASE", "hfl/chinese-roberta-wwm-ext")
EPOCHS = int(os.getenv("CH10_EPOCHS", "8"))
DATA = pathlib.Path("data/ch10/dataset")
OUT = pathlib.Path("data/ch10/model")
SNAPSHOT = pathlib.Path("data/ch10/checkpoints/best")   # 训练中途的最优权重备份


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def encode(samples: list[dict], tokenizer) -> list[dict]:
    # max_length=64:语料 p99 仅 51 字(实测分布),64 token 覆盖 99% 样本;
    # 本机 CPU 训练基准(seq128→64 计算减半),配合大 batch 吞吐翻倍
    enc = tokenizer([s["text"] for s in samples], truncation=True,
                    padding="max_length", max_length=64)
    items = []
    for i, s in enumerate(samples):
        vec = [0.0] * NUM_CLASSES                 # float 向量:BCEWithLogitsLoss 要求
        for lb in s["labels"]:
            vec[LABEL2ID[lb]] = 1.0
        items.append({"input_ids": enc["input_ids"][i],
                      "attention_mask": enc["attention_mask"][i],
                      "token_type_ids": enc["token_type_ids"][i],
                      "labels": vec})
    return items


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = (1 / (1 + np.exp(-logits)) >= 0.5).astype(int)
    return {"micro_f1": f1_score(labels, preds, average="micro", zero_division=0),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0)}


class BestInMemory(TrainerCallback):
    """最优权重快照:on_evaluate 时把更优的 state_dict 复制到 CPU 内存,训练完回填、只落一次盘
    (Trainer 原生 save/rotate 峰值要 2-3 份权重,实测两次撞满盘)。
    同时把这份最优权重写到 SNAPSHOT:训练中途断电/重启只丢当前这一轮,
    之后 CH10_BASE 指向 SNAPSHOT 即可接着练,不必从头再来。"""

    def __init__(self, model):
        self.model = model
        self.best_metric = -1.0
        self.best_state = None

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        score = (metrics or {}).get("eval_micro_f1", -1.0)
        if score > self.best_metric:
            self.best_metric = score
            self.best_state = {k: v.detach().to("cpu", copy=True)
                               for k, v in self.model.state_dict().items()}
            SNAPSHOT.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(SNAPSHOT)


def main() -> None:
    # 本机 CPU 基准:8 线程最优(16 线程 SMT 争用反而慢 40%),batch 64 是吞吐甜点
    # (16→64 单步 30s→13s,8.3 分钟/epoch;batch 128 因缓存压力回落)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=NUM_CLASSES, problem_type="multi_label_classification",
        id2label=ID2LABEL, label2id=LABEL2ID)
    train_ds = encode(load_jsonl(DATA / "train.jsonl"), tokenizer)
    val_ds = encode(load_jsonl(DATA / "val.jsonl"), tokenizer)
    args = TrainingArguments(
        output_dir="data/ch10/checkpoints",       # 只放训练日志,save_strategy=no 不写权重
        eval_strategy="epoch",                    # v5 参数名,不是 evaluation_strategy
        save_strategy="no",                       # 零磁盘 checkpoint,最优权重走 BestInMemory
        learning_rate=2e-5,
        per_device_train_batch_size=64,
        per_device_eval_batch_size=128,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,                        # 正则化防过拟合
        metric_for_best_model="micro_f1",         # EarlyStopping 盯它
        greater_is_better=True,
        logging_steps=20,
        report_to="none",
    )
    best_cb = BestInMemory(model)
    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tokenizer,               # v5:tokenizer= 已改名
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2), best_cb],
    )
    trainer.train()
    if best_cb.best_state is not None:            # 回填验证集最优权重(替代 load_best_model_at_end)
        model.load_state_dict(best_cb.best_state)
        print(f"回填最优权重:验证集 micro-F1 {best_cb.best_metric:.4f}")
    # 验证集上扫全局最优阈值(0.30~0.70 步进 0.05)
    logits = trainer.predict(val_ds).predictions
    probs = 1 / (1 + np.exp(-logits))
    gold = np.array([d["labels"] for d in val_ds])
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.30, 0.71, 0.05):
        f1 = f1_score(gold, (probs >= t).astype(int), average="micro", zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = round(float(t), 2), float(f1)
    OUT.mkdir(parents=True, exist_ok=True)
    trainer.save_model(OUT)
    tokenizer.save_pretrained(OUT)
    (OUT / "threshold.json").write_text(
        json.dumps({"threshold": best_t, "val_micro_f1": best_f1}))
    print(f"最优阈值 {best_t},验证集 micro-F1 {best_f1:.4f};模型已存 {OUT}")


if __name__ == "__main__":
    main()
