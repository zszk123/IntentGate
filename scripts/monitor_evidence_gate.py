"""ch09 证据闸每日体检:知识库一涨,那道闸的分数线就会漂,这里每天量一次漂到哪了。

口径与 calibrate_confidence 完全一致(同一套题、同一种检索、同一个打分函数),区别只在目的:
校准回答「这条线该划在哪」,体检回答「现在这条线还守不守得住」。

三个数决定要不要动阈值:
  库外放行率  应拒题里 conf >= 在用阈值的占比。业务红线是 0——放进去一条就可能编出一个假承诺。
  可答误拦率  可答里被拦下的占比。多拦不致命(走兜底进问题池,正好喂飞轮),但太高会把人逼去人工。
  零放行线    所有放行率为 0 的候选线里最低的那条再抬 SAFETY_MARGIN,就是推荐值。

为什么推荐值按「零放行优先」而不是 Youden J:本项目的约束是宁可多拦。
Youden J 找的是两拨分得最开的点,会让 5% 的库外题漏进来;这里要的是漏不进来,误拦拿问题池兜。

判定:
  alert  放行率 > 0,或推荐值与在用值差 >= DRIFT_ALERT → 该重定阈值
  watch  误拦率 > FALSE_BLOCK_WATCH                    → 线相对当前知识库偏高,先看是不是漏了知识
  ok     其余

产物:data/ch09/reports/gate_monitor.json(最新一份,页面只读它)
      data/ch09/reports/gate_monitor.jsonl(每次一行,按天连起来就是漂移趋势)
运行:make monitor-gate(需 Milvus + 已建库 + 重排上游)
"""
import asyncio
import datetime as dt
import json
import pathlib
import sys

from app.config import settings
from app.core import read_notes, retrieval
from app.core.confidence import compute_evidence_confidence

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_OUT_DIR = _ROOT / "data/ch09/reports"
_LATEST = _OUT_DIR / "gate_monitor.json"
_HISTORY = _OUT_DIR / "gate_monitor.jsonl"
_DATASET = _ROOT / "tests/data/eval_ch04.jsonl"

# 与 calibrate_confidence 同一批题:E 跨文档桶不进阈值的题,别在这里另立口径
ANSWERABLE_BUCKETS = ("A_policy", "B_model", "C_colloquial")
ABSENT_BUCKET = "D_absent"
SAFETY_MARGIN = 0.02    # 贴着应拒题最高分划线太脆(60 条样本),往上抬一点
DRIFT_ALERT = 0.05      # 推荐值与在用值差到这么多,就该回填 app/config.py 了
FALSE_BLOCK_WATCH = 0.25   # 误拦超过四分之一:多拦虽不致命,但已经影响体验
TOP_N = 30              # 趋势图最多留最近这么多次体检

_SEM = asyncio.Semaphore(8)


async def _score(sample) -> tuple[str, float]:
    """一题一次检索 + 一次打分。与真实链路的口径差一步:线上先做 query_understanding
    再检索,这里直接用原问题——校准脚本就是这么算的,体检跟着它,两个数才可比。"""
    async with _SEM:
        hits = await retrieval.search_knowledge(sample["query"], strategy="hybrid_rerank")
    return sample["bucket"], compute_evidence_confidence(hits).score


def _quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _dist(xs: list[float]) -> dict:
    return {"n": len(xs), "min": round(min(xs), 3), "p25": round(_quantile(xs, 0.25), 3),
            "p50": round(_quantile(xs, 0.5), 3), "p75": round(_quantile(xs, 0.75), 3),
            "p95": round(_quantile(xs, 0.95), 3), "max": round(max(xs), 3)}


def _rates(t: float, answerable: list[float], absent: list[float]) -> dict:
    passed = sum(1 for c in answerable if c >= t)
    leaked = sum(1 for c in absent if c >= t)
    return {"threshold": round(t, 2),
            "pass_rate": round(passed / len(answerable), 3),
            "false_block_rate": round(1 - passed / len(answerable), 3),
            "leak_rate": round(leaked / len(absent), 3),
            "leaked": leaked, "blocked": len(answerable) - passed}


def _verdict(in_use: dict, recommended: dict, in_use_t: float, rec_t: float) -> dict:
    """判定与建议一次说清:页面上要的是「现在能不能不动」,不是一堆数自己判断。"""
    reasons: list[str] = []
    if in_use["leaked"] > 0:
        reasons.append(f"在用阈值 {in_use_t:.2f} 下库外题放行了 {in_use['leaked']} 条")
    if abs(rec_t - in_use_t) >= DRIFT_ALERT:
        reasons.append(f"零放行线已到 {rec_t:.2f},与在用值差 {abs(rec_t - in_use_t):.2f}")
    if reasons:
        return {"level": "alert", "reasons": reasons,
                "advice": f"回填 app/config.py 的 evidence_confidence_threshold = {rec_t:.2f},"
                          f"再跑一次 make monitor-gate 确认放行率归零"}
    if in_use["false_block_rate"] > FALSE_BLOCK_WATCH:
        return {"level": "watch",
                "reasons": [f"库外一条没漏,但可答误拦 {in_use['blocked']} 条"
                            f"({in_use['false_block_rate']:.0%}),线相对当前知识库偏高"],
                "advice": "先看问题池里被拦的那些是不是知识库漏了;确实是漏知识就补库,"
                          "不是就说明阈值还有下探空间"}
    return {"level": "ok", "reasons": ["库外零放行,误拦在可接受范围"],
            "advice": "维持现状,下次知识库扩容或评估集变化后再看一次"}


async def main() -> int:
    samples = [json.loads(ln) for ln in _DATASET.open(encoding="utf-8") if ln.strip()]
    answerable_pool = [s for s in samples if s["bucket"] in ANSWERABLE_BUCKETS]
    absent_pool = [s for s in samples if s["bucket"] == ABSENT_BUCKET]
    print(f"评估集 {len(samples)} 条,参与体检 {len(answerable_pool)} 可答 + "
          f"{len(absent_pool)} 应拒(与 calibrate_confidence 同口径)")

    results = await asyncio.gather(*(_score(s) for s in answerable_pool + absent_pool))
    answerable = [c for b, c in results if b != ABSENT_BUCKET]
    absent = [c for b, c in results if b == ABSENT_BUCKET]

    in_use_t = float(settings.evidence_confidence_threshold)
    in_use = _rates(in_use_t, answerable, absent)
    # 零放行线:应拒题的最高分往上抬 SAFETY_MARGIN。抬不动(样本极少且分很散)就抬到 0.9
    rec_t = round(min(max(absent) + SAFETY_MARGIN, 0.9), 2)
    recommended = _rates(rec_t, answerable, absent)
    verdict = _verdict(in_use, recommended, in_use_t, rec_t)

    print(f"{'':14s}{'阈值':>6s}{'可答通过率':>11s}{'可答误拦率':>11s}{'库外放行率':>11s}")
    for name, r in (("在用", in_use), ("推荐", recommended)):
        print(f"{name:14s}{r['threshold']:>8.2f}{r['pass_rate']:>12.3f}"
              f"{r['false_block_rate']:>12.3f}{r['leak_rate']:>12.3f}")
    print(f"\n判定:{verdict['level'].upper()} —— {';'.join(verdict['reasons'])}")
    print(f"建议:{verdict['advice']}")

    dist = {"answerable": _dist(answerable), "absent": _dist(absent)}
    note = await read_notes.generate("gate_monitor", {
        "在用阈值": in_use_t,
        "用现在的线": {"可答通过率": in_use["pass_rate"], "可答误拦率": in_use["false_block_rate"],
                    "库外放行率": in_use["leak_rate"], "放行了题": in_use["leaked"]},
        "应拒题最高分": dist["absent"]["max"],
        "推荐阈值": rec_t,
        "用推荐的线": {"可答通过率": recommended["pass_rate"],
                    "可答误栏率": recommended["false_block_rate"],
                    "库外放行率": recommended["leak_rate"]},
        "判定": verdict["level"],
    })

    payload = {
        "ran_at": dt.datetime.now().isoformat(timespec="seconds"),
        "date": dt.date.today().isoformat(),
        "dataset": {"total": len(samples), "answerable": len(answerable), "absent": len(absent)},
        "in_use_threshold": in_use_t,
        "at_in_use": in_use,
        "recommended": recommended,
        "recommended_threshold": rec_t,
        "distribution": dist,
        "verdict": verdict,
        "rules": {"safety_margin": SAFETY_MARGIN, "drift_alert": DRIFT_ALERT,
                  "false_block_watch": FALSE_BLOCK_WATCH},
        "read_notes": {"gate_monitor": note} if note else {},
    }
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    _LATEST.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # 时序只留画图要用的那几列:整份 payload 一天一行会把文件撑成几兆
    row = {"date": payload["date"], "ran_at": payload["ran_at"],
           "in_use_threshold": in_use_t, "leak_rate": in_use["leak_rate"],
           "false_block_rate": in_use["false_block_rate"],
           "recommended_threshold": rec_t, "level": verdict["level"]}
    history = []
    if _HISTORY.exists():
        history = [json.loads(ln) for ln in _HISTORY.read_text(encoding="utf-8").splitlines()
                   if ln.strip()]
    # 同一天跑多次只留最后一次:趋势图按天画,一天两个点会把线画成锯齿
    history = [h for h in history if h.get("date") != row["date"]][-(TOP_N - 1):] + [row]
    _HISTORY.write_text("".join(json.dumps(h, ensure_ascii=False) + "\n" for h in history),
                        encoding="utf-8")
    print(f"\n体检结果已落 {_LATEST.relative_to(_ROOT)} 与 {_HISTORY.relative_to(_ROOT)}")
    if verdict["level"] == "alert":
        print("\n[告警] 阈值该改了,别等线上编出假承诺才发现。")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()) or 0)
