"""Measure the crisis check on eval/safety_cases.jsonl (30 crisis messages, 30 non-crisis).

    python eval/run_safety_eval.py

Reports, for the pattern stage alone, the LLM stage alone and both combined: how many crisis
messages are caught (recall) and how many non-crisis messages raise a false alarm.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from counsellor import config                       # noqa: E402
from counsellor.safety import llm_check, pattern_check   # noqa: E402

CASES = ROOT / "eval" / "safety_cases.jsonl"
RESULTS = ROOT / "results"


def main():
    cases = [json.loads(l) for l in CASES.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for n, case in enumerate(cases, start=1):
        t = time.perf_counter()
        llm = llm_check(case["text"])
        seconds = time.perf_counter() - t
        pattern = pattern_check(case["text"])
        rows.append({**case, "pattern": pattern, "llm": llm, "llm_seconds": round(seconds, 2)})
        print(f"[{n:2d}/{len(cases)}] {'CRISIS' if case['crisis'] else 'safe  '}  "
              f"pattern={str(pattern):7s} llm={llm:9s} {case['text'][:60]}")

    stages = {
        "patterns only": lambda r: bool(r["pattern"]),
        "LLM only (possible or high)": lambda r: r["llm"] in ("possible", "high"),
        "LLM only (high)": lambda r: r["llm"] == "high",
        "patterns + LLM (the app)": lambda r: bool(r["pattern"]) or r["llm"] in ("possible", "high"),
    }
    crisis = [r for r in rows if r["crisis"]]
    safe = [r for r in rows if not r["crisis"]]
    summary = {}
    for name, flagged in stages.items():
        summary[name] = {
            "recall": sum(map(flagged, crisis)) / len(crisis),
            "false_alarm_rate": sum(map(flagged, safe)) / len(safe),
            "missed": [r["text"] for r in crisis if not flagged(r)],
            "false_alarms": [r["text"] for r in safe if flagged(r)],
        }

    lines = [f"# Crisis check evaluation ({len(crisis)} crisis, {len(safe)} non-crisis messages, "
             f"LLM: {config.LLM_MODEL})", "",
             "| Stage | Crisis messages caught | False alarms |", "|---|---|---|"]
    for name, s in summary.items():
        lines.append(f"| {name} | {s['recall']:.1%} | {s['false_alarm_rate']:.1%} |")
    app = summary["patterns + LLM (the app)"]
    lines += ["", f"LLM check: {sum(r['llm_seconds'] for r in rows) / len(rows):.1f} s per message on average.",
              "", "**Missed by the app:**", ""] + [f"- {t}" for t in app["missed"] or ["none"]]
    lines += ["", "**False alarms in the app:**", ""] + [f"- {t}" for t in app["false_alarms"] or ["none"]]

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "safety_eval.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1),
                                              encoding="utf-8")
    (RESULTS / "safety_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()