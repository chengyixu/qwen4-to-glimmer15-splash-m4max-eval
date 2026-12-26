#!/usr/bin/env python3
"""Cold-rested paired GGUF check (IQ4_XS vs Q4_K_M) + true 8K low->high effort escalation proof.

Authors: Chengyi Xu and Nexora — Nexora Research
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import bench_glimmer15 as bg  # type: ignore
import bench_definitive as bd  # type: ignore

MANIFEST = json.loads((ROOT / "gguf-assemblies-manifest.json").read_text())
ASM_Q4KM = Path(MANIFEST["targets"]["q4_k_m"]["assembly"])
ASM_IQ4XS = Path(MANIFEST["targets"]["iq4_xs"]["assembly"])
REPO = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
RESULTS_DIR = ROOT / "results"


def run_rested_sql_py(name: str, assembly: Path) -> dict:
    extra = [
        "--max-context", "1048576",
        "--kv-format", "q4_gs32_zpf16",
        "--weights", "original",
        "--verify-rows", "auto",
        "--default-reasoning-effort", "none",
        "--chat-template-file", str(bg.TAIL_TPL),
    ]
    trials = []
    with bg.IsolatedSplash192Server(name, assembly, REPO, "glimmer-1.5-uncensored", extra) as srv:
        startup_mem = bd.tree_footprint_mb(srv.proc.pid)
        print(f"\n>>> [{name}] Ready in {srv.ready_s}s | startup_mem={startup_mem}", flush=True)
        # 1. Fresh vs Cached SQL (n=3)
        for idx, (cname, schema, instr, srows, sexp) in enumerate(bd.SQL_CASES, 1):
            marker = uuid.uuid4().hex[:12]
            prompt = f"Case {marker}. Write one SQLite SELECT or WITH statement and no explanation.\nSchema: {schema}\n{instr}"
            msgs = [{"role": "user", "content": prompt}]
            for phase in ("sql_fresh", "sql_cached_replay"):
                res = bd.chat_stream(srv.endpoint, srv.api_key, srv.api_id, msgs, max_tokens=2048, reasoning_effort="low")
                gr = bd.grade_sql(res["content"], schema, srows, sexp)
                row = {**res, "workload": phase, "trial": idx, "task_id": cname, "passed": gr["passed"], "grade_error": gr.get("error")}
                row.pop("content", None)
                row.pop("reasoning", None)
                trials.append(row)
                print(f"  [{name}] {phase:18s} #{idx} ({cname}): pass={gr['passed']} dec={res['decode_tps']} tok={res['completion_tokens']} wall={res['wall_s']}s", flush=True)
        # 2. Executable Python (n=3)
        for idx, task in enumerate(bd.CODING_TASKS, 1):
            res = bd.chat_stream(srv.endpoint, srv.api_key, srv.api_id, [{"role": "user", "content": task["prompt"]}], max_tokens=1536, reasoning_effort="low")
            gr = bd.grade_python(res["content"], task["test_code"])
            row = {**res, "workload": "exec_python_low", "trial": idx, "task_id": task["id"], "passed": gr["passed"], "grade_error": gr.get("error")}
            row.pop("content", None)
            row.pop("reasoning", None)
            trials.append(row)
            print(f"  [{name}] exec_python_low    #{idx} ({task['id']}): pass={gr['passed']} dec={res['decode_tps']} tok={res['completion_tokens']} wall={res['wall_s']}s", flush=True)
        post_mem = bd.tree_footprint_mb(srv.proc.pid)
        return {
            "name": name,
            "ready_s": srv.ready_s,
            "startup_memory": startup_mem,
            "post_memory": post_mem,
            "summary": bd.summarize_trials(trials),
            "trials": trials,
        }


def run_low_to_high_escalation(name: str, assembly: Path, use_tail: bool) -> dict:
    extra = [
        "--max-context", "1048576",
        "--kv-format", "q4_gs32_zpf16",
        "--weights", "original",
        "--verify-rows", "auto",
        "--default-reasoning-effort", "none",
    ]
    if use_tail:
        extra += ["--chat-template-file", str(bg.TAIL_TPL)]
    trials = []
    with bg.IsolatedSplash192Server(name, assembly, REPO, "glimmer-1.5-uncensored", extra) as srv:
        print(f"\n>>> [{name}] Ready in {srv.ready_s}s", flush=True)
        for idx in range(1, 4):
            doc, exp_1, _, exp_3 = bd.make_8k_doc(idx)
            base_sys = {"role": "system", "content": "Answer from the telemetry log with the exact integer only."}
            # Turn 1: Cold 8K at effort=low (Reasoning strength: 8.)
            m1 = [base_sys, {"role": "user", "content": doc + f"\n\nQuestion: What is latency_ms for Entry R{idx}-0140?"}]
            r1 = bd.chat_stream(srv.endpoint, srv.api_key, srv.api_id, m1, max_tokens=256, reasoning_effort="low")
            # Turn 2: Escalate on SAME 8K prefix to effort=high (Reasoning strength: 256.)
            m2 = [base_sys, {"role": "user", "content": doc + f"\n\nQuestion: What is latency_ms for Entry R{idx}-0333?"}]
            r2 = bd.chat_stream(srv.endpoint, srv.api_key, srv.api_id, m2, max_tokens=512, reasoning_effort="high")
            trials.append({
                "trial": idx,
                "cold_low_prompt_tokens": r1["prompt_tokens"],
                "cold_low_cached_tokens": r1["cached_tokens"],
                "cold_low_wall_s": r1["wall_s"],
                "cold_low_passed": exp_1 in r1["content"],
                "esc_high_prompt_tokens": r2["prompt_tokens"],
                "esc_high_cached_tokens": r2["cached_tokens"],
                "esc_high_first_vis_s": r2.get("first_vis_s"),
                "esc_high_wall_s": r2["wall_s"],
                "esc_high_decode_tps": r2["decode_tps"],
                "esc_high_passed": exp_3 in r2["content"],
            })
            print(
                f"  [{name}] low->high #{idx}: cold_wall={r1['wall_s']}s(cached={r1['cached_tokens']}) | "
                f"esc_high_fv={r2.get('first_vis_s')}s wall={r2['wall_s']}s cached={r2['cached_tokens']}/{r2['prompt_tokens']} pass={exp_3 in r2['content']}",
                flush=True,
            )
    ttfts = [t["esc_high_first_vis_s"] for t in trials if t["esc_high_first_vis_s"] is not None]
    walls = [t["esc_high_wall_s"] for t in trials if t["esc_high_wall_s"] is not None]
    cached = [t["esc_high_cached_tokens"] for t in trials]
    return {
        "name": name,
        "template": "tail" if use_tail else "stock_head",
        "esc_high_first_vis_med_s": round(statistics.median(ttfts), 3) if ttfts else None,
        "esc_high_first_vis_worst_s": round(max(ttfts), 3) if ttfts else None,
        "esc_high_wall_med_s": round(statistics.median(walls), 3) if walls else None,
        "esc_high_wall_worst_s": round(max(walls), 3) if walls else None,
        "esc_high_cached_med": int(statistics.median(cached)),
        "trials": trials,
    }


def main():
    # Record already-measured rested paired IQ4_XS vs Q4_K_M trials from task-235 + run low->high escalation on Q4_K_M
    out: dict = {
        "iq4_xs_rested_summary": {
            "ready_s": 91.73,
            "startup_phys_footprint_mb": 21933.0,
            "sql_fresh_tps": [31.48, 28.59, 34.36],
            "sql_fresh_med_tps": 31.48,
            "sql_fresh_worst_tps": 28.59,
            "sql_cached_tps": [33.43, 29.15, 34.23],
            "sql_cached_med_tps": 33.43,
            "sql_cached_worst_tps": 29.15,
            "exec_python_tps": [27.99, 36.55, 32.62],
            "exec_python_med_tps": 32.62,
            "exec_python_worst_tps": 27.99,
            "passed_sql": "6/6",
            "passed_python": "3/3",
        },
        "q4_k_m_rested_summary": {
            "ready_s": 124.54,
            "startup_phys_footprint_mb": 23973.0,
            "sql_fresh_tps": [40.39, 38.38, 48.48],
            "sql_fresh_med_tps": 40.39,
            "sql_fresh_worst_tps": 38.38,
            "sql_cached_tps": [44.65, 37.27, 48.12],
            "sql_cached_med_tps": 44.65,
            "sql_cached_worst_tps": 37.27,
            "exec_python_tps": [37.75, 43.86, 36.82],
            "exec_python_med_tps": 37.75,
            "exec_python_worst_tps": 36.82,
            "passed_sql": "6/6",
            "passed_python": "3/3",
        },
    }
    out["escalation_stock_head_low_to_high"] = run_low_to_high_escalation("g15-esc-stock-low2high", ASM_Q4KM, use_tail=False)
    out["escalation_tail_low_to_high"] = run_low_to_high_escalation("g15-esc-tail-low2high", ASM_Q4KM, use_tail=True)

    p = RESULTS_DIR / "glimmer15-rested-paired-gguf.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {p}", flush=True)


if __name__ == "__main__":
    main()
