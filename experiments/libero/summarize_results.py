"""Summarize completed LIBERO evaluation results into CSV and JSON reports."""

import argparse
import json
import os
from collections import defaultdict

import pandas as pd


def format_time(seconds: float) -> str:
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds:02d}s"
    if seconds < 3600:
        minutes, rem = divmod(seconds, 60)
        return f"{minutes:02d}m{rem:02d}s"
    hours, rem = divmod(seconds, 3600)
    minutes, rem = divmod(rem, 60)
    return f"{hours:02d}h{minutes:02d}m{rem:02d}s"


def summarize_results(output_dir: str) -> None:
    suite_stats = defaultdict(
        lambda: {
            "total_tasks": 0,
            "total_trials": 0,
            "total_successes": 0,
            "total_time": 0.0,
            "max_time": 0.0,
        }
    )
    task_results = {}

    for suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]:
        suite_dir = os.path.join(output_dir, suite)
        if not os.path.exists(suite_dir):
            continue

        for filename in os.listdir(suite_dir):
            if not filename.startswith("gpu") or not filename.endswith("_results.json"):
                continue

            with open(os.path.join(suite_dir, filename), "r", encoding="utf-8") as f:
                result = json.load(f)

            parts = filename.split("_")
            task_id = int(parts[1].replace("task", ""))
            task_key = f"{suite}_{task_id}"

            stats = suite_stats[suite]
            stats["total_tasks"] += 1
            stats["total_trials"] += result["total_episodes"]
            stats["total_successes"] += result["successes"]
            stats["total_time"] += result["duration"]
            stats["max_time"] = max(stats["max_time"], result["duration"])

            task_results[task_key] = {
                "success_rate": result["successes"] / result["total_episodes"] * 100.0,
                "duration": result["duration"],
                "total_episodes": result["total_episodes"],
                "successes": result["successes"],
                "task_description": result.get("task_description", ""),
            }

    print("\n=== LIBERO Evaluation Results Summary ===")
    total_success_rate = 0.0
    total_time = 0.0
    total_suites = 0
    df_data = {
        "Task Suite": [],
        "Success Rate (%)": [],
        "Average Time (s)": [],
        "Max Time (s)": [],
    }

    for suite, stats in suite_stats.items():
        if stats["total_trials"] <= 0:
            continue
        success_rate = stats["total_successes"] / stats["total_trials"] * 100.0
        avg_time = stats["total_time"] / stats["total_tasks"]
        max_time = stats["max_time"]

        print(
            f"{suite}: {stats['total_successes']}/{stats['total_trials']} "
            f"({success_rate:.2f}%) | tasks={stats['total_tasks']} | avg={format_time(avg_time)}"
        )
        df_data["Task Suite"].append(suite)
        df_data["Success Rate (%)"].append(f"{success_rate:.2f}")
        df_data["Average Time (s)"].append(f"{avg_time:.2f}")
        df_data["Max Time (s)"].append(f"{max_time:.2f}")

        total_success_rate += success_rate
        total_time += stats["total_time"]
        total_suites += 1

    if total_suites > 0:
        avg_success_rate = total_success_rate / total_suites
        avg_task_time = total_time / sum(s["total_tasks"] for s in suite_stats.values())
        max_task_time = max(s["max_time"] for s in suite_stats.values())
        print(f"Overall average success rate: {avg_success_rate:.2f}%")

        df_data["Task Suite"].append("Overall")
        df_data["Success Rate (%)"].append(f"{avg_success_rate:.2f}")
        df_data["Average Time (s)"].append(f"{avg_task_time:.2f}")
        df_data["Max Time (s)"].append(f"{max_task_time:.2f}")

    df = pd.DataFrame(df_data)
    ckpt_path = os.environ.get("CKPT", "")
    title = os.path.basename(ckpt_path) if ckpt_path else "Results"
    df_t = df.set_index("Task Suite").T
    with open(os.path.join(output_dir, "summary.csv"), "w", encoding="utf-8") as f:
        f.write(f"{title}\n")
        df_t.to_csv(f)

    suite_tasks = defaultdict(list)
    for task in task_results:
        suite = "_".join(task.split("_")[:2])
        suite_tasks[suite].append(task)
    for suite in suite_tasks:
        suite_tasks[suite].sort(key=lambda x: int(x.split("_")[-1]))

    task_rows = []
    for suite in sorted(suite_tasks.keys()):
        for task in suite_tasks[suite]:
            res = task_results[task]
            task_rows.append(
                {
                    "Task": task,
                    "Description": res.get("task_description", ""),
                    "Success Rate (%)": f"{res['success_rate']:.2f}",
                }
            )
    pd.DataFrame(task_rows).to_csv(
        os.path.join(output_dir, "task_success_rates.csv"), index=False
    )

    overall_stats = {
        "average_success_rate": total_success_rate / total_suites if total_suites > 0 else 0.0,
        "total_time": total_time,
        "average_task_time": (
            total_time / sum(s["total_tasks"] for s in suite_stats.values()) if suite_stats else 0.0
        ),
    }
    summary_file = os.path.join(output_dir, "summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_id": os.path.basename(output_dir),
                "ckpt": ckpt_path,
                "config": os.environ.get("CONFIG", ""),
                "suite_stats": dict(suite_stats),
                "task_results": task_results,
                "overall": overall_stats,
            },
            f,
            indent=4,
        )
    print(f"Summary saved to: {summary_file}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    summarize_results(args.output_dir)


if __name__ == "__main__":
    main()
