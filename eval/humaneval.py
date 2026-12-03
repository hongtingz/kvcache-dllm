"""Referee scoring for HumanEval.

This module is READ ONLY per project rules (program.md rule 1).
It provides functional execution and pass@1 scoring for HumanEval code generation.
"""

import contextlib
import io
import multiprocessing
import signal
from typing import Any, Dict, List, Optional


def _unsafe_execute(check_program: str, result_queue: multiprocessing.Queue):
    """Execute code in a restricted/isolated subprocess."""
    try:
        # Create an execution namespace
        namespace: Dict[str, Any] = {}
        # Execute the check program (prompt + completion + test assertion + entry_point check)
        exec(check_program, namespace)
        result_queue.put({"passed": True, "error": None})
    except Exception as e:
        result_queue.put({"passed": False, "error": str(e)})


def check_correctness(
    problem: Dict[str, Any],
    completion: str,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Check functional correctness of code completion on a HumanEval problem."""
    prompt = problem.get("prompt", "")
    test = problem.get("test", "")
    entry_point = problem.get("entry_point", "")

    # Combine prompt, completion, and tests
    check_program = (
        prompt
        + "\n"
        + completion
        + "\n"
        + test
        + f"\ncheck({entry_point})\n"
    )

    result_queue: multiprocessing.Queue = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_unsafe_execute,
        args=(check_program, result_queue),
    )
    process.start()
    process.join(timeout=timeout)

    if process.is_alive():
        process.terminate()
        process.join(timeout=1.0)
        return {
            "task_id": problem.get("task_id", ""),
            "passed": False,
            "error": "timed out",
        }

    if not result_queue.empty():
        res = result_queue.get()
        return {
            "task_id": problem.get("task_id", ""),
            "passed": res["passed"],
            "error": res["error"],
        }

    return {
        "task_id": problem.get("task_id", ""),
        "passed": False,
        "error": "execution failed without result",
    }


def evaluate_humaneval_completions(
    problems: List[Dict[str, Any]],
    completions: List[str],
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Evaluate completions for HumanEval problems and return pass@1 rate."""
    if len(problems) != len(completions):
        raise ValueError(
            f"Length mismatch: {len(problems)} problems vs {len(completions)} completions"
        )

    correct = 0
    results = []
    for prob, comp in zip(problems, completions):
        res = check_correctness(prob, comp, timeout=timeout)
        results.append(res)
        if res["passed"]:
            correct += 1

    total = len(problems)
    pass_at_1 = (correct / total) * 100.0 if total > 0 else 0.0
    return {
        "pass@1": pass_at_1,
        "correct": correct,
        "total": total,
        "details": results,
    }
