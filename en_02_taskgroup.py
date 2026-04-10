"""
========================================================
Lesson 2: asyncio.TaskGroup() — Structured Concurrency
========================================================

Python Version Requirements
----------------------------
  Entire file : Python 3.11+  (TaskGroup + except* syntax)
  Your env    : Python 3.13.2 ✅ all features available

Key Concepts
------------
1. asyncio.TaskGroup  (Python 3.11+)
   A context manager that owns a group of related tasks.

       async with asyncio.TaskGroup() as tg:
           task_a = tg.create_task(coro_a())
           task_b = tg.create_task(coro_b())
       # ← all tasks are guaranteed to be done here

   Critical behaviour: if ANY task raises an unhandled exception,
   ALL remaining tasks in the group are CANCELLED immediately.
   The group then raises an ExceptionGroup containing every error.

2. gather() vs TaskGroup — when to use which
   ┌───────────────────────┬──────────────────────────────────────────┐
   │ asyncio.gather()      │ asyncio.TaskGroup()                      │
   ├───────────────────────┼──────────────────────────────────────────┤
   │ One failure → others  │ One failure → ALL others cancelled        │
   │ keep running          │                                          │
   │ (use return_exc..)    │                                          │
   │ Good for: independent │ Good for: one logical unit of work;      │
   │ tasks, partial OK     │ all-or-nothing semantics                 │
   │ Results via return    │ Results via task.result()                │
   └───────────────────────┴──────────────────────────────────────────┘

3. ExceptionGroup + except*  (Python 3.11+)
   When multiple tasks fail, TaskGroup bundles the exceptions into an
   ExceptionGroup.  Use `except* ExcType` to handle them by type:

       except* ValueError as eg:
           for exc in eg.exceptions:   # list of all ValueError instances
               print(exc)

   Interview tip: "TaskGroup enforces structured concurrency — no task
   outlives the block that created it, which prevents resource leaks."

Analogy
-------
  gather()   = several independent couriers each deliver their own parcel;
               one getting lost doesn't stop the others.
  TaskGroup  = a deployment pipeline — if the frontend build fails, you cancel
               the backend rollout too; you cannot ship half a release.

LLM Use Case
------------
Generating multiple SECTIONS of the same report concurrently.
If any section fails, the whole report is invalid — abort everything,
don't waste more LLM tokens on the remaining sections.
"""

import asyncio
import random
import time
from dataclasses import dataclass


# ─────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────
@dataclass
class AnalysisReport:
    topic: str
    summary: str = ""
    deep_analysis: str = ""
    conclusion: str = ""
    risks: str = ""

    def is_complete(self) -> bool:
        return all([self.summary, self.deep_analysis, self.conclusion, self.risks])


# ─────────────────────────────────────────────────────────────────
# Simulated LLM section generators
# ─────────────────────────────────────────────────────────────────
async def generate_summary(topic: str, should_fail: bool = False) -> str:
    delay = random.uniform(0.5, 1.2)
    print(f"  [Summary]       starting... (est. {delay:.1f}s)")
    await asyncio.sleep(delay)
    if should_fail:
        raise ValueError(f"Summary failed: LLM returned empty response (topic={topic})")
    result = f"[Summary] {topic} is one of the hottest research areas with high strategic value."
    print(f"  [Summary]       ✅ done")
    return result


async def generate_deep_analysis(topic: str, should_fail: bool = False) -> str:
    delay = random.uniform(1.0, 2.0)
    print(f"  [Deep Analysis] starting... (est. {delay:.1f}s)")
    await asyncio.sleep(delay)
    if should_fail:
        raise ConnectionError(f"Deep analysis failed: API connection timed out (topic={topic})")
    result = f"[Deep Analysis] Analysing {topic} across technology, market, and competition: tech maturity 85%, market growth 40% YoY."
    print(f"  [Deep Analysis] ✅ done")
    return result


async def generate_conclusion(topic: str) -> str:
    delay = random.uniform(0.3, 0.8)
    print(f"  [Conclusion]    starting... (est. {delay:.1f}s)")
    await asyncio.sleep(delay)
    result = f"[Conclusion] Recommend increasing investment in {topic} and prioritising core IP."
    print(f"  [Conclusion]    ✅ done")
    return result


async def generate_risks(topic: str) -> str:
    delay = random.uniform(0.4, 1.0)
    print(f"  [Risk Assess.]  starting... (est. {delay:.1f}s)")
    await asyncio.sleep(delay)
    result = f"[Risks] {topic} faces regulatory uncertainty and talent shortage as primary risks."
    print(f"  [Risk Assess.]  ✅ done")
    return result


# ─────────────────────────────────────────────────────────────────
# Demo 1: TaskGroup — happy path (all tasks succeed)
# ─────────────────────────────────────────────────────────────────
async def taskgroup_success_demo():
    """
    All four sections are generated concurrently.
    After the `async with` block, every task is guaranteed complete.
    Retrieve results with task.result() — no exception means success.
    """
    topic = "Generative AI in Financial Services"
    print(f"\n═══ Demo 1: TaskGroup — happy path ═══")
    print(f"Generating full analysis report for '{topic}'...\n")

    report = AnalysisReport(topic=topic)
    start = time.perf_counter()

    async with asyncio.TaskGroup() as tg:
        # create_task() schedules the coroutine immediately (no await needed here).
        # Execution of all four tasks is interleaved by the event loop.
        task_summary  = tg.create_task(generate_summary(topic))
        task_analysis = tg.create_task(generate_deep_analysis(topic))
        task_concl    = tg.create_task(generate_conclusion(topic))
        task_risks    = tg.create_task(generate_risks(topic))
    # ← we only reach this line when ALL four tasks have finished (or raised)

    # All tasks succeeded — retrieve results
    report.summary       = task_summary.result()
    report.deep_analysis = task_analysis.result()
    report.conclusion    = task_concl.result()
    report.risks         = task_risks.result()

    elapsed = time.perf_counter() - start
    print(f"\nReport complete! Time: {elapsed:.2f}s (concurrent, NOT summed)")
    print(f"Report complete: {'✅' if report.is_complete() else '❌'}")
    print(f"  {report.summary}")
    print(f"  {report.deep_analysis}")
    print(f"  {report.conclusion}")
    print(f"  {report.risks}")


# ─────────────────────────────────────────────────────────────────
# Demo 2: TaskGroup — one task fails → cascade cancellation
# ─────────────────────────────────────────────────────────────────
async def taskgroup_failure_demo():
    """
    The summary generator will deliberately raise ValueError.

    What TaskGroup does:
      1. Detects the exception as the task exits.
      2. Cancels ALL other in-progress tasks in the group.
      3. Waits for their CancelledErrors to propagate.
      4. Raises an ExceptionGroup containing every captured error.

    This is desirable: we never produce a half-finished report.
    The caller gets a clear, structured exception to handle.

    Interview phrasing:
      "TaskGroup gives you structured concurrency — the lifetime of every
       child task is bounded by the `async with` block. One failure triggers
       a deterministic cleanup of all siblings."
    """
    topic = "Commercialisation of Quantum Computing"
    print(f"\n═══ Demo 2: TaskGroup — failure triggers cascade cancellation ═══")
    print(f"Generating report for '{topic}'. Summary will deliberately fail...\n")

    start = time.perf_counter()

    try:
        async with asyncio.TaskGroup() as tg:
            task_summary  = tg.create_task(generate_summary(topic, should_fail=True))  # ← fails
            task_analysis = tg.create_task(generate_deep_analysis(topic))
            task_concl    = tg.create_task(generate_conclusion(topic))
            task_risks    = tg.create_task(generate_risks(topic))
        # ← TaskGroup.__aexit__ cancels siblings, then raises ExceptionGroup

    except* ValueError as eg:
        # `except*` is Python 3.11+ syntax.
        # It matches the ExceptionGroup and filters by exception type.
        # eg.exceptions is a list of all ValueError instances caught.
        elapsed = time.perf_counter() - start
        print(f"\n❌ Report generation failed! ({elapsed:.2f}s elapsed)")
        print(f"Caught {len(eg.exceptions)} ValueError(s):")
        for exc in eg.exceptions:
            print(f"  - {exc}")
        print("→ Entire report discarded. No partial/corrupt report produced.")
        print("  (This is exactly the all-or-nothing guarantee TaskGroup provides.)")

    except* ConnectionError as eg:
        elapsed = time.perf_counter() - start
        print(f"\n❌ Network failure! ({elapsed:.2f}s elapsed)")
        for exc in eg.exceptions:
            print(f"  - {exc}")


# ─────────────────────────────────────────────────────────────────
# Demo 3: gather() with partial failure — for comparison
# ─────────────────────────────────────────────────────────────────
async def gather_vs_taskgroup_demo():
    """
    With gather(return_exceptions=True), failing tasks return their
    exception as a value; other tasks complete normally.

    Use this when tasks are INDEPENDENT and partial success is acceptable.
    Use TaskGroup when tasks belong to ONE unit of work (all-or-nothing).
    """
    topic = "Blockchain Technology"
    print(f"\n═══ Demo 3: gather() comparison — partial failure, others continue ═══")
    print(f"Using gather() for '{topic}'. Summary will fail again...\n")

    start = time.perf_counter()
    results = await asyncio.gather(
        generate_summary(topic, should_fail=True),
        generate_deep_analysis(topic),
        generate_conclusion(topic),
        generate_risks(topic),
        return_exceptions=True,
    )
    elapsed = time.perf_counter() - start

    print(f"\nElapsed: {elapsed:.2f}s")
    labels = ["Summary", "Deep Analysis", "Conclusion", "Risk Assessment"]
    for label, result in zip(labels, results):
        if isinstance(result, Exception):
            print(f"  [{label}]: ❌ {result}")
        else:
            print(f"  [{label}]: ✅ {result[:50]}...")
    print("→ gather() allows partial success — suitable for independent tasks.")


# ─────────────────────────────────────────────────────────────────
# Demo 4: Batch processing multiple entities with one TaskGroup
# ─────────────────────────────────────────────────────────────────
async def add_company_tasks(company: str, tg: asyncio.TaskGroup) -> None:
    """Adds two section tasks per company into the shared TaskGroup."""
    tg.create_task(generate_summary(company))
    tg.create_task(generate_risks(company))


async def batch_taskgroup_demo():
    """
    One TaskGroup can own tasks for multiple companies.
    All (companies × sections) tasks run concurrently.
    If any single task fails, all tasks across all companies are cancelled.
    """
    companies = ["Tesla", "OpenAI", "Anthropic"]
    print(f"\n═══ Demo 4: Batch concurrent generation (multiple companies) ═══")
    print(f"Generating Summary + Risk Assessment for {companies} simultaneously\n")

    start = time.perf_counter()
    async with asyncio.TaskGroup() as tg:
        for company in companies:
            await add_company_tasks(company, tg)

    elapsed = time.perf_counter() - start
    print(f"\n{len(companies)} companies × 2 sections = {len(companies)*2} LLM calls")
    print(f"Concurrent total time: {elapsed:.2f}s")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 65)
    print("     asyncio.TaskGroup() — Structured Concurrency Tutorial")
    print("     Requires Python 3.11+")
    print("=" * 65)

    await taskgroup_success_demo()
    await taskgroup_failure_demo()
    await gather_vs_taskgroup_demo()
    await batch_taskgroup_demo()

    print("\n" + "=" * 65)
    print("Summary:")
    print("  TaskGroup  →  all-or-nothing; one failure cancels all siblings")
    print("  gather()   →  independent tasks; partial success allowed")
    print("  except*    →  Python 3.11+ syntax to handle ExceptionGroup by type")
    print()
    print("  Interview phrasing for TaskGroup:")
    print("  'TaskGroup provides structured concurrency: every child task's")
    print("   lifetime is bounded by the with-block. A failure in any task")
    print("   triggers deterministic cancellation of all siblings, preventing")
    print("   resource leaks and half-finished state.'")
    print("=" * 65)


if __name__ == "__main__":
    import sys
    if sys.version_info < (3, 11):
        print(f"⚠️  TaskGroup requires Python 3.11+. You have {sys.version}")
    asyncio.run(main())
