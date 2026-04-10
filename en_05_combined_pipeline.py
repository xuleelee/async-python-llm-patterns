"""
========================================================
Lesson 5: asyncio.to_thread() + All Patterns Combined
========================================================

Python Version Requirements
----------------------------
  to_thread()         : Python 3.9+
  TaskGroup           : Python 3.11+
  eager_task_factory  : Python 3.12+  (Demo 3)
  Queue.shutdown()    : Python 3.13+  (Demo 4 — brand-new)
  Your env            : Python 3.13.2 ✅ all features available

Key Concepts
------------
1. asyncio.to_thread(sync_func, *args, **kwargs)
   Runs a BLOCKING synchronous function in a thread-pool worker, returning
   an awaitable so the event loop stays unblocked.

   Why it matters:
   The event loop is single-threaded. If you call time.sleep(5) or any other
   blocking operation directly inside a coroutine, you freeze the ENTIRE
   event loop for 5 seconds — no other coroutines can run.

   to_thread() offloads the blocking call to Python's ThreadPoolExecutor,
   while the event loop continues scheduling other coroutines freely.

   ┌────────────────────────────────────────────────────────────────┐
   │ When to use to_thread()                                        │
   ├────────────────────────────────────────────────────────────────┤
   │ Synchronous HTTP library  (requests.get)                       │
   │ Disk / file I/O           (open, read, write)                  │
   │ Legacy sync SDKs          (boto3, old DB drivers)              │
   │ CPU-light sync helpers    (JSON parsing, regex, string cleanup) │
   │ Sync ORM calls            (SQLAlchemy without async support)   │
   └────────────────────────────────────────────────────────────────┘

   Interview phrasing:
     "to_thread() is my escape hatch for any blocking code I can't rewrite
      as async. I wrap it once and the rest of my async pipeline stays clean."

2. Full pipeline architecture (this file)

   INPUT: 10 user queries
       │
   [to_thread]  load_jobs_from_disk   (sync file I/O)
       │
   [Semaphore + wait_for]  call LLM concurrently, rate-limited + per-task timeout
       │
   [to_thread]  sync_post_process     (sync string cleanup per result)
       │
   [gather]     fan-out of all the above
       │
   [TaskGroup]  save report to disk + send notification   (all-or-nothing)
       │
   OUTPUT: printed summary

3. Python 3.13: asyncio.Queue.shutdown()
   The old pattern to signal "no more items" used a sentinel value (None).
   Python 3.13 adds queue.shutdown(), which raises asyncio.QueueShutDown
   inside any consumer awaiting queue.get(), eliminating the need for sentinels.
"""

import asyncio
import json
import os
import random
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


# ─────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────
def log(msg: str, level: str = "INFO") -> None:
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    icons = {"INFO": "ℹ️ ", "OK": "✅", "ERR": "❌", "WARN": "⚠️ ", "TIMER": "⏱️ "}
    print(f"[{ts}] {icons.get(level, '  ')} {msg}")


# ─────────────────────────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────────────────────────
@dataclass
class QueryJob:
    job_id: int
    query: str
    category: str    # "simple" | "complex"
    priority: int    # 1 = high, 3 = low


@dataclass
class LLMResult:
    job_id: int
    query: str
    response: str
    latency_s: float
    timed_out: bool = False
    error: Optional[str] = None


@dataclass
class PipelineReport:
    total: int = 0
    success: int = 0
    timeout: int = 0
    error: int = 0
    total_latency_s: float = 0.0
    results: list[LLMResult] = field(default_factory=list)

    @property
    def avg_latency(self) -> float:
        return self.total_latency_s / self.success if self.success else 0.0


# ─────────────────────────────────────────────────────────────────
# SYNCHRONOUS helpers  (these BLOCK the thread — must use to_thread)
# ─────────────────────────────────────────────────────────────────
def sync_load_jobs_from_disk(file_path: str) -> list[dict]:
    """
    Reads a JSON job file synchronously (real disk I/O).
    In production: reading CSV/JSON configs, querying SQLite, etc.

    ⚠️  This is a BLOCKING function. Calling it directly inside an async
        function will freeze the event loop. Always wrap with to_thread().
    """
    log(f"[THREAD] Reading file: {file_path}  (sync I/O)")
    time.sleep(0.3)    # simulate disk latency — real blocking sleep
    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)
    log(f"[THREAD] File read complete — {len(data)} records")
    return data


def sync_post_process(raw_response: str, job_id: int) -> str:
    """
    Synchronous post-processing: string cleanup, JSON parsing, format conversion.
    In production: calling a sync normalisation SDK, running regex, etc.
    """
    time.sleep(0.1)    # simulate processing time
    return (
        f"[processed-job{job_id:02d}] "
        f"{raw_response.strip()} | "
        f"post-processed @ {datetime.now().strftime('%H:%M:%S')}"
    )


def sync_save_report(report_data: dict, output_path: str) -> None:
    """Saves the report dict as JSON to disk (sync I/O)."""
    log(f"[THREAD] Saving report → {output_path}")
    time.sleep(0.2)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)
    log(f"[THREAD] Report saved ✓")


def sync_send_notification(message: str) -> None:
    """
    Simulates sending a notification via a synchronous HTTP call
    (e.g. requests.post to Slack/Teams webhook).
    """
    log(f"[THREAD] Sending notification: {message[:55]}...")
    time.sleep(0.15)
    log(f"[THREAD] Notification sent ✓")


# ─────────────────────────────────────────────────────────────────
# Async LLM API call
# ─────────────────────────────────────────────────────────────────
async def call_llm_api(job: QueryJob) -> str:
    """Simulates an async LLM call — complex jobs take longer."""
    delay = (
        random.uniform(1.5, 4.5) if job.category == "complex"
        else random.uniform(0.3, 1.5)
    )
    await asyncio.sleep(delay)
    return (
        f"LLM response for '{job.query}' "
        f"[{'high' if job.priority == 1 else 'normal'}-priority {job.category}] "
        f"latency={delay:.2f}s"
    )


# ─────────────────────────────────────────────────────────────────
# Pipeline Step 1 — load jobs  (to_thread wrapping sync I/O)
# ─────────────────────────────────────────────────────────────────
async def step1_load_jobs(file_path: str) -> list[QueryJob]:
    """
    The RIGHT way to read a file in an async program:
        await asyncio.to_thread(sync_func, args...)

    This offloads the blocking open()/read() to a thread pool,
    freeing the event loop to run other coroutines while we wait.

    The WRONG way (never do this):
        data = json.load(open(file_path))   # blocks the event loop!
    """
    log("Step 1: loading jobs from disk  (to_thread wrapping sync I/O)")
    raw_data = await asyncio.to_thread(sync_load_jobs_from_disk, file_path)
    jobs = [QueryJob(**item) for item in raw_data]
    log(f"Step 1 done: {len(jobs)} jobs loaded")
    return jobs


# ─────────────────────────────────────────────────────────────────
# Pipeline Step 2 — process jobs  (Semaphore + wait_for + to_thread)
# ─────────────────────────────────────────────────────────────────
async def step2_process_jobs(jobs: list[QueryJob]) -> list[LLMResult]:
    """
    The core processing step — combines THREE patterns:

    1. Semaphore:  high-priority jobs share a pool of 3 slots;
                   low-priority jobs share a pool of 2 slots.
                   (Simulates separate queues / tier-based rate limits.)

    2. wait_for:   simple jobs get a 2 s timeout;
                   complex jobs get a 3.5 s timeout.
                   Each job's SLA is enforced independently.

    3. to_thread:  after getting the LLM response, post-processing
                   (string cleanup, format conversion) runs in a thread
                   so it doesn't block the event loop.

    Everything is fanned out with gather() — all jobs run concurrently,
    gated only by their respective Semaphores.
    """
    log(f"Step 2: processing {len(jobs)} jobs concurrently")

    high_sem = asyncio.Semaphore(3)   # VIP queue: 3 concurrent slots
    low_sem  = asyncio.Semaphore(2)   # standard queue: 2 concurrent slots
    TIMEOUTS = {"simple": 2.0, "complex": 3.5}

    async def process_single(job: QueryJob) -> LLMResult:
        sem     = high_sem if job.priority == 1 else low_sem
        timeout = TIMEOUTS.get(job.category, 2.5)

        async with sem:
            log(f"  Job-{job.job_id:02d} | cat={job.category} timeout={timeout}s | started")
            t0 = time.perf_counter()
            try:
                # Step A: call LLM with per-task timeout
                raw = await asyncio.wait_for(call_llm_api(job), timeout=timeout)
                latency = time.perf_counter() - t0

                # Step B: post-process in a thread (blocking sync call)
                processed = await asyncio.to_thread(sync_post_process, raw, job.job_id)

                log(f"  Job-{job.job_id:02d} | ✅ done ({latency:.2f}s)")
                return LLMResult(job.job_id, job.query, processed, latency)

            except asyncio.TimeoutError:
                latency = time.perf_counter() - t0
                log(f"  Job-{job.job_id:02d} | ⏰ timed out ({timeout}s)")
                return LLMResult(
                    job.job_id, job.query,
                    f"[timeout fallback] '{job.query}' did not complete in {timeout}s",
                    latency, timed_out=True,
                )
            except Exception as exc:
                latency = time.perf_counter() - t0
                log(f"  Job-{job.job_id:02d} | ❌ error: {exc}")
                return LLMResult(
                    job.job_id, job.query, "[error fallback]",
                    latency, error=str(exc),
                )

    results = await asyncio.gather(*[process_single(job) for job in jobs])
    log(f"Step 2 done: {len(results)} results")
    return list(results)


# ─────────────────────────────────────────────────────────────────
# Pipeline Step 3 — build summary report  (pure sync, no thread needed)
# ─────────────────────────────────────────────────────────────────
def step3_build_report(results: list[LLMResult]) -> PipelineReport:
    """
    Pure in-memory aggregation — fast CPU operation, no I/O.
    No need for to_thread() here; it won't block the event loop meaningfully.
    """
    report = PipelineReport(total=len(results), results=results)
    for r in results:
        if r.error:
            report.error += 1
        elif r.timed_out:
            report.timeout += 1
        else:
            report.success += 1
            report.total_latency_s += r.latency_s
    return report


# ─────────────────────────────────────────────────────────────────
# Pipeline Step 4 — save report + notify  (TaskGroup of to_thread calls)
# ─────────────────────────────────────────────────────────────────
async def step4_save_and_notify(report: PipelineReport, output_dir: str) -> None:
    """
    Two cleanup actions that belong together:
      - Save detailed report JSON to disk.
      - Send a completion notification via a sync HTTP client.

    Using TaskGroup here enforces all-or-nothing semantics:
    if saving fails, we don't want a misleading "success" notification to go out.

    Both actions are synchronous (disk I/O + HTTP), so each is wrapped in to_thread().
    """
    log("Step 4: concurrently saving report + sending notification  (TaskGroup)")

    report_path = os.path.join(output_dir, "pipeline_report.json")
    report_dict = {
        "summary": {
            "total": report.total,
            "success": report.success,
            "timeout": report.timeout,
            "error": report.error,
            "avg_latency_s": round(report.avg_latency, 3),
        },
        "results": [
            {
                "job_id": r.job_id,
                "query": r.query,
                "response": r.response,
                "latency_s": round(r.latency_s, 3),
                "timed_out": r.timed_out,
                "error": r.error,
            }
            for r in report.results
        ],
    }
    notification = (
        f"Pipeline complete! total={report.total} success={report.success} "
        f"timeout={report.timeout} error={report.error} "
        f"avg_latency={report.avg_latency:.2f}s"
    )

    async with asyncio.TaskGroup() as tg:
        tg.create_task(asyncio.to_thread(sync_save_report, report_dict, report_path))
        tg.create_task(asyncio.to_thread(sync_send_notification, notification))

    log(f"Step 4 done: report at {report_path}")


# ─────────────────────────────────────────────────────────────────
# Test data generator
# ─────────────────────────────────────────────────────────────────
def create_test_data_file(path: str) -> None:
    jobs = [
        {"job_id": 1,  "query": "Summarise GPT-4 vs Claude 3.5 differences",    "category": "simple",  "priority": 1},
        {"job_id": 2,  "query": "Analyse 2025 AI industry investment trends",    "category": "complex", "priority": 1},
        {"job_id": 3,  "query": "What are Python asyncio best practices?",       "category": "simple",  "priority": 2},
        {"job_id": 4,  "query": "Deep-dive into Tesla's autonomous driving",     "category": "complex", "priority": 3},
        {"job_id": 5,  "query": "When to use RAG vs fine-tuning?",               "category": "simple",  "priority": 1},
        {"job_id": 6,  "query": "Design an LLM evaluation framework",            "category": "complex", "priority": 2},
        {"job_id": 7,  "query": "Kubernetes vs Docker Compose trade-offs",       "category": "simple",  "priority": 3},
        {"job_id": 8,  "query": "Compare Bytedance / Tencent / Alibaba AI strategies", "category": "complex", "priority": 1},
        {"job_id": 9,  "query": "Explain Mixture of Experts (MoE) architecture", "category": "simple",  "priority": 2},
        {"job_id": 10, "query": "Generate a full data-warehouse migration plan",  "category": "complex", "priority": 3},
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────────────────────────
# Full pipeline
# ─────────────────────────────────────────────────────────────────
async def run_pipeline(input_file: str, output_dir: str) -> PipelineReport:
    t0 = time.perf_counter()
    log("=" * 55)
    log("         Batch LLM Processing Pipeline — START")
    log("=" * 55)

    jobs    = await step1_load_jobs(input_file)
    log("")
    results = await step2_process_jobs(jobs)
    log("")

    log("Step 3: building summary report  (pure sync aggregation)")
    report = step3_build_report(results)
    log(f"Step 3 done: total={report.total} success={report.success} "
        f"timeout={report.timeout} error={report.error}")
    log("")

    await step4_save_and_notify(report, output_dir)

    elapsed = time.perf_counter() - t0
    log("")
    log("=" * 55)
    log(f"         Pipeline complete!  Total time: {elapsed:.2f}s")
    log("=" * 55)
    return report


# ─────────────────────────────────────────────────────────────────
# Demo 2: to_thread importance — blocking vs non-blocking comparison
# ─────────────────────────────────────────────────────────────────
def sync_heavy_work(n: int) -> str:
    """A blocking operation (simulates requests.get or a large file read)."""
    time.sleep(1.0)
    return f"sync worker {n} finished"


async def blocking_vs_thread_demo():
    """
    Side-by-side comparison showing WHY to_thread() matters.

    The event loop is single-threaded. If a coroutine calls time.sleep()
    directly, the ENTIRE event loop is frozen for that duration.  gather()
    cannot interleave the coroutines because none of them can yield.

    With to_thread(), each blocking call runs in a separate thread; the
    event loop is free to schedule other coroutines while all threads run
    in parallel (limited by the ThreadPoolExecutor size, default=min(32, cpu+4)).
    """
    print("\n═══ Demo 2: blocking vs to_thread() — why it matters ═══")

    # ── Wrong way ──────────────────────────────────────────────────
    log("--- ❌ Wrong: calling blocking code directly in a coroutine ---")
    start = time.perf_counter()

    async def bad_worker(n: int) -> str:
        return sync_heavy_work(n)   # ← blocks the event loop!

    await asyncio.gather(bad_worker(1), bad_worker(2), bad_worker(3))
    elapsed_bad = time.perf_counter() - start
    log(f"Elapsed: {elapsed_bad:.2f}s  ← sequential! (3 × 1s = 3s)  ❌")

    # ── Right way ───────────────────────────────────────────────────
    print()
    log("--- ✅ Correct: wrap with to_thread() ---")
    start = time.perf_counter()

    async def good_worker(n: int) -> str:
        return await asyncio.to_thread(sync_heavy_work, n)  # ← non-blocking!

    await asyncio.gather(good_worker(1), good_worker(2), good_worker(3))
    elapsed_good = time.perf_counter() - start
    log(f"Elapsed: {elapsed_good:.2f}s  ← truly concurrent (≈ 1s)  ✅")
    print(
        "\n  Key insight: to_thread() doesn't make the sync function async —\n"
        "  it runs it in a thread so the event loop can keep working.\n"
    )


# ─────────────────────────────────────────────────────────────────
# Demo 3: Python 3.13 — asyncio.Queue.shutdown()
# ─────────────────────────────────────────────────────────────────
async def queue_shutdown_demo():
    """
    Python 3.13 adds Queue.shutdown(), which cleanly signals consumers
    that no more items will be enqueued.

    OLD pattern (pre-3.13):
        # producer signals stop by pushing a sentinel value
        for _ in range(NUM_WORKERS):
            await queue.put(None)      # one sentinel per worker

        # consumer checks for sentinel
        item = await queue.get()
        if item is None:
            break

    Problems with sentinel approach:
      - You must know the exact number of workers in advance.
      - Easy to send the wrong number of sentinels.
      - Pollutes the queue's type (Queue[Job | None]).

    NEW pattern (Python 3.13+):
        queue.shutdown()               # one call, any number of workers
        # consumers receive QueueShutDown from get() when queue is empty + shut down

    Interview phrasing:
      "In 3.13, when the producer calls queue.shutdown(), any consumer
       currently blocking on queue.get() receives asyncio.QueueShutDown
       and can exit cleanly — no sentinels, no worker-count bookkeeping."
    """
    print("\n═══ Demo 3 (Python 3.13): Queue.shutdown() — producer/consumer ═══")

    NUM_WORKERS = 3
    queue: asyncio.Queue[QueryJob] = asyncio.Queue(maxsize=5)

    async def producer(jobs: list[QueryJob]) -> None:
        log(f"[Producer] Enqueuing {len(jobs)} jobs...")
        for job in jobs:
            await queue.put(job)
            log(f"[Producer] Enqueued Job-{job.job_id:02d}  (queue size: {queue.qsize()})")
        queue.shutdown()   # ← Python 3.13: signals "no more items ever"
        log("[Producer] queue.shutdown() called — consumers will exit when empty")

    all_results: list[LLMResult] = []

    async def worker(worker_id: int) -> None:
        log(f"[Worker-{worker_id}] Started, waiting for jobs...")
        while True:
            try:
                job = await queue.get()   # raises QueueShutDown when done+empty
            except asyncio.QueueShutDown:
                log(f"[Worker-{worker_id}] QueueShutDown received — exiting cleanly")
                break

            log(f"[Worker-{worker_id}] Processing Job-{job.job_id:02d}: {job.query[:30]}...")
            t0 = time.perf_counter()
            try:
                raw = await asyncio.wait_for(call_llm_api(job), timeout=2.5)
                latency = time.perf_counter() - t0
                all_results.append(LLMResult(job.job_id, job.query, raw, latency))
                log(f"[Worker-{worker_id}] Job-{job.job_id:02d} done  ({latency:.2f}s)")
            except asyncio.TimeoutError:
                all_results.append(LLMResult(
                    job.job_id, job.query, "[timeout]", 2.5, timed_out=True
                ))
            finally:
                queue.task_done()

    test_jobs = [
        QueryJob(i, f"user-query-{i}", "simple" if i % 2 else "complex", 1)
        for i in range(1, 9)
    ]

    t0 = time.perf_counter()
    async with asyncio.TaskGroup() as tg:
        tg.create_task(producer(test_jobs))
        for wid in range(1, NUM_WORKERS + 1):
            tg.create_task(worker(wid))
    elapsed = time.perf_counter() - t0

    success = sum(1 for r in all_results if not r.timed_out and not r.error)
    print(f"\n  {len(test_jobs)} jobs processed by {NUM_WORKERS} workers in {elapsed:.2f}s")
    print(f"  Success: {success}/{len(test_jobs)}")
    print(
        "\n  Old way (sentinel):  for _ in range(NUM_WORKERS): await q.put(None)\n"
        "  New way (3.13):      queue.shutdown()   — one line, cleaner semantics\n"
    )


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 65)
    print("   asyncio.to_thread() + All Patterns Combined")
    print("=" * 65)

    # Show WHY to_thread matters
    await blocking_vs_thread_demo()

    # Python 3.13 Queue.shutdown()
    await queue_shutdown_demo()
    print()

    # Full pipeline demo
    with tempfile.TemporaryDirectory() as tmpdir:
        input_file = os.path.join(tmpdir, "jobs.json")
        log("Generating test data file...")
        create_test_data_file(input_file)

        report = await run_pipeline(input_file, tmpdir)

        print("\n" + "=" * 65)
        print("📊  Final Pipeline Report")
        print("=" * 65)
        print(f"  Total jobs:       {report.total}")
        print(f"  ✅ Success:        {report.success}")
        print(f"  ⏰ Timeout (fallback): {report.timeout}")
        print(f"  ❌ Error:          {report.error}")
        print(f"  Avg latency:      {report.avg_latency:.2f}s  (successful jobs)")
        print()
        print("  Per-job results:")
        for r in sorted(report.results, key=lambda x: x.job_id):
            s = "⏰" if r.timed_out else ("❌" if r.error else "✅")
            print(f"    Job-{r.job_id:02d} [{s}] {r.latency_s:.2f}s | {r.response[:58]}...")

    print("\n" + "=" * 65)
    print("All 5 asyncio patterns — interview-ready summary:")
    print()
    print("  1. asyncio.gather()        Fan-out N independent tasks concurrently.")
    print("                             return_exceptions=True for partial failures.")
    print()
    print("  2. asyncio.TaskGroup()     All-or-nothing unit of work.  [3.11+]")
    print("                             One failure → all siblings cancelled.")
    print("                             Use except* for ExceptionGroup.")
    print()
    print("  3. asyncio.Semaphore()     Cap max concurrent tasks.")
    print("                             Prevents API rate-limit / OOM / DB overload.")
    print()
    print("  4. asyncio.wait_for()      Per-task timeout + graceful fallback.")
    print("                             asyncio.timeout() for block-level SLA. [3.11+]")
    print()
    print("  5. asyncio.to_thread()     Wrap blocking sync code.  [3.9+]")
    print("                             Keeps the event loop unblocked.")
    print()
    print("  Bonus:")
    print("  6. eager_task_factory      Inline task execution for cache-hit paths. [3.12+]")
    print("  7. Queue.shutdown()        Clean producer→consumer teardown.          [3.13+]")
    print()
    print("  Production template:")
    print("  sem = asyncio.Semaphore(N)")
    print("  async def call(job):")
    print("      async with sem:")
    print("          try:")
    print("              raw = await asyncio.wait_for(llm_api(job), timeout=T)")
    print("              return await asyncio.to_thread(sync_postprocess, raw)")
    print("          except asyncio.TimeoutError:")
    print('              return "fallback"')
    print("  results = await asyncio.gather(*[call(j) for j in jobs],")
    print("                                return_exceptions=True)")
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(main())
