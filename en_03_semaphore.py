"""
========================================================
Lesson 3: asyncio.Semaphore() — Capping Concurrency
========================================================

Python Version Requirements
----------------------------
  Entire file : Python 3.9+  (Semaphore is a classic API, available since 3.4)
  Your env    : Python 3.13.2 ✅ all features available

Key Concepts
------------
1. asyncio.Semaphore(n)
   An async counter that limits how many coroutines can be inside the
   "critical section" at the same time.

   Internal mechanics:
     - Counter starts at n.
     - `async with sem:`  → counter − 1 to enter.
     - Exiting the block  → counter + 1, waking one waiting coroutine.
     - When counter = 0, any new `async with sem:` suspends until a slot frees.

2. Why cap concurrency?
   ┌───────────────────────────────────────────────────────────────┐
   │ Problem                    │ Consequence if uncapped            │
   ├───────────────────────────────────────────────────────────────┤
   │ LLM API rate limit         │ 429 Too Many Requests              │
   │ Cost control               │ 100 simultaneous GPT-4 calls → $   │
   │ Downstream service health  │ Overwhelm a database or microservice│
   │ Memory pressure            │ Holding 100 large responses → OOM  │
   └───────────────────────────────────────────────────────────────┘

3. The canonical pattern  (memorise this template!)

       sem = asyncio.Semaphore(3)

       async def limited_call(prompt):
           async with sem:                    # acquire (counter − 1)
               return await call_llm(prompt)  # actual work
           # release happens automatically on exit (counter + 1)

       results = await asyncio.gather(*[limited_call(p) for p in prompts])

   gather() submits ALL coroutines to the event loop simultaneously.
   Semaphore ensures that at most 3 of them are EXECUTING at once.

Interview talking point:
  "Semaphore is the idiomatic way to impose a concurrency budget in asyncio.
   I wrap every external call with `async with sem:` so I never exceed the
   API's rate limit, regardless of how many items are in the input batch."

LLM Use Case
------------
Process 10 user queries, but the LLM API only allows 3 concurrent requests.
"""

import asyncio
import random
import time
from datetime import datetime


# ─────────────────────────────────────────────────────────────────
# Timestamped logger — lets you SEE which tasks are concurrent
# ─────────────────────────────────────────────────────────────────
def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]   # millisecond precision
    print(f"[{ts}] {msg}")


# ─────────────────────────────────────────────────────────────────
# Simulated LLM call
# ─────────────────────────────────────────────────────────────────
async def call_llm(task_id: int, prompt: str) -> str:
    """Simulates a 1–2 s LLM API call."""
    delay = random.uniform(1.0, 2.0)
    log(f"  Task-{task_id:02d} | 🚀 LLM started   | prompt='{prompt}' | est. {delay:.1f}s")
    await asyncio.sleep(delay)
    log(f"  Task-{task_id:02d} | ✅ LLM responded | took {delay:.1f}s")
    return f"Task-{task_id:02d} response: analysis for '{prompt}'"


# ─────────────────────────────────────────────────────────────────
# Demo 1: Uncapped concurrency — 10 tasks all at once (problem demo)
# ─────────────────────────────────────────────────────────────────
async def unlimited_concurrency_demo():
    """
    All 10 tasks start at the same moment.
    Against a real API this would fire 10 requests simultaneously
    and almost certainly trigger HTTP 429 (Too Many Requests).
    """
    tasks = [(i, f"user-query-{i}") for i in range(1, 11)]

    print("\n═══ Demo 1: Uncapped concurrency (all 10 tasks at once) ═══")
    log(f"Launching {len(tasks)} LLM calls simultaneously...")
    start = time.perf_counter()

    results = await asyncio.gather(*[call_llm(tid, p) for tid, p in tasks])

    elapsed = time.perf_counter() - start
    log(f"All done | {elapsed:.2f}s | {len(results)} results")
    print("↑ Notice: all 10 tasks start almost simultaneously.")
    print("  Against a real API this would trigger 429 rate-limit errors.\n")


# ─────────────────────────────────────────────────────────────────
# Demo 2: Semaphore — at most 3 concurrent tasks
# ─────────────────────────────────────────────────────────────────
MAX_CONCURRENT = 3
sem = asyncio.Semaphore(MAX_CONCURRENT)


async def limited_llm_call(task_id: int, prompt: str) -> str:
    """Wraps call_llm with a Semaphore so at most MAX_CONCURRENT run at once."""
    log(f"  Task-{task_id:02d} | ⏳ waiting for semaphore slot...")

    async with sem:   # ← blocks here if all slots are taken
        log(f"  Task-{task_id:02d} | 🔓 acquired semaphore — starting work")
        result = await call_llm(task_id, prompt)
    # ← releases the slot automatically on exit

    log(f"  Task-{task_id:02d} | 🔒 released semaphore — next task may proceed")
    return result


async def semaphore_demo():
    """
    10 tasks are submitted to gather() at once, but Semaphore ensures
    only MAX_CONCURRENT=3 are executing at any moment.
    Watch the timestamps — you'll see batches of 3 starting together.
    """
    tasks = [(i, f"user-query-{i}") for i in range(1, 11)]

    print(f"\n═══ Demo 2: Semaphore — max {MAX_CONCURRENT} concurrent tasks ═══")
    log(f"Launching {len(tasks)} tasks with concurrency cap = {MAX_CONCURRENT}...")
    start = time.perf_counter()

    # gather() submits all 10 coroutines.
    # Semaphore gates execution so only 3 enter `call_llm` at once.
    results = await asyncio.gather(*[limited_llm_call(tid, p) for tid, p in tasks])

    elapsed = time.perf_counter() - start
    log(f"All done | {elapsed:.2f}s | {len(results)} results")
    print("↑ Notice: tasks arrive in batches of 3 — Semaphore is working.\n")


# ─────────────────────────────────────────────────────────────────
# Demo 3: Factory function pattern  (recommended in production)
# ─────────────────────────────────────────────────────────────────
async def batch_llm_calls(prompts: list[str], max_concurrent: int) -> list[str]:
    """
    Production-grade helper: encapsulates 'Semaphore + gather'.

    Args:
        prompts:        list of prompt strings to process
        max_concurrent: maximum number of simultaneous LLM calls

    Returns:
        list of responses in the same order as prompts

    Why a fresh Semaphore per call?
    → Semaphore state (its counter) is local to this batch.  If you reuse
      a module-level semaphore across multiple concurrent batch_llm_calls()
      invocations, the slots are shared and the cap applies globally —
      which may or may not be what you want.
    """
    sem = asyncio.Semaphore(max_concurrent)

    async def _call(i: int, prompt: str) -> str:
        async with sem:
            return await call_llm(i, prompt)

    return await asyncio.gather(*[_call(i, p) for i, p in enumerate(prompts, 1)])


async def factory_pattern_demo():
    prompts = [f"Analyse Q{i} financial data" for i in range(1, 9)]

    print(f"\n═══ Demo 3: Factory function pattern (recommended) ═══")
    log(f"Batch processing {len(prompts)} prompts with max_concurrent=2")
    start = time.perf_counter()

    results = await batch_llm_calls(prompts, max_concurrent=2)

    elapsed = time.perf_counter() - start
    log(f"Done | {elapsed:.2f}s")
    for r in results[:3]:
        print(f"  - {r}")
    print(f"  ... ({len(results)} total results)")


# ─────────────────────────────────────────────────────────────────
# Demo 4: Semaphore + minimum inter-request interval
# ─────────────────────────────────────────────────────────────────
async def rate_limited_call(
    task_id: int,
    prompt: str,
    sem: asyncio.Semaphore,
    min_interval: float = 0.3,
) -> str:
    """
    Stricter rate control:
      - Semaphore caps concurrent requests.
      - min_interval adds a pause BEFORE releasing the slot,
        ensuring consecutive requests are at least that far apart.

    Note: for production, a token-bucket or leaky-bucket algorithm
    is more accurate, but this pattern is simple and effective for
    interview-level discussions.
    """
    async with sem:
        log(f"  Task-{task_id:02d} | processing (with {min_interval}s gap)")
        result = await call_llm(task_id, prompt)
        await asyncio.sleep(min_interval)   # hold the slot briefly before release
    return result


async def rate_limiting_demo():
    print(f"\n═══ Demo 4: Rate limiting — concurrency=2 + min 0.3s gap ═══")
    tasks = [(i, f"query-{i}") for i in range(1, 7)]
    rate_sem = asyncio.Semaphore(2)

    start = time.perf_counter()
    results = await asyncio.gather(
        *[rate_limited_call(tid, p, rate_sem, min_interval=0.3) for tid, p in tasks]
    )
    elapsed = time.perf_counter() - start
    log(f"Done | {elapsed:.2f}s | {len(results)} results")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 65)
    print("   asyncio.Semaphore() — Concurrency Capping Tutorial")
    print("=" * 65)

    await unlimited_concurrency_demo()
    await semaphore_demo()
    await factory_pattern_demo()
    await rate_limiting_demo()

    print("\n" + "=" * 65)
    print("Summary:")
    print("  sem = asyncio.Semaphore(N)   # allow at most N concurrent tasks")
    print("  async with sem:              # acquire slot (blocks if N is 0)")
    print("      await actual_work()      # protected work")
    print("                               # slot released on exit")
    print()
    print("  Complete production template:")
    print("  async def call(prompt):")
    print("      async with sem:")
    print("          return await llm(prompt)")
    print("  results = await asyncio.gather(*[call(p) for p in prompts])")
    print()
    print("  Next lesson: asyncio.wait_for() for per-task timeout control.")
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(main())
