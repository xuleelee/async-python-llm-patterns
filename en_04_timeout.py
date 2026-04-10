"""
========================================================
Lesson 4: asyncio.wait_for() — Per-Task Timeout Control
========================================================

Python Version Requirements
----------------------------
  wait_for() + TimeoutError          : Python 3.4+  (classic API)
  asyncio.timeout() context manager  : Python 3.11+  (Demo 5)
  Your env                           : Python 3.13.2 ✅ all features available

Key Concepts
------------
1. asyncio.wait_for(coro_or_future, timeout: float)
   Wraps a coroutine and enforces a maximum wall-clock wait time.
   - If the coroutine finishes in time → returns its result normally.
   - If it exceeds the timeout → raises asyncio.TimeoutError AND
     internally cancels the wrapped coroutine (no zombie tasks).

2. Why per-task timeouts matter
   ┌────────────────────────────┬─────────────────────────────────────┐
   │ Scenario                   │ Without a timeout                   │
   ├────────────────────────────┼─────────────────────────────────────┤
   │ LLM call hangs             │ Program waits forever               │
   │ Network blip               │ One slow request drags down a batch │
   │ LLM generating very long   │ Latency spike hurts UX              │
   │   completion               │                                     │
   └────────────────────────────┴─────────────────────────────────────┘

3. TimeoutError vs CancelledError
   - asyncio.TimeoutError   : raised by wait_for() when the deadline passes.
   - asyncio.CancelledError : raised inside a task when task.cancel() is called.
   These are DIFFERENT exceptions — handle them separately.

4. Graceful degradation
   When a timeout fires, don't crash — return a sensible fallback value
   (cached response, "please retry" message, empty result) so the rest
   of the pipeline keeps running.

   Interview phrasing:
     "I always pair wait_for() with a try/except TimeoutError block that
      returns a fallback. This way, a slow LLM response degrades gracefully
      instead of stalling the entire batch."

LLM Use Case
------------
Call LLMs in parallel; if any single call hasn't answered within N seconds,
substitute a default response and continue processing the rest.
"""

import asyncio
import random
import time
from datetime import datetime
from typing import Optional


# ─────────────────────────────────────────────────────────────────
# Timestamped logger
# ─────────────────────────────────────────────────────────────────
def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}")


# ─────────────────────────────────────────────────────────────────
# Simulated LLM call (configurable speed)
# ─────────────────────────────────────────────────────────────────
async def call_llm(task_id: int, prompt: str, slow: bool = False) -> str:
    """
    slow=False → normal latency (0.5 – 2.0 s)
    slow=True  → very slow latency (4.0 – 6.0 s), designed to exceed typical timeouts
    """
    delay = random.uniform(4.0, 6.0) if slow else random.uniform(0.5, 2.0)
    log(f"  Task-{task_id:02d} | 🚀 LLM started | delay={delay:.1f}s | slow={slow}")
    await asyncio.sleep(delay)
    log(f"  Task-{task_id:02d} | ✅ LLM responded")
    return f"[Task-{task_id:02d}] Analysis for '{prompt}' (took {delay:.1f}s)"


# ─────────────────────────────────────────────────────────────────
# Demo 1: Basic timeout usage
# ─────────────────────────────────────────────────────────────────
async def basic_timeout_demo():
    """
    Illustrates the two outcomes of wait_for():
      A. Coroutine completes within the deadline → result returned normally.
      B. Coroutine exceeds the deadline          → TimeoutError raised,
                                                   coroutine cancelled internally.
    """
    print("\n═══ Demo 1: Basic timeout usage ═══")

    # Scenario A: fast call — finishes before 3 s deadline
    log("Scenario A: fast call (should complete within 3 s)")
    try:
        result = await asyncio.wait_for(
            call_llm(1, "Analyse Apple Q3 earnings", slow=False),
            timeout=3.0,
        )
        log(f"A ✅ Success: {result[:55]}...")
    except asyncio.TimeoutError:
        log("A ❌ Timed out (unexpected)")

    print()

    # Scenario B: slow call — exceeds 3 s deadline
    log("Scenario B: slow call (needs 4–6 s but timeout is 3 s)")
    try:
        result = await asyncio.wait_for(
            call_llm(2, "Write a 5 000-word deep dive", slow=True),
            timeout=3.0,
        )
        log(f"B ✅ Success: {result[:55]}...")
    except asyncio.TimeoutError:
        # The internal coroutine is already cancelled here — no zombie task.
        log("B ❌ Timed out! LLM did not respond within 3 s. Call cancelled.")


# ─────────────────────────────────────────────────────────────────
# Demo 2: Graceful degradation — return a fallback on timeout
# ─────────────────────────────────────────────────────────────────
DEFAULT_RESPONSE = "(LLM timed out — default response: no analysis available, please retry)"


async def call_llm_with_timeout(
    task_id: int,
    prompt: str,
    timeout: float = 3.0,
    slow: bool = False,
    fallback: str = DEFAULT_RESPONSE,
) -> tuple[int, str, bool]:
    """
    Production wrapper: returns (task_id, response_or_fallback, timed_out).
    Never raises — the caller always gets a usable tuple.
    """
    try:
        result = await asyncio.wait_for(
            call_llm(task_id, prompt, slow=slow),
            timeout=timeout,
        )
        return (task_id, result, False)
    except asyncio.TimeoutError:
        log(f"  Task-{task_id:02d} | ⏰ timed out ({timeout}s) — using fallback")
        return (task_id, fallback, True)


async def graceful_degradation_demo():
    """
    6 LLM calls in parallel; 2 are deliberately slow (will time out).
    The overall batch still completes cleanly — timed-out tasks produce
    a fallback value, not an exception.
    """
    print("\n═══ Demo 2: Graceful degradation (fallback on timeout) ═══")

    tasks_config = [
        # (task_id, prompt,                      slow?)
        (1, "Analyse Tesla stock trend",          False),  # normal
        (2, "Write a very long analysis report",  True),   # times out
        (3, "Explain quantum entanglement",       False),  # normal
        (4, "Predict 10-year tech outlook",       True),   # times out
        (5, "Summarise meeting notes",            False),  # normal
        (6, "Compare GPT vs Claude",              False),  # normal
    ]

    log(f"Launching {len(tasks_config)} LLM calls | timeout per task = 3 s")
    start = time.perf_counter()

    results = await asyncio.gather(*[
        call_llm_with_timeout(tid, prompt, timeout=3.0, slow=slow)
        for tid, prompt, slow in tasks_config
    ])

    elapsed = time.perf_counter() - start
    print(f"\nAll done in {elapsed:.2f}s (timed-out tasks don't block the batch)")
    success  = sum(1 for _, _, t in results if not t)
    timedout = sum(1 for _, _, t in results if t)
    print(f"  Success: {success}   Timed out (fallback used): {timedout}")
    for tid, result, is_timeout in results:
        status = "⏰ fallback" if is_timeout else "✅ success "
        print(f"  Task-{tid:02d} [{status}]: {result[:65]}...")


# ─────────────────────────────────────────────────────────────────
# Demo 3: Different timeouts per task type
# ─────────────────────────────────────────────────────────────────
async def per_task_timeout_demo():
    """
    Different task types warrant different timeout budgets:
      - One-sentence summary : 2 s  (simple, fast)
      - Deep analysis        : 5 s  (complex, needs more time)
      - Real-time chat reply : 1 s  (user experience – must be snappy)

    This is the REAL value of per-task timeouts: fine-grained SLA control.

    Interview phrasing:
      "I assign a timeout proportional to the expected complexity of each
       LLM task. Streaming summaries get 2 s; deep research tasks get 5 s.
       This way I don't over-wait on simple calls or under-wait on complex ones."
    """
    print("\n═══ Demo 3: Different timeout budgets per task type ═══")

    # (task_id, prompt,                       timeout, slow?)
    tasks_config = [
        (1, "One-line summary",                2.0, False),  # fast, 2 s enough
        (2, "Deep analysis of 50-page report", 5.0, False),  # complex, 5 s
        (3, "Real-time chat response",         1.0, True),   # times out — too slow
        (4, "Code review",                     3.0, False),  # normal
        (5, "Full business plan",              5.0, True),   # times out even at 5 s
    ]

    log("Per-task timeout budgets:")
    start = time.perf_counter()

    results = await asyncio.gather(*[
        call_llm_with_timeout(tid, prompt, timeout=t, slow=slow)
        for tid, prompt, t, slow in tasks_config
    ])

    elapsed = time.perf_counter() - start
    print(f"\nDone in {elapsed:.2f}s")
    for tid, result, is_timeout in results:
        _, prompt, timeout, _ = tasks_config[tid - 1]
        status = f"⏰ timed out ({timeout}s)" if is_timeout else "✅ success"
        print(f"  Task-{tid} [{status}] '{prompt}'")


# ─────────────────────────────────────────────────────────────────
# Demo 4: wait_for + Semaphore combined — production template
# ─────────────────────────────────────────────────────────────────
async def timeout_plus_semaphore_demo():
    """
    Combines both lessons:
      - Semaphore : caps the number of in-flight LLM calls (rate limit)
      - wait_for  : each call has an individual timeout (SLA enforcement)

    This is the pattern I'd describe in a senior engineering interview
    when asked 'how would you design a robust batch LLM pipeline?'
    """
    print("\n═══ Demo 4: wait_for + Semaphore combined (production template) ═══")

    sem     = asyncio.Semaphore(3)   # max 3 concurrent LLM calls
    TIMEOUT = 2.5                    # each call has 2.5 s to respond

    async def robust_llm_call(task_id: int, prompt: str, slow: bool) -> tuple[int, str, bool]:
        async with sem:                            # ← step 1: acquire concurrency slot
            try:
                result = await asyncio.wait_for(  # ← step 2: enforce per-task timeout
                    call_llm(task_id, prompt, slow=slow),
                    timeout=TIMEOUT,
                )
                return (task_id, result, False)
            except asyncio.TimeoutError:
                log(f"  Task-{task_id:02d} | ⏰ timed out at {TIMEOUT}s — fallback")
                return (task_id, DEFAULT_RESPONSE, True)
        # slot released here, allowing next waiting task to proceed

    # 10 tasks; tasks 3, 6, 9 are slow (will time out)
    tasks_config = [
        (i, f"Analyse customer-{i} data", i in {3, 6, 9})
        for i in range(1, 11)
    ]

    log(f"{len(tasks_config)} tasks | concurrency cap=3 | timeout={TIMEOUT}s")
    start = time.perf_counter()

    results = await asyncio.gather(*[
        robust_llm_call(tid, prompt, slow)
        for tid, prompt, slow in tasks_config
    ])

    elapsed = time.perf_counter() - start
    success  = sum(1 for _, _, t in results if not t)
    timedout = sum(1 for _, _, t in results if t)
    log(f"Done | {elapsed:.2f}s | success={success} timed_out={timedout}")


# ─────────────────────────────────────────────────────────────────
# Demo 5: asyncio.timeout() context manager  (Python 3.11+)
# ─────────────────────────────────────────────────────────────────
async def modern_timeout_demo():
    """
    Python 3.11 introduced asyncio.timeout() as a context manager.

    Difference from wait_for():
      - wait_for() wraps a SINGLE coroutine.
      - asyncio.timeout() wraps an ENTIRE block — the deadline applies
        across MULTIPLE awaits within the block.

    Use case: multi-step workflows where the TOTAL time must be bounded,
    regardless of how many individual LLM calls are inside.

    Interview phrasing:
      "I use asyncio.timeout() when I need a total SLA for a multi-step
       workflow — for example, draft generation followed by a revision call.
       wait_for() is better when I need per-call timeout granularity."
    """
    print("\n═══ Demo 5 (Python 3.11+): asyncio.timeout() — block-level deadline ═══")

    import sys
    if sys.version_info < (3, 11):
        print("⚠️  asyncio.timeout() requires Python 3.11+. Skipping.")
        return

    log("Giving the entire 2-step workflow a 3 s total budget")
    try:
        async with asyncio.timeout(3.0):       # ← total deadline for the whole block
            log("  Step 1: generate draft (fast)")
            draft = await call_llm(1, "generate draft", slow=False)
            log("  Step 2: refine draft (slow — will exceed remaining budget)")
            final = await call_llm(2, "refine draft", slow=True)  # ← this will time out
            log(f"  Result: {final[:40]}...")
    except asyncio.TimeoutError:
        log("❌ Entire workflow timed out (total > 3 s across both steps)")
        log("→ Use asyncio.timeout() for total-SLA budgets on multi-step workflows.")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 65)
    print("   asyncio.wait_for() — Per-Task Timeout Tutorial")
    print("=" * 65)

    await basic_timeout_demo()
    await graceful_degradation_demo()
    await per_task_timeout_demo()
    await timeout_plus_semaphore_demo()
    await modern_timeout_demo()

    print("\n" + "=" * 65)
    print("Summary:")
    print("  await asyncio.wait_for(coro, timeout=N)")
    print("    → raises TimeoutError after N seconds")
    print("    → wrapped coroutine is automatically cancelled (no zombies)")
    print()
    print("  async with asyncio.timeout(N):   # Python 3.11+")
    print("    → applies a total deadline to the entire block")
    print()
    print("  Production template (timeout + semaphore + fallback):")
    print("  async with sem:")
    print("      try:")
    print("          return await asyncio.wait_for(llm_call(), timeout=T)")
    print("      except asyncio.TimeoutError:")
    print('          return "fallback response"')
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(main())
