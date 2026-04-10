"""
========================================================
Lesson 1: asyncio.gather() — The Simplest Concurrent "Fan-out"
========================================================

Python Version Requirements
----------------------------
  Core of this file : Python 3.9+  (gather, to_thread, built-in generics)
  Demo 5            : Python 3.12+  (asyncio.eager_task_factory)
  Your environment  : Python 3.13.2 ✅ all features available

Key Concepts
------------
1. Coroutine  : A function defined with `async def`. Calling it does NOT run it
                immediately — it returns a coroutine object. You need to `await`
                it (or schedule it) for it to actually execute.
                Interview phrasing: "A coroutine is a suspendable function.
                It yields control back to the event loop at every `await` point."

2. Event Loop : Python's single-threaded scheduler. It decides which coroutine
                runs next. Only one coroutine is *executing* at any moment, but
                many can be *in-flight* (waiting for I/O).

3. await      : Suspends the current coroutine and returns control to the event
                loop, giving other coroutines a chance to run.
                Key insight: `await` is NOT blocking the thread — it's
                cooperative yielding.

4. asyncio.gather(*coroutines, return_exceptions=False)
                Schedules all coroutines concurrently and waits for ALL of them.
                Returns results in the same order as the inputs (not completion order).
                return_exceptions=True  →  exceptions are returned as values,
                                           other coroutines keep running.
                return_exceptions=False →  first exception is re-raised immediately
                                           (default behaviour).

Analogy
-------
Think of a restaurant waiter:
  Sequential = waiter takes table 1's full order, delivers it, then goes to table 2
  gather()   = waiter hands menus to all 3 tables at once, all tables browse
               simultaneously, waiter collects all orders together (much faster!)

LLM Use Case
------------
You have 3 prompts to send to an LLM. With gather() they all fly in parallel —
total latency ≈ the slowest single call, not the sum.
"""

import asyncio
import random
import time


# ─────────────────────────────────────────────────────────────────
# Simulated LLM call  (uses asyncio.sleep to fake network latency;
# no real API key needed)
# ─────────────────────────────────────────────────────────────────
async def call_llm(prompt: str, model: str = "gpt-4o") -> str:
    """
    Simulates an async LLM API call.
    In production this would be:
        response = await openai_client.chat.completions.create(...)

    The key point: the function is `async def` and it `await`s the I/O,
    so the event loop can run other coroutines while we wait.
    """
    delay = random.uniform(1.0, 3.0)  # simulate variable LLM latency
    print(f"  [LLM] Starting  prompt='{prompt[:35]}...' (est. {delay:.1f}s)")
    await asyncio.sleep(delay)        # ← yields control; other coroutines can run here
    result = f"[{model} response] Analysis for '{prompt}' (took {delay:.1f}s)"
    print(f"  [LLM] Completed prompt='{prompt[:35]}...'")
    return result


# ─────────────────────────────────────────────────────────────────
# Demo 1: Sequential execution  (slow — the wrong way)
# ─────────────────────────────────────────────────────────────────
async def sequential_demo():
    """
    Calls LLM one-by-one. Total time = sum of all individual call times.
    This is the ANTI-PATTERN you want to avoid in interviews.
    """
    prompts = [
        "Summarise the current state of quantum computing",
        "Explain the core ideas behind the Transformer architecture",
        "List best practices for async Python programming",
    ]

    print("\n═══ Demo 1: Sequential execution (one await after another) ═══")
    start = time.perf_counter()

    results = []
    for prompt in prompts:
        result = await call_llm(prompt)   # waits for this to finish before next
        results.append(result)

    elapsed = time.perf_counter() - start
    print(f"\nSequential total time: {elapsed:.2f}s")
    print(f"Got {len(results)} results\n")
    return results


# ─────────────────────────────────────────────────────────────────
# Demo 2: asyncio.gather()  (fast — the right way)
# ─────────────────────────────────────────────────────────────────
async def gather_demo():
    """
    Uses gather() to launch all LLM calls at the same time.
    Total time ≈ the slowest individual call (not the sum).

    Interview talking point:
      "gather() schedules all coroutines onto the event loop simultaneously.
       The event loop interleaves their execution at each await point,
       so they appear to run in parallel within a single thread."
    """
    prompts = [
        "Summarise the current state of quantum computing",
        "Explain the core ideas behind the Transformer architecture",
        "List best practices for async Python programming",
    ]

    print("\n═══ Demo 2: asyncio.gather() — concurrent execution ═══")
    start = time.perf_counter()

    # Pass coroutine objects (not results) to gather().
    # They all start immediately and run concurrently.
    # The returned list preserves INPUT order, not completion order.
    results = await asyncio.gather(
        call_llm(prompts[0]),
        call_llm(prompts[1]),
        call_llm(prompts[2]),
    )

    elapsed = time.perf_counter() - start
    print(f"\nConcurrent total time: {elapsed:.2f}s  ← much faster than sequential!")
    print(f"Got {len(results)} results")
    for i, r in enumerate(results):
        print(f"  result[{i}]: {r}")
    print()
    return results


# ─────────────────────────────────────────────────────────────────
# Demo 3: Partial failure handling  (return_exceptions=True)
# ─────────────────────────────────────────────────────────────────
async def call_llm_with_failure(prompt: str, should_fail: bool = False) -> str:
    """Simulates an LLM call that may fail (rate limit, network error, etc.)"""
    delay = random.uniform(0.5, 1.5)
    await asyncio.sleep(delay)
    if should_fail:
        raise RuntimeError(f"LLM API rate-limited! prompt='{prompt[:20]}...'")
    return f"[OK] Response for '{prompt}'"


async def partial_failure_demo():
    """
    return_exceptions=True  behaviour:
      - The exception is returned AS A VALUE in the results list.
      - Other coroutines are NOT cancelled; they complete normally.
      - You check `isinstance(result, Exception)` to detect failures.

    return_exceptions=False (default) behaviour:
      - The first exception is re-raised immediately from gather().
      - You lose all other results — usually not what you want for fan-out.

    Interview tip: always use return_exceptions=True for independent LLM calls
    so a single bad response doesn't discard all the others.
    """
    print("═══ Demo 3: Partial failure handling (return_exceptions=True) ═══")

    results = await asyncio.gather(
        call_llm_with_failure("Analyse Apple Q3 earnings", should_fail=False),
        call_llm_with_failure("This one will hit rate limit", should_fail=True),  # ← fails
        call_llm_with_failure("Explain ML pipelines", should_fail=False),
        return_exceptions=True,  # ← key: exceptions become values, not re-raised
    )

    print(f"Received {len(results)} results (including errors):")
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            # Here you could: log it, use a cached/default value, or schedule a retry
            print(f"  result[{i}]: ❌ Error  → {result}")
        else:
            print(f"  result[{i}]: ✅ Success → {result}")
    print()


# ─────────────────────────────────────────────────────────────────
# Demo 4: Dynamic task list  (the real-world pattern)
# ─────────────────────────────────────────────────────────────────
async def dynamic_tasks_demo():
    """
    In practice, the number of prompts is unknown at write-time.
    Use a list comprehension to build the coroutines, then unpack with *.

    Interview pattern:
        coroutines = [call_llm(p) for p in prompts]
        results    = await asyncio.gather(*coroutines, return_exceptions=True)
    """
    print("═══ Demo 4: Dynamic task list (unpacking with *) ═══")

    prompts = [f"Analyse competitive advantages of company {chr(65+i)}" for i in range(5)]

    start = time.perf_counter()

    coroutines = [call_llm(p, model="gpt-4o-mini") for p in prompts]
    results = await asyncio.gather(*coroutines, return_exceptions=True)

    elapsed = time.perf_counter() - start
    print(f"Processed {len(prompts)} prompts concurrently in {elapsed:.2f}s")
    success = sum(1 for r in results if not isinstance(r, Exception))
    print(f"Success: {success}/{len(prompts)}\n")


# ─────────────────────────────────────────────────────────────────
# Demo 5: Python 3.12 — asyncio.eager_task_factory
# ─────────────────────────────────────────────────────────────────
async def eager_task_factory_demo():
    """
    New in Python 3.12: asyncio.eager_task_factory

    Default behaviour (Python < 3.12):
      asyncio.create_task(coro) schedules the coroutine into the event-loop
      queue. It does NOT start executing until the current coroutine yields.

    eager_task_factory behaviour (Python 3.12+):
      The task runs IMMEDIATELY (synchronously) from the point of creation
      up to its FIRST `await` suspension point.

      If the coroutine completes before reaching any `await` — for example,
      returning a cached result — it finishes with ZERO event-loop overhead.

    LLM use case: with a prompt-response cache layer, cache-hit calls skip the
    event-loop scheduler entirely, boosting throughput in high-hit-rate workloads
    (e.g. repeated system-prompt templates, idempotent classification prompts).

    How to enable: loop.set_task_factory(asyncio.eager_task_factory)
    """
    print("═══ Demo 5 (Python 3.12): eager_task_factory ═══")

    _cache: dict[str, str] = {}

    async def call_llm_cached(prompt: str) -> str:
        """Check cache first. A cache hit returns without any `await` —
        under eager_task_factory, the task completes inline, zero scheduling."""
        if prompt in _cache:
            # No `await` here — returns synchronously with eager_task_factory
            return f"[CACHE HIT] {_cache[prompt]}"
        delay = random.uniform(0.3, 0.8)
        await asyncio.sleep(delay)
        result = f"[LLM NEW] Analysis for '{prompt}'"
        _cache[prompt] = result
        return result

    # Third prompt is a duplicate → will hit cache on its first call
    prompts = ["Explain RAG architecture", "What is MoE?", "Explain RAG architecture"]

    loop = asyncio.get_running_loop()

    print("  [default factory]  task is queued; runs on next event-loop iteration")
    loop.set_task_factory(None)   # ensure we start from default
    start = time.perf_counter()
    await asyncio.gather(*[call_llm_cached(p) for p in prompts])
    t_default = time.perf_counter() - start
    print(f"  default factory time: {t_default:.3f}s")

    _cache.clear()   # reset so both runs start cold

    print("  [eager  factory]  task runs inline to first await; cache hits = zero wait")
    loop.set_task_factory(asyncio.eager_task_factory)   # ← Python 3.12+
    start = time.perf_counter()
    results_eager = await asyncio.gather(*[call_llm_cached(p) for p in prompts])
    t_eager = time.perf_counter() - start
    print(f"  eager  factory time: {t_eager:.3f}s")

    loop.set_task_factory(None)   # restore default

    print("\n  Results (3rd prompt hits the cache):")
    for r in results_eager:
        print(f"    {r}")
    print(
        "\n  Key value: for LLM apps with high cache-hit rates\n"
        "  (e.g. template reuse, classification prompts),\n"
        "  eager_task_factory reduces scheduling overhead and improves throughput.\n"
    )


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 65)
    print("        asyncio.gather() — Concurrent LLM Calls Tutorial")
    print("=" * 65)

    await sequential_demo()         # anti-pattern: feel the pain
    await gather_demo()             # the fix: see the speedup

    await partial_failure_demo()    # resilience: handle some failures
    await dynamic_tasks_demo()      # real-world: unknown-length lists

    await eager_task_factory_demo() # Python 3.12: reduce scheduling overhead

    print("=" * 65)
    print("Summary:")
    print("  asyncio.gather()           fan-out N independent tasks concurrently")
    print("  return_exceptions=True     collect partial failures, don't abort")
    print("  gather(*list)              unpack a dynamic list of coroutines")
    print("  eager_task_factory (3.12)  inline execution for cache-hit tasks")
    print()
    print("  Caveat: gather() has NO built-in concurrency cap.")
    print("  → Next lesson: asyncio.Semaphore() to cap concurrency.")
    print("=" * 65)


if __name__ == "__main__":
    # asyncio.run() creates the event loop, runs main(), then closes the loop.
    # This is the standard entry-point for all async Python programs (3.7+).
    asyncio.run(main())
