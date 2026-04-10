"""
========================================================
第 3 课: asyncio.Semaphore() — 控制并发上限
========================================================

Python 版本要求
--------------
  本文件全部内容: Python 3.9+  (Semaphore 是经典 API，很早就有)
  你当前环境:     Python 3.13.2 ✅ 全部可用

核心概念
--------
1. Semaphore（信号量）: 一个计数器，用来限制同时运行的协程数量。
   - asyncio.Semaphore(n) → 同时最多允许 n 个协程在 "临界区" 内运行
   - async with semaphore: 进入时计数器 -1，退出时 +1，计数器为 0 时新协程阻塞等待

2. 为什么需要限制并发？
   ┌──────────────────────────────────────────────────────┐
   │ 问题                │ 不限制并发的后果               │
   ├──────────────────────────────────────────────────────┤
   │ LLM API Rate Limit  │ 429 Too Many Requests         │
   │ 成本控制             │ 同时 100 个 GPT-4 调用 = 贵死  │
   │ 下游服务稳定性        │ 把数据库或下游 API 打垮         │
   │ 内存限制             │ 同时处理太多大响应 → OOM        │
   └──────────────────────────────────────────────────────┘

3. 标准模式（记住这个模板！）:
   sem = asyncio.Semaphore(3)
   
   async def limited_call(prompt):
       async with sem:      # ← 获取信号量（计数器 -1）
           return await call_llm(prompt)  # ← 实际工作
       # ← 退出 with 块，自动释放信号量（计数器 +1）
   
   results = await asyncio.gather(*[limited_call(p) for p in prompts])

LLM 场景
--------
批量处理 10 条用户查询，但 LLM API 每秒最多接受 3 个并发请求。
"""

import asyncio
import random
import time
from datetime import datetime


# ─────────────────────────────────────────────────────────────────
# 辅助函数：带时间戳的日志打印
# ─────────────────────────────────────────────────────────────────
def log(msg: str):
    """打印带时间戳的日志，方便观察并发行为"""
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]  # 精确到毫秒
    print(f"[{ts}] {msg}")


# ─────────────────────────────────────────────────────────────────
# 模拟 LLM 调用
# ─────────────────────────────────────────────────────────────────
async def call_llm(task_id: int, prompt: str) -> str:
    """模拟 LLM 调用，耗时 1~2 秒"""
    delay = random.uniform(1.0, 2.0)
    log(f"  Task-{task_id:02d} | 🚀 开始调用 LLM | prompt='{prompt}' | 预计 {delay:.1f}s")
    await asyncio.sleep(delay)
    log(f"  Task-{task_id:02d} | ✅ LLM 返回结果 | 耗时 {delay:.1f}s")
    return f"Task-{task_id:02d} 的回复：针对「{prompt}」的分析"


# ─────────────────────────────────────────────────────────────────
# 演示 1: 无限制并发（10 个任务同时跑，问题演示）
# ─────────────────────────────────────────────────────────────────
async def unlimited_concurrency_demo():
    """10 个任务同时启动，在真实场景中会触发 API Rate Limit"""
    tasks = [(i, f"用户查询-{i}") for i in range(1, 11)]
    
    print("\n═══ 演示 1: 无限制并发（10 个任务同时跑）═══")
    log(f"同时启动 {len(tasks)} 个 LLM 调用...")
    start = time.perf_counter()
    
    results = await asyncio.gather(*[call_llm(tid, p) for tid, p in tasks])
    
    elapsed = time.perf_counter() - start
    log(f"全部完成 | 耗时 {elapsed:.2f}s | 拿到 {len(results)} 个结果")
    print("↑ 注意：所有 10 个任务几乎同时开始（在真实 API 中会触发 429 错误）\n")


# ─────────────────────────────────────────────────────────────────
# 演示 2: Semaphore 限制最多 3 个并发
# ─────────────────────────────────────────────────────────────────

# 创建信号量，最多允许 3 个协程同时在临界区内
MAX_CONCURRENT = 3
sem = asyncio.Semaphore(MAX_CONCURRENT)


async def limited_llm_call(task_id: int, prompt: str) -> str:
    """用 Semaphore 包裹 LLM 调用，同时运行数不超过 MAX_CONCURRENT"""
    log(f"  Task-{task_id:02d} | ⏳ 等待信号量... (当前可用: 见日志)")
    
    async with sem:  # ← 关键：获取信号量后才能执行
        # 走到这里，说明拿到了信号量（当前并发数 < MAX_CONCURRENT）
        log(f"  Task-{task_id:02d} | 🔓 拿到信号量，开始工作")
        result = await call_llm(task_id, prompt)
    # ← 退出 with，自动释放信号量，让等待的任务有机会进入
    
    log(f"  Task-{task_id:02d} | 🔒 释放信号量，下一个任务可以进入")
    return result


async def semaphore_demo():
    """10 个任务使用 Semaphore，同时最多 3 个在跑"""
    tasks = [(i, f"用户查询-{i}") for i in range(1, 11)]
    
    print(f"\n═══ 演示 2: Semaphore 限制并发数 = {MAX_CONCURRENT} ═══")
    log(f"启动 {len(tasks)} 个任务，同时最多 {MAX_CONCURRENT} 个运行...")
    start = time.perf_counter()
    
    # gather 会把所有协程同时「提交」给事件循环
    # 但 Semaphore 确保同时「执行」的不超过 MAX_CONCURRENT 个
    results = await asyncio.gather(*[limited_llm_call(tid, p) for tid, p in tasks])
    
    elapsed = time.perf_counter() - start
    log(f"全部完成 | 耗时 {elapsed:.2f}s | 拿到 {len(results)} 个结果")
    print("↑ 注意：每批最多 3 个任务同时开始，符合 API Rate Limit\n")


# ─────────────────────────────────────────────────────────────────
# 演示 3: 动态信号量（工厂函数模式，实际开发中更好用）
# ─────────────────────────────────────────────────────────────────
async def batch_llm_calls(prompts: list[str], max_concurrent: int) -> list[str]:
    """
    生产级工厂函数：封装「Semaphore + gather」模式
    
    参数:
        prompts: 要处理的 prompt 列表
        max_concurrent: 最大并发数
    
    返回:
        结果列表，顺序与 prompts 一致
    """
    sem = asyncio.Semaphore(max_concurrent)  # ← 每次调用创建新的信号量
    
    async def _call(i: int, prompt: str) -> str:
        async with sem:
            return await call_llm(i, prompt)
    
    return await asyncio.gather(*[_call(i, p) for i, p in enumerate(prompts, 1)])


async def factory_pattern_demo():
    """使用工厂函数模式，更简洁"""
    print(f"\n═══ 演示 3: 工厂函数模式（推荐写法）═══")
    
    prompts = [f"分析第 {i} 个季度的财务数据" for i in range(1, 9)]
    
    log(f"批量处理 {len(prompts)} 个 prompt，并发上限 = 2")
    start = time.perf_counter()
    
    results = await batch_llm_calls(prompts, max_concurrent=2)
    
    elapsed = time.perf_counter() - start
    log(f"完成 | 耗时 {elapsed:.2f}s")
    for r in results[:3]:
        print(f"  - {r}")
    print(f"  ...(共 {len(results)} 个结果)")


# ─────────────────────────────────────────────────────────────────
# 演示 4: 信号量 + 速率限制（每秒不超过 N 个请求）
# ─────────────────────────────────────────────────────────────────
async def rate_limited_call(
    task_id: int, prompt: str, sem: asyncio.Semaphore, min_interval: float = 0.5
) -> str:
    """
    更严格的速率限制：
    - Semaphore 控制并发数量
    - min_interval 保证每个任务之间至少间隔指定秒数
    
    注意：这是一个简化版，生产中推荐用 token bucket 或 leaky bucket 算法
    """
    async with sem:
        log(f"  Task-{task_id:02d} | 开始（有间隔控制）")
        result = await call_llm(task_id, prompt)
        # 在释放信号量前等待最小间隔（确保下一个任务不会太快开始）
        await asyncio.sleep(min_interval)
    return result


async def rate_limiting_demo():
    """带最小间隔的速率限制"""
    print(f"\n═══ 演示 4: 速率限制（并发=2，请求间隔≥0.3s）═══")
    tasks = [(i, f"查询-{i}") for i in range(1, 7)]
    rate_sem = asyncio.Semaphore(2)
    
    start = time.perf_counter()
    results = await asyncio.gather(
        *[rate_limited_call(tid, p, rate_sem, min_interval=0.3) for tid, p in tasks]
    )
    elapsed = time.perf_counter() - start
    log(f"完成 | 耗时 {elapsed:.2f}s | 共 {len(results)} 个结果")


# ─────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 60)
    print("   asyncio.Semaphore() — 并发限流教程")
    print("=" * 60)
    
    await unlimited_concurrency_demo()
    await semaphore_demo()
    await factory_pattern_demo()
    await rate_limiting_demo()
    
    print("\n" + "=" * 60)
    print("总结:")
    print("  sem = asyncio.Semaphore(N)  # 同时最多 N 个")
    print("  async with sem:             # 进入临界区")
    print("      await actual_work()     # 受保护的工作")
    print()
    print("  生产级模板:")
    print("  async def call(prompt):")
    print("      async with sem:")
    print("          return await llm(prompt)")
    print("  results = await asyncio.gather(*[call(p) for p in prompts])")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
