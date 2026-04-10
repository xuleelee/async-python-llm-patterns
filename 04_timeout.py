"""
========================================================
第 4 课: asyncio.wait_for() — 单任务超时控制
========================================================

Python 版本要求
--------------
  wait_for() + TimeoutError:  Python 3.4+  (经典 API)
  asyncio.timeout() 上下文管理器: Python 3.11+  (演示 5)
  你当前环境:     Python 3.13.2 ✅ 全部可用

核心概念
--------
1. asyncio.wait_for(coro, timeout=N)
   - 给协程加一个「最长等待时间」
   - 超时后抛出 asyncio.TimeoutError
   - 内部会取消那个协程（防止僵尸任务继续消耗资源）

2. 为什么需要超时？
   ┌──────────────────────────────────────────────────────┐
   │ 场景                   │ 不设超时的后果               │
   ├──────────────────────────────────────────────────────┤
   │ LLM 响应卡住            │ 整个程序永远等待              │
   │ 网络抖动                │ 单请求拖慢整批任务            │
   │ LLM 生成超长内容         │ 延迟影响用户体验              │
   └──────────────────────────────────────────────────────┘

3. 超时 vs 取消的区别
   - wait_for timeout → asyncio.TimeoutError（可以 try/except 捕获）
   - task.cancel()    → asyncio.CancelledError（不同的异常类型）

4. 优雅降级 (Graceful Degradation):
   超时时不是直接崩溃，而是返回默认值/缓存/简短回复，保证整体流程继续

LLM 场景
--------
调用 LLM 时，如果 5 秒内没有响应，就用默认回复代替，不影响其他任务。
"""

import asyncio
import random
import time
from datetime import datetime
from typing import Optional


# ─────────────────────────────────────────────────────────────────
# 辅助工具
# ─────────────────────────────────────────────────────────────────
def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}")


# ─────────────────────────────────────────────────────────────────
# 模拟 LLM 调用（可配置是否超慢）
# ─────────────────────────────────────────────────────────────────
async def call_llm(task_id: int, prompt: str, slow: bool = False) -> str:
    """
    模拟 LLM API 调用
    slow=True 时，延迟会超过通常的超时阈值（模拟 LLM 挂起）
    """
    if slow:
        delay = random.uniform(4.0, 6.0)  # 超慢，会超时
    else:
        delay = random.uniform(0.5, 2.0)  # 正常速度
    
    log(f"  Task-{task_id:02d} | 🚀 LLM 开始处理 | 延迟 {delay:.1f}s | slow={slow}")
    await asyncio.sleep(delay)
    log(f"  Task-{task_id:02d} | ✅ LLM 返回结果")
    return f"[Task-{task_id:02d} 回复] 针对「{prompt}」的分析（耗时 {delay:.1f}s）"


# ─────────────────────────────────────────────────────────────────
# 演示 1: 基本超时用法
# ─────────────────────────────────────────────────────────────────
async def basic_timeout_demo():
    """最简单的超时：等 3 秒，超时了就抛异常"""
    print("\n═══ 演示 1: 基本超时用法 ═══")
    
    # 场景 A: 正常完成（不超时）
    log("场景 A: 快速调用（应该在 3s 内完成）")
    try:
        result = await asyncio.wait_for(
            call_llm(1, "分析苹果公司Q3财报", slow=False),
            timeout=3.0,
        )
        log(f"A ✅ 成功: {result[:50]}...")
    except asyncio.TimeoutError:
        log("A ❌ 超时！（不应该发生）")
    
    print()
    
    # 场景 B: 超时（LLM 太慢）
    log("场景 B: 慢速调用（LLM 需要 4-6s，但我们只等 3s）")
    try:
        result = await asyncio.wait_for(
            call_llm(2, "写一篇 5000 字的深度分析", slow=True),
            timeout=3.0,
        )
        log(f"B ✅ 成功: {result[:50]}...")
    except asyncio.TimeoutError:
        # 超时后，内部协程已被自动取消，不会继续消耗资源
        log("B ❌ 超时！3 秒内 LLM 未响应，已自动取消该调用")


# ─────────────────────────────────────────────────────────────────
# 演示 2: 超时 + 优雅降级（返回默认值）
# ─────────────────────────────────────────────────────────────────
DEFAULT_RESPONSE = "（LLM 响应超时，使用默认回复：暂无分析，请稍后重试）"


async def call_llm_with_timeout(
    task_id: int,
    prompt: str,
    timeout: float = 3.0,
    slow: bool = False,
    fallback: str = DEFAULT_RESPONSE,
) -> tuple[int, str, bool]:
    """
    带超时和降级的 LLM 调用
    
    返回: (task_id, result_or_fallback, is_timeout)
    """
    try:
        result = await asyncio.wait_for(
            call_llm(task_id, prompt, slow=slow),
            timeout=timeout,
        )
        return (task_id, result, False)
    except asyncio.TimeoutError:
        log(f"  Task-{task_id:02d} | ⏰ 超时 ({timeout}s)，使用降级回复")
        return (task_id, fallback, True)


async def graceful_degradation_demo():
    """6 个 LLM 调用，其中 2 个故意超时，演示优雅降级"""
    print("\n═══ 演示 2: 优雅降级（超时返回默认值）═══")
    
    tasks_config = [
        (1, "分析特斯拉股价趋势", False),    # 正常
        (2, "写一篇超长分析报告", True),     # 超时
        (3, "解释量子纠缠", False),          # 正常
        (4, "预测未来 10 年科技", True),     # 超时
        (5, "总结会议纪要", False),          # 正常
        (6, "比较 GPT vs Claude", False),  # 正常
    ]
    
    log(f"启动 {len(tasks_config)} 个 LLM 调用，超时阈值 = 3s")
    start = time.perf_counter()
    
    results = await asyncio.gather(*[
        call_llm_with_timeout(tid, prompt, timeout=3.0, slow=slow)
        for tid, prompt, slow in tasks_config
    ])
    
    elapsed = time.perf_counter() - start
    print(f"\n全部处理完毕，耗时 {elapsed:.2f}s（即使有超时，整体流程不中断）")
    
    success_count = sum(1 for _, _, is_timeout in results if not is_timeout)
    timeout_count = sum(1 for _, _, is_timeout in results if is_timeout)
    
    print(f"成功: {success_count}  超时降级: {timeout_count}")
    for tid, result, is_timeout in results:
        status = "⏰ 降级" if is_timeout else "✅ 成功"
        print(f"  Task-{tid:02d} [{status}]: {result[:60]}...")


# ─────────────────────────────────────────────────────────────────
# 演示 3: 不同任务不同超时（per-task timeout 的真正价值）
# ─────────────────────────────────────────────────────────────────
async def per_task_timeout_demo():
    """
    不同类型的 LLM 任务应该有不同的超时阈值：
    - 简单摘要：2 秒
    - 深度分析：5 秒（给更多时间）
    - 实时对话：1 秒（用户体验优先）
    """
    print("\n═══ 演示 3: 不同任务，不同超时阈值 ═══")
    
    # (task_id, prompt, timeout, slow)
    tasks_config = [
        (1, "一句话总结", 2.0, False),            # 快，2s 够
        (2, "深度分析 50 页报告", 5.0, False),    # 复杂，给 5s
        (3, "实时对话响应", 1.0, True),            # 超时（慢速，1s 不够）
        (4, "代码审查", 3.0, False),              # 正常
        (5, "生成完整商业计划书", 5.0, True),     # 超时（慢速，5s 也不够）
    ]
    
    log("不同任务使用不同超时阈值:")
    start = time.perf_counter()
    
    results = await asyncio.gather(*[
        call_llm_with_timeout(tid, prompt, timeout=t, slow=slow)
        for tid, prompt, t, slow in tasks_config
    ])
    
    elapsed = time.perf_counter() - start
    print(f"\n完成，耗时 {elapsed:.2f}s")
    for tid, result, is_timeout in results:
        _, prompt, timeout, _ = tasks_config[tid - 1]
        status = f"⏰ 超时({timeout}s)" if is_timeout else "✅ 成功"
        print(f"  Task-{tid} [{status}] 「{prompt}」")


# ─────────────────────────────────────────────────────────────────
# 演示 4: 超时 + Semaphore（组合模式）
# ─────────────────────────────────────────────────────────────────
async def timeout_plus_semaphore_demo():
    """
    生产级组合：
    - Semaphore 控制并发数（不超过 API 限制）
    - wait_for 控制单次超时（不被慢请求拖死）
    """
    print("\n═══ 演示 4: 超时 + Semaphore 组合（生产级模板）═══")
    
    sem = asyncio.Semaphore(3)  # 最多 3 个并发
    TIMEOUT = 2.5               # 每个任务最多等 2.5 秒
    
    async def robust_llm_call(task_id: int, prompt: str, slow: bool) -> tuple[int, str, bool]:
        async with sem:  # ← 先等信号量（限流）
            try:
                result = await asyncio.wait_for(  # ← 再等结果（超时）
                    call_llm(task_id, prompt, slow=slow),
                    timeout=TIMEOUT,
                )
                return (task_id, result, False)
            except asyncio.TimeoutError:
                log(f"  Task-{task_id:02d} | ⏰ 超时 {TIMEOUT}s，降级")
                return (task_id, DEFAULT_RESPONSE, True)
    
    # 10 个任务，3 个慢（会超时），并发限制 3
    tasks_config = [
        (i, f"分析第 {i} 个客户的数据", i in {3, 6, 9})  # 3, 6, 9 号故意超时
        for i in range(1, 11)
    ]
    
    log(f"{len(tasks_config)} 个任务 | 并发上限=3 | 超时={TIMEOUT}s")
    start = time.perf_counter()
    
    results = await asyncio.gather(*[
        robust_llm_call(tid, prompt, slow)
        for tid, prompt, slow in tasks_config
    ])
    
    elapsed = time.perf_counter() - start
    success = sum(1 for _, _, t in results if not t)
    timeout = sum(1 for _, _, t in results if t)
    log(f"完成 | 耗时 {elapsed:.2f}s | 成功={success} 超时={timeout}")


# ─────────────────────────────────────────────────────────────────
# 演示 5: asyncio.timeout() 上下文管理器（Python 3.11+，更现代的写法）
# ─────────────────────────────────────────────────────────────────
async def modern_timeout_demo():
    """
    Python 3.11+ 引入了 asyncio.timeout()，
    可以在 with 块内跨多个 await 设置总超时
    """
    print("\n═══ 演示 5: asyncio.timeout() — 现代写法 (Python 3.11+) ═══")
    
    import sys
    if sys.version_info < (3, 11):
        print("⚠️  asyncio.timeout() 需要 Python 3.11+，跳过此演示")
        return
    
    log("用 asyncio.timeout() 给整个代码块设置总超时")
    
    try:
        async with asyncio.timeout(3.0):  # ← 整个 with 块最多 3 秒
            log("  开始第 1 步：调用 LLM 获取草稿")
            draft = await call_llm(1, "写草稿", slow=False)
            log("  开始第 2 步：调用 LLM 优化草稿（这步比较慢）")
            final = await call_llm(2, "优化草稿", slow=True)  # ← 这里会超时
            log(f"  结果: {final[:30]}...")
    except asyncio.TimeoutError:
        log("❌ 整个操作超时（两步加起来超过 3s）")
        log("→ asyncio.timeout() 适合给「多步骤工作流」设置总时限")


# ─────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 65)
    print("   asyncio.wait_for() — 单任务超时控制教程")
    print("=" * 65)
    
    await basic_timeout_demo()
    await graceful_degradation_demo()
    await per_task_timeout_demo()
    await timeout_plus_semaphore_demo()
    await modern_timeout_demo()
    
    print("\n" + "=" * 65)
    print("总结:")
    print("  await asyncio.wait_for(coro, timeout=N)")
    print("  → 超时抛 asyncio.TimeoutError")
    print("  → 超时后协程被自动取消（无僵尸任务）")
    print()
    print("  生产级模板（超时 + 信号量 + 降级）:")
    print("  async with sem:")
    print("      try:")
    print("          return await asyncio.wait_for(llm_call(), 5.0)")
    print("      except asyncio.TimeoutError:")
    print('          return "default fallback"')
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(main())
