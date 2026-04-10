"""
========================================================
第 1 课: asyncio.gather() — 最简单的并发「扇出」
========================================================

Python 版本要求
--------------
  本文件核心部分: Python 3.9+  (gather, to_thread, built-in generics)
  演示 5 结尾:    Python 3.12+  (asyncio.eager_task_factory  ← 新增)
  你当前环境:     Python 3.13.2 ✅ 全部可用

核心概念
--------
1. 协程 (coroutine)  : 用 async def 定义的函数，调用后不会立即执行，
                       而是返回一个"协程对象"，需要被 await 才会真正运行。
2. 事件循环 (event loop): Python 的"调度员"，决定哪个协程现在运行。
3. await              : 暂停当前协程，把控制权还给事件循环，让其他协程有机会运行。
4. asyncio.gather()   : 同时启动多个协程，等所有协程都完成后再继续。
                        return_exceptions=True → 某个协程报错，不影响其他协程。

比喻
----
想象你在一家咖啡厅：
  - 顺序执行 = 服务员先帮第1桌点完单，再帮第2桌，再帮第3桌（很慢）
  - asyncio.gather() = 服务员同时给3桌发菜单，3桌同时看，都看完再来收单（快！）

LLM 场景
--------
你有3个 prompt，需要并发发给 LLM，不能一个个等。
"""

import asyncio
import random
import time


# ─────────────────────────────────────────────────────────────────
# 模拟 LLM 调用（用 asyncio.sleep 模拟网络延迟，无需真实 API Key）
# ─────────────────────────────────────────────────────────────────
async def call_llm(prompt: str, model: str = "gpt-4o") -> str:
    """
    模拟异步调用 LLM API。
    真实情况下，这里会是:
        response = await openai_client.chat.completions.create(...)
    """
    # 模拟 LLM 响应延迟（1~3 秒随机）
    delay = random.uniform(1.0, 3.0)
    print(f"  [LLM] 开始处理 prompt='{prompt[:30]}...' (预计 {delay:.1f}s)")
    await asyncio.sleep(delay)  # ← await 在这里暂停，让其他协程有机会跑
    result = f"[{model} 回复] 针对「{prompt}」的分析结果（耗时 {delay:.1f}s）"
    print(f"  [LLM] 完成 prompt='{prompt[:30]}...'")
    return result


# ─────────────────────────────────────────────────────────────────
# 演示 1: 顺序执行（慢，错误示范）
# ─────────────────────────────────────────────────────────────────
async def sequential_demo():
    """一个接一个调用 LLM，总时间 = 所有调用时间之和"""
    prompts = [
        "请总结量子计算的发展现状",
        "请解释 Transformer 架构的核心思想",
        "请列出 Python 异步编程的最佳实践",
    ]
    
    print("\n═══ 演示 1: 顺序执行（await 一个等一个）═══")
    start = time.perf_counter()
    
    results = []
    for prompt in prompts:
        result = await call_llm(prompt)  # 等这个完成，再发下一个
        results.append(result)
    
    elapsed = time.perf_counter() - start
    print(f"\n顺序执行总耗时: {elapsed:.2f}s")
    print(f"拿到 {len(results)} 个结果\n")
    return results


# ─────────────────────────────────────────────────────────────────
# 演示 2: asyncio.gather() 并发执行（快，推荐）
# ─────────────────────────────────────────────────────────────────
async def gather_demo():
    """用 gather 同时启动所有 LLM 调用，总时间 ≈ 最慢那一个"""
    prompts = [
        "请总结量子计算的发展现状",
        "请解释 Transformer 架构的核心思想",
        "请列出 Python 异步编程的最佳实践",
    ]
    
    print("\n═══ 演示 2: asyncio.gather() 并发执行 ═══")
    start = time.perf_counter()
    
    # gather 的用法：把所有协程对象传进去，它们会「同时」开始执行
    # 返回值是一个列表，顺序和传入的协程顺序一致（不是谁先完成谁先出现）
    results = await asyncio.gather(
        call_llm(prompts[0]),
        call_llm(prompts[1]),
        call_llm(prompts[2]),
    )
    
    elapsed = time.perf_counter() - start
    print(f"\n并发执行总耗时: {elapsed:.2f}s  ← 比顺序快很多！")
    print(f"拿到 {len(results)} 个结果")
    for i, r in enumerate(results):
        print(f"  结果[{i}]: {r}")
    print()
    return results


# ─────────────────────────────────────────────────────────────────
# 演示 3: 部分失败处理（return_exceptions=True）
# ─────────────────────────────────────────────────────────────────
async def call_llm_with_failure(prompt: str, should_fail: bool = False) -> str:
    """模拟某些 LLM 调用会失败（比如 rate limit，网络超时）"""
    delay = random.uniform(0.5, 1.5)
    await asyncio.sleep(delay)
    if should_fail:
        raise RuntimeError(f"LLM API 限速！prompt='{prompt[:20]}...'")
    return f"[成功] 针对「{prompt}」的回复"


async def partial_failure_demo():
    """
    return_exceptions=True 的作用:
      - False（默认）: 任何一个协程报错，gather 立即抛出异常，其他结果丢失
      - True         : 把异常当作普通返回值收集，不影响其他协程
    """
    print("═══ 演示 3: 部分失败处理（return_exceptions=True）═══")
    
    # 第 2 个调用会故意报错
    results = await asyncio.gather(
        call_llm_with_failure("分析苹果公司财报", should_fail=False),
        call_llm_with_failure("这个会触发限速", should_fail=True),   # ← 会报错
        call_llm_with_failure("解释机器学习流水线", should_fail=False),
        return_exceptions=True,  # ← 关键参数：把异常当正常值返回
    )
    
    print(f"共收到 {len(results)} 个结果（包含错误）:")
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            # 这里可以记录错误、使用默认值、或重试
            print(f"  结果[{i}]: ❌ 错误 → {result}")
        else:
            print(f"  结果[{i}]: ✅ 成功 → {result}")
    print()


# ─────────────────────────────────────────────────────────────────
# 演示 4: 用列表推导式动态构建任务（实际工作中更常见）
# ─────────────────────────────────────────────────────────────────
async def dynamic_tasks_demo():
    """实际工作中，prompts 通常来自数据库或文件，数量不固定"""
    print("═══ 演示 4: 动态任务列表（*号解包技巧）═══")
    
    # 假设从外部读取了 5 个 prompt
    prompts = [f"分析公司 {chr(65+i)} 的竞争优势" for i in range(5)]
    
    start = time.perf_counter()
    
    # 方法 A: 用 * 解包列表
    coroutines = [call_llm(p, model="gpt-4o-mini") for p in prompts]
    results = await asyncio.gather(*coroutines, return_exceptions=True)
    
    elapsed = time.perf_counter() - start
    print(f"并发处理 {len(prompts)} 个 prompt，耗时 {elapsed:.2f}s")
    success = sum(1 for r in results if not isinstance(r, Exception))
    print(f"成功: {success}/{len(prompts)}\n")


# ─────────────────────────────────────────────────────────────────
# 演示 5: Python 3.12 新特性 — asyncio.eager_task_factory
# ─────────────────────────────────────────────────────────────────
async def eager_task_factory_demo():
    """
    Python 3.12 引入了 asyncio.eager_task_factory。

    背景：默认情况下，asyncio.create_task(coro) 不会立即执行协程，
    而是把它「排进事件循环队列」，等下一次循环才开始跑。

    eager_task_factory 的改变：
    - task 创建后「立即同步执行」，直到第一个 await 挂起点
    - 如果任务在第一个 await 之前就完成（例如命中缓存，直接 return），
      则完全跳过事件循环调度，零开销！
    - LLM 场景：有缓存层时，命中缓存的 prompt 无需等待事件循环调度

    开启方式：在 main() 里设置 loop.set_task_factory(asyncio.eager_task_factory)
    """
    print("═══ 演示 5 (Python 3.12): eager_task_factory ═══")

    # 模拟一个有缓存的 LLM 客户端
    _cache: dict[str, str] = {}

    async def call_llm_cached(prompt: str) -> str:
        """先查缓存，命中则立即返回（不进入事件循环等待）"""
        if prompt in _cache:
            # ← 注意：没有 await，直接 return！
            # eager_task_factory 下，这个 task 会在创建时就地完成，零调度开销
            return f"[缓存命中] {_cache[prompt]}"
        # 未命中缓存 → 真实 LLM 调用
        delay = random.uniform(0.3, 0.8)
        await asyncio.sleep(delay)
        result = f"[LLM 新回复] 针对「{prompt}」的分析"
        _cache[prompt] = result
        return result

    # ── 预热缓存（第一轮：所有请求都真实调用）──
    prompts = ["解释 RAG 架构", "什么是 MoE 模型", "解释 RAG 架构"]  # 第3个会命中缓存

    loop = asyncio.get_running_loop()

    print("  [默认 factory]  创建 task 后，先进事件循环队列，再执行")
    # 默认行为（对比用）
    loop.set_task_factory(None)  # 恢复默认
    start = time.perf_counter()
    results_default = await asyncio.gather(*[call_llm_cached(p) for p in prompts])
    t_default = time.perf_counter() - start
    print(f"  默认耗时: {t_default:.3f}s")

    # 清空缓存，重新测试
    _cache.clear()

    print("  [eager factory]  task 创建时立即执行到第一个 await（缓存命中=零等待）")
    loop.set_task_factory(asyncio.eager_task_factory)  # ← Python 3.12+
    start = time.perf_counter()
    results_eager = await asyncio.gather(*[call_llm_cached(p) for p in prompts])
    t_eager = time.perf_counter() - start
    print(f"  eager 耗时: {t_eager:.3f}s")

    # 恢复默认
    loop.set_task_factory(None)

    print(f"\n  结果对比（第 3 个 prompt 命中缓存）:")
    for r in results_eager:
        print(f"    {r}")
    print(
        "\n  核心价值: 对于高缓存命中率的 LLM 应用（如 prompt 模板复用），\n"
        "  eager_task_factory 可减少事件循环调度开销，提升吞吐量。\n"
    )


# ─────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 60)
    print("        asyncio.gather() — 并发 LLM 调用教程")
    print("=" * 60)

    # 演示 1 vs 演示 2，感受速度差异
    await sequential_demo()
    await gather_demo()

    # 演示错误处理
    await partial_failure_demo()

    # 演示动态任务
    await dynamic_tasks_demo()

    # 演示 Python 3.12 新特性
    await eager_task_factory_demo()

    print("=" * 60)
    print("总结:")
    print("  asyncio.gather()          独立任务的并发扇出")
    print("  return_exceptions=True    允许部分失败，其余任务继续")
    print("  eager_task_factory(3.12)  高缓存命中率场景减少调度开销")
    print("  注意: gather 不限制并发数，下一课 Semaphore 来解决")
    print("=" * 60)


# Python 程序入口
if __name__ == "__main__":
    # asyncio.run() 是启动异步程序的标准方式（Python 3.7+）
    # 它会创建事件循环，运行 main()，然后关闭事件循环
    asyncio.run(main())
