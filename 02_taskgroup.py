"""
========================================================
第 2 课: asyncio.TaskGroup() — 结构化并发，任务属于同一工作单元
========================================================

Python 版本要求
--------------
  本文件全部内容: Python 3.11+  (TaskGroup + except* 语法)
  你当前环境:     Python 3.13.2 ✅ 全部可用

核心概念
--------
1. TaskGroup (Python 3.11+): 一个上下文管理器，用于管理一组「相关」任务。
   - async with asyncio.TaskGroup() as tg:
       tg.create_task(coroutine())
   - 退出 with 块时，自动等待所有任务完成。
   - 关键特性: 若任何一个任务抛出未捕获的异常，
     整个 group 里其他所有任务都会被「立即取消」。

2. gather vs TaskGroup 的区别
   ┌─────────────────────┬───────────────────────────────────────┐
   │ asyncio.gather()    │ asyncio.TaskGroup()                   │
   ├─────────────────────┼───────────────────────────────────────┤
   │ 任一报错 → 其他继续  │ 任一报错 → 其他全部取消                │
   │ (用 return_excep..) │                                       │
   │ 适合: 独立任务       │ 适合: 同一工作单元，要么全成功要么全失败 │
   │ 结果通过返回值获取   │ 结果通过 Task 对象的 .result() 获取   │
   └─────────────────────┴───────────────────────────────────────┘

3. ExceptionGroup: TaskGroup 遇到多个错误时，会把它们打包成 ExceptionGroup，
   用 except* 语法来处理。

比喻
----
gather = 多个快递员各自送货，一个出事其他继续
TaskGroup = 一个工程团队的代码发布：前端挂了 → 整个发布取消，不能只上线一半

LLM 场景
--------
为「同一份报告」并发生成多个章节（摘要 + 分析 + 结论）。
如果任何一个章节生成失败，整份报告就失败，不需要继续浪费 LLM 调用。
"""

import asyncio
import random
import time
from dataclasses import dataclass, field


# ─────────────────────────────────────────────────────────────────
# 数据结构：一份完整的 LLM 分析报告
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
# 模拟 LLM 各章节生成函数
# ─────────────────────────────────────────────────────────────────
async def generate_summary(topic: str, should_fail: bool = False) -> str:
    delay = random.uniform(0.5, 1.2)
    print(f"  [摘要]    开始生成... (预计 {delay:.1f}s)")
    await asyncio.sleep(delay)
    if should_fail:
        raise ValueError(f"摘要生成失败：LLM 返回了空响应 (topic={topic})")
    result = f"【摘要】{topic} 是当前最热门的研究领域之一，具有重要的战略价值。"
    print(f"  [摘要]    ✅ 完成")
    return result


async def generate_deep_analysis(topic: str, should_fail: bool = False) -> str:
    delay = random.uniform(1.0, 2.0)
    print(f"  [深度分析] 开始生成... (预计 {delay:.1f}s)")
    await asyncio.sleep(delay)
    if should_fail:
        raise ConnectionError(f"深度分析失败：API 连接超时 (topic={topic})")
    result = f"【深度分析】从技术、市场、竞争三个维度分析 {topic}：技术成熟度 85%，市场增长率 40% YoY。"
    print(f"  [深度分析] ✅ 完成")
    return result


async def generate_conclusion(topic: str) -> str:
    delay = random.uniform(0.3, 0.8)
    print(f"  [结论]    开始生成... (预计 {delay:.1f}s)")
    await asyncio.sleep(delay)
    result = f"【结论】建议在 {topic} 领域加大投资，优先布局核心技术专利。"
    print(f"  [结论]    ✅ 完成")
    return result


async def generate_risks(topic: str) -> str:
    delay = random.uniform(0.4, 1.0)
    print(f"  [风险评估] 开始生成... (预计 {delay:.1f}s)")
    await asyncio.sleep(delay)
    result = f"【风险】{topic} 面临监管不确定性和人才短缺两大主要风险。"
    print(f"  [风险评估] ✅ 完成")
    return result


# ─────────────────────────────────────────────────────────────────
# 演示 1: TaskGroup 正常工作（全部成功）
# ─────────────────────────────────────────────────────────────────
async def taskgroup_success_demo():
    """所有章节并发生成，全部成功，组合成完整报告"""
    topic = "生成式 AI 在金融行业的应用"
    print(f"\n═══ 演示 1: TaskGroup 正常工作 ═══")
    print(f"正在生成「{topic}」的完整分析报告...\n")
    
    report = AnalysisReport(topic=topic)
    start = time.perf_counter()
    
    async with asyncio.TaskGroup() as tg:
        # create_task() 立即启动任务（不用 await），在 with 块结束时统一等待
        task_summary = tg.create_task(generate_summary(topic))
        task_analysis = tg.create_task(generate_deep_analysis(topic))
        task_conclusion = tg.create_task(generate_conclusion(topic))
        task_risks = tg.create_task(generate_risks(topic))
    
    # 走到这里，4 个任务全部完成了，用 .result() 取结果
    report.summary = task_summary.result()
    report.deep_analysis = task_analysis.result()
    report.conclusion = task_conclusion.result()
    report.risks = task_risks.result()
    
    elapsed = time.perf_counter() - start
    print(f"\n报告生成完成！耗时: {elapsed:.2f}s（并发，不是顺序相加）")
    print(f"报告完整性: {'✅' if report.is_complete() else '❌'}")
    print(f"  - {report.summary}")
    print(f"  - {report.analysis if hasattr(report, 'analysis') else report.deep_analysis}")
    print(f"  - {report.conclusion}")
    print(f"  - {report.risks}")


# ─────────────────────────────────────────────────────────────────
# 演示 2: TaskGroup 中一个任务失败 → 其他任务被取消
# ─────────────────────────────────────────────────────────────────
async def taskgroup_failure_demo():
    """摘要生成失败 → TaskGroup 立即取消其他所有进行中的任务"""
    topic = "量子计算的商业化路径"
    print(f"\n═══ 演示 2: TaskGroup 中一个任务失败（级联取消）═══")
    print(f"正在生成「{topic}」的报告，摘要章节将故意失败...\n")
    
    start = time.perf_counter()
    
    try:
        async with asyncio.TaskGroup() as tg:
            task_summary = tg.create_task(
                generate_summary(topic, should_fail=True)  # ← 这个会失败
            )
            task_analysis = tg.create_task(generate_deep_analysis(topic))
            task_conclusion = tg.create_task(generate_conclusion(topic))
            task_risks = tg.create_task(generate_risks(topic))
        # ← TaskGroup 的 __aexit__ 发现有失败，取消其他任务，然后抛出 ExceptionGroup
        
    except* ValueError as eg:
        # Python 3.11+ 的 except* 语法：专门处理 ExceptionGroup
        # eg.exceptions 是所有 ValueError 类型错误的列表
        elapsed = time.perf_counter() - start
        print(f"\n❌ 报告生成失败！({elapsed:.2f}s 后)")
        print(f"捕获到 {len(eg.exceptions)} 个 ValueError 错误:")
        for exc in eg.exceptions:
            print(f"  - {exc}")
        print("→ 整份报告作废，避免生成半残的报告（这正是 TaskGroup 的设计目标）")
    
    except* ConnectionError as eg:
        elapsed = time.perf_counter() - start
        print(f"\n❌ 网络连接故障！({elapsed:.2f}s 后)")
        for exc in eg.exceptions:
            print(f"  - {exc}")


# ─────────────────────────────────────────────────────────────────
# 演示 3: 对比 gather（部分失败不影响其他）
# ─────────────────────────────────────────────────────────────────
async def gather_vs_taskgroup_demo():
    """
    gather(return_exceptions=True) 的行为:
      失败的任务返回 Exception 对象，其他任务正常完成
    → 适合「独立」任务，允许部分成功
    """
    topic = "区块链技术"
    print(f"\n═══ 演示 3: gather 对比（部分失败，其他继续）═══")
    print(f"使用 gather 生成「{topic}」的报告，摘要章节同样会失败...\n")
    
    start = time.perf_counter()
    results = await asyncio.gather(
        generate_summary(topic, should_fail=True),
        generate_deep_analysis(topic),
        generate_conclusion(topic),
        generate_risks(topic),
        return_exceptions=True,
    )
    elapsed = time.perf_counter() - start
    
    print(f"\n耗时: {elapsed:.2f}s")
    labels = ["摘要", "深度分析", "结论", "风险评估"]
    for label, result in zip(labels, results):
        if isinstance(result, Exception):
            print(f"  [{label}]: ❌ {result}")
        else:
            print(f"  [{label}]: ✅ {result[:40]}...")
    print("→ gather 允许部分失败，适合独立任务")


# ─────────────────────────────────────────────────────────────────
# 演示 4: TaskGroup 嵌套（高级用法）
# ─────────────────────────────────────────────────────────────────
async def process_single_company(company: str, tg: asyncio.TaskGroup) -> None:
    """在外层 TaskGroup 中，为每个公司启动两个子任务"""
    # 注意：这里直接使用外层 tg，所有任务共享同一个 TaskGroup
    tg.create_task(generate_summary(company))
    tg.create_task(generate_risks(company))


async def nested_taskgroup_demo():
    """为多个公司批量生成报告"""
    companies = ["腾讯", "阿里巴巴", "字节跳动"]
    print(f"\n═══ 演示 4: 批量并发（多公司同时生成）═══")
    print(f"同时为 {companies} 生成摘要 + 风险评估\n")
    
    start = time.perf_counter()
    async with asyncio.TaskGroup() as tg:
        for company in companies:
            await process_single_company(company, tg)
    
    elapsed = time.perf_counter() - start
    print(f"\n{len(companies)} 家公司，每家 2 个章节，共 {len(companies)*2} 个 LLM 调用")
    print(f"并发总耗时: {elapsed:.2f}s")


# ─────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 60)
    print("     asyncio.TaskGroup() — 结构化并发教程")
    print("     需要 Python 3.11+")
    print("=" * 60)
    
    await taskgroup_success_demo()
    await taskgroup_failure_demo()
    await gather_vs_taskgroup_demo()
    await nested_taskgroup_demo()
    
    print("\n" + "=" * 60)
    print("总结:")
    print("  TaskGroup 适合: 属于同一工作单元的相关任务")
    print("  一个失败 → 全部取消（防止生成残缺结果）")
    print("  用 except* 处理 ExceptionGroup")
    print("  gather 适合: 独立任务，允许部分成功")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    if sys.version_info < (3, 11):
        print("⚠️  TaskGroup 需要 Python 3.11+，当前版本:", sys.version)
        print("演示将仍然运行，但请升级 Python 以使用 TaskGroup。")
    asyncio.run(main())
