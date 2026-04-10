"""
========================================================
第 5 课: asyncio.to_thread() + 全模式综合实战
========================================================

Python 版本要求
--------------
  to_thread():        Python 3.9+
  TaskGroup:          Python 3.11+
  eager_task_factory: Python 3.12+  (演示 3 — 新增)
  Queue.shutdown():   Python 3.13+  (演示 4 — 新增)
  你当前环境:         Python 3.13.2 ✅ 全部可用

核心概念
--------
1. asyncio.to_thread(sync_func, *args)
   - 把「阻塞的同步函数」放到独立线程中执行，避免阻塞事件循环
   - 返回一个可 await 的对象
   - 适用场景：
     ┌────────────────────────────────────────────────────────┐
     │ 场景                      │ 为什么需要 to_thread?       │
     ├────────────────────────────────────────────────────────┤
     │ 同步 HTTP 库 (requests)   │ 阻塞整个事件循环            │
     │ 文件 I/O (open, read)     │ 磁盘操作会阻塞              │
     │ JSON 解析超大文件          │ CPU 计算会阻塞              │
     │ 旧版同步 SDK (boto3 等)   │ 没有 async 版本             │
     │ 数据库 ORM (SQLAlchemy)   │ 同步 ORM 需要包装           │
     └────────────────────────────────────────────────────────┘

2. 什么是「阻塞事件循环」？
   - 事件循环是单线程的，如果里面跑了 time.sleep(5)，
     整个程序都会卡住 5 秒，所有其他协程都无法运行
   - asyncio.sleep(5) 则不会：它挂起当前协程，让其他协程运行
   - to_thread 把阻塞代码放到「线程池」，事件循环继续运行

3. 综合实战管道
   本文件实现一个完整的「批量 LLM 数据分析管道」:
   
   输入 10 条用户查询
       ↓
   [to_thread] 从「磁盘」读取查询（同步 I/O）
       ↓
   [Semaphore + wait_for] 并发调用 LLM（限流 + 超时）
       ↓
   [gather] 所有结果汇聚
       ↓
   [to_thread] 后处理（同步 JSON 解析/格式化）
       ↓
   [TaskGroup] 并发保存报告到「磁盘」+ 发送「通知」
       ↓
   打印最终汇总

LLM 场景
--------
真实 LLM Agent 流水线：批量处理用户查询，包含同步 SDK 调用、
文件操作、结果后处理的完整异步编排。
"""

import asyncio
import json
import random
import time
import os
import tempfile
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional


# ─────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────
def log(msg: str, level: str = "INFO"):
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    prefix = {"INFO": "ℹ️ ", "OK": "✅", "ERR": "❌", "WARN": "⚠️ ", "TIMER": "⏱️ "}.get(level, "  ")
    print(f"[{ts}] {prefix} {msg}")


# ─────────────────────────────────────────────────────────────────
# 数据结构
# ─────────────────────────────────────────────────────────────────
@dataclass
class QueryJob:
    job_id: int
    query: str
    category: str  # "simple" | "complex"
    priority: int  # 1=高优先级, 3=低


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
        if self.success == 0:
            return 0.0
        return self.total_latency_s / self.success


# ─────────────────────────────────────────────────────────────────
# 同步函数（会阻塞，需要用 to_thread 包装）
# ─────────────────────────────────────────────────────────────────
def sync_load_jobs_from_disk(file_path: str) -> list[dict]:
    """
    模拟从磁盘读取查询任务（同步 I/O）。
    真实场景：读取 CSV/JSON 配置文件、从 SQLite 读取等。
    
    ⚠️ 这是同步函数！直接在 async 代码中 await 不了，
       必须用 asyncio.to_thread() 包装。
    """
    log(f"[THREAD] 开始读取文件: {file_path}（同步 I/O）")
    time.sleep(0.3)  # 模拟磁盘延迟（注意：是 time.sleep，不是 asyncio.sleep）
    
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    log(f"[THREAD] 文件读取完成，共 {len(data)} 条记录")
    return data


def sync_post_process(raw_response: str, job_id: int) -> str:
    """
    模拟同步后处理（CPU-light，但有阻塞操作）。
    真实场景：JSON 解析、文本清洗、格式转换、调用同步 SDK 等。
    """
    time.sleep(0.1)  # 模拟处理时间
    # 格式化、清洗、结构化响应
    processed = f"[已处理-Job{job_id:02d}] {raw_response.strip()} | 后处理完成@{datetime.now().strftime('%H:%M:%S')}"
    return processed


def sync_save_report(report_data: dict, output_path: str) -> None:
    """
    同步保存报告到磁盘。
    真实场景：写入 S3、数据库 INSERT、发邮件等同步操作。
    """
    log(f"[THREAD] 保存报告到 {output_path}")
    time.sleep(0.2)  # 模拟 I/O 延迟
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)
    log(f"[THREAD] 报告已保存: {output_path}")


def sync_send_notification(message: str) -> None:
    """
    模拟同步发送通知（调用同步 HTTP SDK 或邮件库）。
    真实场景：requests.post() 到 Slack/钉钉/企业微信 Webhook。
    """
    log(f"[THREAD] 发送通知: {message[:50]}...")
    time.sleep(0.15)  # 模拟 HTTP 请求延迟
    log(f"[THREAD] 通知已发送 ✓")


# ─────────────────────────────────────────────────────────────────
# LLM 核心调用（异步）
# ─────────────────────────────────────────────────────────────────
async def call_llm_api(job: QueryJob) -> str:
    """模拟异步 LLM API 调用"""
    # complex 任务有概率超慢（模拟 LLM 生成长文本）
    if job.category == "complex":
        delay = random.uniform(1.5, 4.5)
    else:
        delay = random.uniform(0.3, 1.5)
    
    await asyncio.sleep(delay)
    return (
        f"针对「{job.query}」的{job.category}分析："
        f"这是一个{'高优先级' if job.priority == 1 else '普通'}任务的 LLM 回复，"
        f"延迟 {delay:.2f}s。"
    )


# ─────────────────────────────────────────────────────────────────
# 第 1 步：异步加载任务（to_thread 包装同步 I/O）
# ─────────────────────────────────────────────────────────────────
async def step1_load_jobs(file_path: str) -> list[QueryJob]:
    """
    用 to_thread 把同步文件读取转为异步，不阻塞事件循环。
    
    关键：asyncio.to_thread(sync_func, arg1, arg2)
         等价于在线程池中运行 sync_func(arg1, arg2)
    """
    log("Step 1: 从磁盘加载任务（to_thread 包装同步 I/O）")
    
    # ✅ 正确做法：to_thread 包装，不阻塞事件循环
    raw_data = await asyncio.to_thread(sync_load_jobs_from_disk, file_path)
    
    jobs = [
        QueryJob(
            job_id=item["job_id"],
            query=item["query"],
            category=item["category"],
            priority=item["priority"],
        )
        for item in raw_data
    ]
    log(f"Step 1 完成: 加载了 {len(jobs)} 个任务")
    return jobs


# ─────────────────────────────────────────────────────────────────
# 第 2 步：并发 LLM 调用（Semaphore + wait_for + gather）
# ─────────────────────────────────────────────────────────────────
async def step2_process_jobs(jobs: list[QueryJob]) -> list[LLMResult]:
    """
    核心处理步骤：
    - Semaphore: 高优先级任务限额 3 并发，低优先级限额 2 并发
    - wait_for: simple 任务 2s 超时，complex 任务 3.5s 超时
    - to_thread: 每个结果经过同步后处理
    - gather: 所有任务并发执行
    """
    log(f"Step 2: 并发处理 {len(jobs)} 个任务（Semaphore + wait_for）")
    
    # 不同优先级使用不同信号量（模拟 VIP vs 普通队列）
    high_sem = asyncio.Semaphore(3)  # 高优先级：最多 3 并发
    low_sem = asyncio.Semaphore(2)   # 低优先级：最多 2 并发
    
    # 超时配置
    TIMEOUTS = {"simple": 2.0, "complex": 3.5}
    
    async def process_single_job(job: QueryJob) -> LLMResult:
        sem = high_sem if job.priority == 1 else low_sem
        timeout = TIMEOUTS.get(job.category, 2.5)
        
        async with sem:
            log(f"  Job-{job.job_id:02d} | category={job.category} | timeout={timeout}s | 开始")
            start = time.perf_counter()
            
            try:
                # ① wait_for：LLM 调用加超时
                raw_response = await asyncio.wait_for(
                    call_llm_api(job),
                    timeout=timeout,
                )
                latency = time.perf_counter() - start
                
                # ② to_thread：同步后处理（格式化、清洗）不阻塞事件循环
                processed = await asyncio.to_thread(
                    sync_post_process, raw_response, job.job_id
                )
                
                log(f"  Job-{job.job_id:02d} | ✅ 成功 ({latency:.2f}s)")
                return LLMResult(
                    job_id=job.job_id,
                    query=job.query,
                    response=processed,
                    latency_s=latency,
                )
                
            except asyncio.TimeoutError:
                latency = time.perf_counter() - start
                log(f"  Job-{job.job_id:02d} | ⏰ 超时 ({timeout}s)")
                return LLMResult(
                    job_id=job.job_id,
                    query=job.query,
                    response=f"[超时降级] 任务「{job.query}」未在 {timeout}s 内完成，请重试。",
                    latency_s=latency,
                    timed_out=True,
                )
            except Exception as e:
                latency = time.perf_counter() - start
                log(f"  Job-{job.job_id:02d} | ❌ 错误: {e}")
                return LLMResult(
                    job_id=job.job_id,
                    query=job.query,
                    response="[错误降级] 处理失败",
                    latency_s=latency,
                    error=str(e),
                )
    
    # gather 并发所有任务（实际并发由 Semaphore 控制）
    results = await asyncio.gather(*[process_single_job(job) for job in jobs])
    log(f"Step 2 完成: {len(results)} 个任务处理完毕")
    return list(results)


# ─────────────────────────────────────────────────────────────────
# 第 3 步：汇总统计
# ─────────────────────────────────────────────────────────────────
def step3_build_report(results: list[LLMResult]) -> PipelineReport:
    """纯同步：构建汇总报告（CPU 计算，很快，不需要 to_thread）"""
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
# 第 4 步：并发保存 + 通知（TaskGroup）
# ─────────────────────────────────────────────────────────────────
async def step4_save_and_notify(report: PipelineReport, output_dir: str) -> None:
    """
    用 TaskGroup 并发执行：
    - 保存详细报告到文件
    - 发送完成通知
    这两件事属于同一个"收尾工作单元"，若任一失败则整体失败。
    """
    log("Step 4: 并发保存报告 + 发送通知（TaskGroup）")
    
    report_path = os.path.join(output_dir, "pipeline_report.json")
    
    # 把 dataclass 转为可序列化的 dict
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
    
    notification_msg = (
        f"管道完成！总任务={report.total} 成功={report.success} "
        f"超时={report.timeout} 错误={report.error} "
        f"平均延迟={report.avg_latency:.2f}s"
    )
    
    # TaskGroup: 保存文件 + 发送通知并发执行，同属收尾单元
    async with asyncio.TaskGroup() as tg:
        tg.create_task(
            asyncio.to_thread(sync_save_report, report_dict, report_path)
        )
        tg.create_task(
            asyncio.to_thread(sync_send_notification, notification_msg)
        )
    
    log(f"Step 4 完成: 报告已保存到 {report_path}")


# ─────────────────────────────────────────────────────────────────
# 辅助：生成测试数据文件
# ─────────────────────────────────────────────────────────────────
def create_test_data_file(file_path: str) -> None:
    """生成一个包含 10 条查询的 JSON 测试文件"""
    jobs = [
        {"job_id": 1,  "query": "总结 GPT-4 和 Claude 3.5 的核心差异",    "category": "simple",  "priority": 1},
        {"job_id": 2,  "query": "分析 2025 年 AI 行业投资趋势报告",         "category": "complex", "priority": 1},
        {"job_id": 3,  "query": "Python asyncio 的最佳实践是什么？",        "category": "simple",  "priority": 2},
        {"job_id": 4,  "query": "深度分析特斯拉的自动驾驶竞争格局",          "category": "complex", "priority": 3},
        {"job_id": 5,  "query": "解释 RAG 与 Fine-tuning 的适用场景",       "category": "simple",  "priority": 1},
        {"job_id": 6,  "query": "写一份完整的 LLM 评测框架设计文档",         "category": "complex", "priority": 2},
        {"job_id": 7,  "query": "Kubernetes 和 Docker Compose 的区别",      "category": "simple",  "priority": 3},
        {"job_id": 8,  "query": "分析字节跳动、腾讯、阿里 AI 战略对比",      "category": "complex", "priority": 1},
        {"job_id": 9,  "query": "什么是 Mixture of Experts (MoE)？",        "category": "simple",  "priority": 2},
        {"job_id": 10, "query": "生成一份完整的数据仓库迁移方案",             "category": "complex", "priority": 3},
    ]
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────────────────────────
# 主管道函数
# ─────────────────────────────────────────────────────────────────
async def run_pipeline(input_file: str, output_dir: str) -> PipelineReport:
    """
    完整 LLM 批处理管道：
    Step 1: to_thread   → 异步加载任务文件（同步 I/O）
    Step 2: gather      → 并发处理所有任务
              + Semaphore → 控制并发上限（防止打垮 API）
              + wait_for  → 每任务独立超时（优雅降级）
              + to_thread → 同步后处理（不阻塞事件循环）
    Step 3: sync        → 构建汇总报告（快速 CPU 操作）
    Step 4: TaskGroup   → 并发保存报告 + 发送通知（收尾单元）
    """
    pipeline_start = time.perf_counter()
    log("=" * 55)
    log("           批量 LLM 处理管道 启动")
    log("=" * 55)
    
    # ── Step 1: 加载 ──
    jobs = await step1_load_jobs(input_file)
    log("")
    
    # ── Step 2: 并发处理 ──
    results = await step2_process_jobs(jobs)
    log("")
    
    # ── Step 3: 汇总 ──
    log("Step 3: 构建汇总报告（纯同步，CPU 计算）")
    report = step3_build_report(results)
    log(f"Step 3 完成: 总={report.total} 成功={report.success} 超时={report.timeout} 错误={report.error}")
    log("")
    
    # ── Step 4: 保存 + 通知 ──
    await step4_save_and_notify(report, output_dir)
    
    pipeline_elapsed = time.perf_counter() - pipeline_start
    log("")
    log("=" * 55)
    log(f"           管道全部完成！总耗时 {pipeline_elapsed:.2f}s")
    log("=" * 55)
    
    return report


# ─────────────────────────────────────────────────────────────────
# 演示 2: to_thread 的重要性演示（阻塞 vs 非阻塞对比）
# ─────────────────────────────────────────────────────────────────
def sync_heavy_work(n: int) -> str:
    """模拟一个阻塞操作（比如同步 requests.get 或大文件读取）"""
    time.sleep(1.0)  # 真实的阻塞
    return f"同步工作 {n} 完成"


async def blocking_bad_demo():
    """
    ❌ 错误示范：直接在 async 函数中调用阻塞函数
    → 事件循环被卡住，其他协程无法运行
    """
    print("\n═══ to_thread 演示: 阻塞事件循环（错误示范 vs 正确做法）═══")
    
    log("--- ❌ 错误示范（直接调用同步阻塞函数）---")
    start = time.perf_counter()
    
    # 这 3 个"并发"任务实际上是顺序执行的，因为 time.sleep 阻塞了事件循环！
    # asyncio.gather 根本无法切换协程
    async def bad_concurrent_work(n):
        result = sync_heavy_work(n)  # ← ❌ 直接调用同步阻塞！
        return result
    
    results = await asyncio.gather(
        bad_concurrent_work(1),
        bad_concurrent_work(2),
        bad_concurrent_work(3),
    )
    elapsed = time.perf_counter() - start
    log(f"完成，耗时 {elapsed:.2f}s  ← 和顺序执行一样慢（3 × 1s = 3s）❌")
    
    print()
    log("--- ✅ 正确做法（to_thread 包装）---")
    start = time.perf_counter()
    
    async def good_concurrent_work(n):
        # ✅ to_thread 把阻塞函数放到线程池，事件循环可以继续调度其他协程
        result = await asyncio.to_thread(sync_heavy_work, n)
        return result
    
    results = await asyncio.gather(
        good_concurrent_work(1),
        good_concurrent_work(2),
        good_concurrent_work(3),
    )
    elapsed = time.perf_counter() - start
    log(f"完成，耗时 {elapsed:.2f}s  ← 真正并发（3 个任务同时运行，≈ 1s）✅")


# ─────────────────────────────────────────────────────────────────
# 演示 3: Python 3.13 新特性 — asyncio.Queue + shutdown()
# ─────────────────────────────────────────────────────────────────
async def queue_shutdown_demo():
    """
    Python 3.13 为 asyncio.Queue 添加了 shutdown() 方法。

    之前的痛点：
    - producer 结束时，consumer 协程还在 await q.get() 阻塞等待
    - 需要用「哨兵值」（如 None）或 Event 来通知 consumer 停止
    - 代码繁琐，容易出错

    Python 3.13 解决方案：
    - q.shutdown()          → 优雅关闭，已有数据仍可消费完
    - q.shutdown(immediate=True) → 立即关闭，未消费的数据全部丢弃
    - consumer 在队列关闭后调用 get() 会抛出 asyncio.QueueShutDown

    LLM 场景：
    - Producer：把 10 条用户查询放入队列后关闭
    - Consumer Pool：3 个 worker 并发从队列取任务、调用 LLM
    - 队列空+关闭后，所有 worker 自动退出（无需哨兵值）
    """
    print("\n═══ 演示 3 (Python 3.13): Queue.shutdown() — 生产者/消费者模式 ═══")

    NUM_WORKERS = 3
    queue: asyncio.Queue[QueryJob | None] = asyncio.Queue(maxsize=5)

    # ── 生产者：把 8 条查询放入队列，然后关闭 ──
    async def producer(jobs: list[QueryJob]) -> None:
        log(f"[Producer] 开始放入 {len(jobs)} 个任务")
        for job in jobs:
            await queue.put(job)
            log(f"[Producer] 放入 Job-{job.job_id:02d}（队列大小: {queue.qsize()}）")
        # ← Python 3.13: shutdown() 通知所有 consumer 不会再有新数据
        queue.shutdown()
        log("[Producer] 队列已关闭（shutdown），不再放入新任务")

    # ── 消费者 worker：从队列取任务，调用 LLM ──
    async def worker(worker_id: int, results: list[LLMResult]) -> None:
        log(f"[Worker-{worker_id}] 启动，等待任务...")
        while True:
            try:
                job = await queue.get()  # ← 队列 shutdown 后，这里抛 QueueShutDown
            except asyncio.QueueShutDown:
                # 队列已关闭且无剩余数据，worker 优雅退出
                log(f"[Worker-{worker_id}] 队列已关闭，退出")
                break

            log(f"[Worker-{worker_id}] 处理 Job-{job.job_id:02d}: {job.query[:25]}...")
            start = time.perf_counter()
            try:
                raw = await asyncio.wait_for(call_llm_api(job), timeout=2.5)
                latency = time.perf_counter() - start
                results.append(LLMResult(
                    job_id=job.job_id,
                    query=job.query,
                    response=raw,
                    latency_s=latency,
                ))
                log(f"[Worker-{worker_id}] Job-{job.job_id:02d} 完成 ({latency:.2f}s)")
            except asyncio.TimeoutError:
                log(f"[Worker-{worker_id}] Job-{job.job_id:02d} 超时")
                results.append(LLMResult(
                    job_id=job.job_id,
                    query=job.query,
                    response="[超时降级]",
                    latency_s=2.5,
                    timed_out=True,
                ))
            finally:
                queue.task_done()

    # ── 组装并运行 ──
    test_jobs = [
        QueryJob(i, f"用户查询-{i}", "simple" if i % 2 else "complex", 1)
        for i in range(1, 9)
    ]
    all_results: list[LLMResult] = []

    start_total = time.perf_counter()
    async with asyncio.TaskGroup() as tg:
        # 启动生产者
        tg.create_task(producer(test_jobs))
        # 启动 3 个 worker（共享结果列表）
        for wid in range(1, NUM_WORKERS + 1):
            tg.create_task(worker(wid, all_results))

    elapsed = time.perf_counter() - start_total
    success = sum(1 for r in all_results if not r.timed_out and not r.error)
    print(f"\n  完成！{len(test_jobs)} 个任务由 {NUM_WORKERS} 个 worker 处理")
    print(f"  总耗时: {elapsed:.2f}s | 成功: {success}/{len(test_jobs)}")
    print(
        "\n  对比旧写法（需要哨兵值）:\n"
        "    旧: for _ in range(NUM_WORKERS): await queue.put(None)  # 哨兵\n"
        "    新: queue.shutdown()  # Python 3.13，一行搞定，语义清晰\n"
    )


# ─────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 60)
    print("   asyncio.to_thread() + 综合管道 教程")
    print("=" * 60)

    # 先演示 to_thread 的重要性
    await blocking_bad_demo()
    print()

    # 演示 Python 3.13 Queue.shutdown()
    await queue_shutdown_demo()
    print()

    # 创建临时目录来放测试文件
    with tempfile.TemporaryDirectory() as tmpdir:
        input_file = os.path.join(tmpdir, "jobs.json")

        # 生成测试数据
        log("生成测试数据文件...")
        create_test_data_file(input_file)

        # 运行完整管道
        report = await run_pipeline(input_file, tmpdir)

        # 打印最终汇总
        print("\n" + "=" * 60)
        print("📊  管道最终报告")
        print("=" * 60)
        print(f"  总任务数:    {report.total}")
        print(f"  ✅ 成功:     {report.success}")
        print(f"  ⏰ 超时降级: {report.timeout}")
        print(f"  ❌ 错误:     {report.error}")
        print(f"  平均延迟:    {report.avg_latency:.2f}s（成功任务）")
        print()
        print("  各任务结果:")
        for r in sorted(report.results, key=lambda x: x.job_id):
            status = "⏰" if r.timed_out else ("❌" if r.error else "✅")
            print(f"    Job-{r.job_id:02d} [{status}] {r.latency_s:.2f}s | {r.response[:55]}...")

    print("\n" + "=" * 60)
    print("综合总结 — asyncio 核心模式 + 最新 Python 特性:")
    print()
    print("  1. asyncio.gather()         独立任务并发扇出，return_exceptions 处理部分失败")
    print("  2. asyncio.TaskGroup()      相关任务单元化，一失败全取消          [3.11+]")
    print("  3. asyncio.Semaphore()      控制并发上限，防止打垮 API/DB")
    print("  4. asyncio.wait_for()       单任务超时，优雅降级")
    print("  5. asyncio.to_thread()      包装同步/阻塞代码，不卡事件循环       [3.9+]")
    print("  6. eager_task_factory       高缓存命中率场景减少调度开销            [3.12+]")
    print("  7. Queue.shutdown()         生产者消费者模式，无需哨兵值            [3.13+]")
    print()
    print("  生产级组合模板:")
    print("  sem = Semaphore(N)")
    print("  async def call(job):")
    print("      async with sem:")
    print("          try:")
    print("              raw = await wait_for(llm_api(job), timeout=T)")
    print("              return await to_thread(sync_postprocess, raw)")
    print("          except TimeoutError:")
    print("              return fallback_response")
    print("  results = await gather(*[call(j) for j in jobs])")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
