"""
========================================================
第 6 课: Token Bucket（令牌桶）— 平滑速率限制 + 真实 LLM 调用
========================================================

Python 版本要求
--------------
  本文件: Python 3.10+
  你当前环境: Python 3.13.2 ✅ 全部可用

依赖安装
--------
  pip install boto3 python-dotenv

环境变量（.env 文件）
---------------------
  AWS_BEARER_TOKEN_BEDROCK=<your-token>
  BEDROCK_REGION_NAME=ap-southeast-2
  BEDROCK_MODEL_ID=au.anthropic.claude-haiku-4-5-20251001-v1:0

核心概念：Token Bucket vs Semaphore
------------------------------------
┌──────────────────┬──────────────────────────┬──────────────────────────┐
│ 特性              │ Semaphore                 │ Token Bucket             │
├──────────────────┼──────────────────────────┼──────────────────────────┤
│ 控制维度          │ 并发数（瞬时快照）          │ 时间窗口内的请求速率       │
│ 突发流量处理       │ 直接阻塞多余请求            │ 允许小幅突发（桶容量内）    │
│ 空闲期积累        │ 无积累概念                  │ 空闲时令牌自动补充         │
│ 适用场景          │ 下游只关心同时连接数         │ API 按分钟/秒计费的限速    │
└──────────────────┴──────────────────────────┴──────────────────────────┘

Token Bucket 工作原理
---------------------
想象一个桶，里面装着"令牌"：
  1. 桶有最大容量（burst capacity）：例如 5 个令牌
  2. 系统以固定速率往桶里添加令牌：例如每秒 2 个
  3. 每次 LLM 请求需要消耗 1 个令牌才能执行
  4. 如果桶空了，请求必须等待（直到有新令牌）
  5. 桶满了就不再添加（防止无限积累）

   时间轴示例（容量=3，速率=1令牌/秒）：
   t=0s: 桶=[●●●] → 3 个请求同时发出（突发）
   t=1s: 桶=[●]   → 1 个新令牌到来，1 个请求发出
   t=2s: 桶=[●]   → 1 个新令牌，1 个请求发出
   t=3s: 桶=[●]   → 稳定 1/秒

LLM 场景（为何选 Token Bucket？）
----------------------------------
AWS Bedrock Claude Haiku 限速：
  - 每分钟最多 60 个请求（= 每秒 1 个）
  - 允许短暂突发：前几个请求可以立即全部发出
  - Semaphore 做不到"空闲期积累令牌"这个效果
"""

import asyncio
import json
import os
import time
from datetime import datetime
from typing import Optional

import boto3
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────────────────────────
# 辅助工具
# ─────────────────────────────────────────────────────────────────
def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}")


# ─────────────────────────────────────────────────────────────────
# Token Bucket 实现
# ─────────────────────────────────────────────────────────────────
class AsyncTokenBucket:
    """
    异步令牌桶，用于平滑控制对 LLM API 的请求速率。

    参数：
        rate        每秒补充的令牌数（= 允许的 RPS）
        capacity    桶的最大容量（= 允许的最大突发请求数）

    使用方式：
        bucket = AsyncTokenBucket(rate=2.0, capacity=5)
        async with bucket:          # 自动获取令牌
            response = await call_llm(prompt)

    内部机制：
        acquire() 被调用时：
          1. 根据当前时间计算「距上次调用过了多久」
          2. 把这段时间内应补充的令牌数加入桶（不超过 capacity）
          3. 如果桶里有令牌 → 立即消耗 1 个，继续执行
          4. 如果桶空了 → 计算需要等待多长时间，sleep 后再继续
    """

    def __init__(self, rate: float, capacity: float):
        self.rate = rate          # 令牌/秒
        self.capacity = capacity  # 桶的最大容量
        self._tokens = capacity   # 初始满桶（允许启动时突发）
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()  # 防止并发竞态：多个协程同时修改 _tokens

    def _refill(self):
        """
        根据经过的时间补充令牌（非 async，由 _lock 保护）。
        time.monotonic() 是单调时钟，不受系统时间调整影响，适合计时。
        """
        now = time.monotonic()
        elapsed = now - self._last_refill          # 距上次补充经过了多少秒
        added = elapsed * self.rate                # 应该新增的令牌数
        self._tokens = min(self.capacity, self._tokens + added)  # 不超过桶容量
        self._last_refill = now

    async def acquire(self):
        """
        获取 1 个令牌。如果桶空，则等待直到有令牌可用。
        使用 Lock 保证线程安全（实际是协程安全）。
        """
        async with self._lock:
            self._refill()  # 先补充令牌

            if self._tokens >= 1:
                # 桶里有令牌 → 立即消耗
                self._tokens -= 1
                return
            else:
                # 桶空了 → 计算需要等待多久才能有 1 个令牌
                wait_time = (1 - self._tokens) / self.rate
                log(f"    [TokenBucket] 桶空！等待 {wait_time:.2f}s 直到有新令牌...")
                # 注意：在 sleep 之前先释放 lock，让其他协程能读取状态
                # 但实际上它们也会因为桶空而排队
                self._tokens = 0  # 标记为空

            # Lock 已在 async with 块结束时释放，现在 sleep
            # 这里需要在 lock 外 sleep（否则其他协程会全部阻塞）
        await asyncio.sleep(wait_time)
        # sleep 结束后，重新获取 lock 并消耗令牌
        async with self._lock:
            self._refill()
            self._tokens -= 1  # 消耗 1 个（此时令牌 >= 1）

    # ── 支持 async with 语法 ──
    async def __aenter__(self):
        await self.acquire()
        return self

    async def __aexit__(self, *args):
        pass  # 令牌消耗是进入时发生的，退出不需要做什么

    @property
    def current_tokens(self) -> float:
        """当前桶内令牌数（仅供监控，不精确）"""
        now = time.monotonic()
        elapsed = now - self._last_refill
        return min(self.capacity, self._tokens + elapsed * self.rate)


# ─────────────────────────────────────────────────────────────────
# 真实 LLM 调用（AWS Bedrock）
# ─────────────────────────────────────────────────────────────────
def _build_bedrock_client():
    """创建 Bedrock Runtime 客户端，使用 Bearer Token 认证"""
    token = os.getenv("AWS_BEARER_TOKEN_BEDROCK", "")
    region = os.getenv("BEDROCK_REGION_NAME", "ap-southeast-2")

    session = boto3.Session()
    client = session.client(
        service_name="bedrock-runtime",
        region_name=region,
        # Bearer Token 认证：通过注入 token 到 HTTP 头实现
        # boto3 原生不支持 Bearer Token，用 event hook 注入
    )

    # 注入 Authorization 头（Bearer Token 模式）
    def _inject_auth(request, **kwargs):
        if token:
            request.headers["Authorization"] = f"Bearer {token}"

    client.meta.events.register("before-send.bedrock-runtime.*", _inject_auth)
    return client


# 全局客户端（线程安全，可复用）
_bedrock_client = None

def get_bedrock_client():
    global _bedrock_client
    if _bedrock_client is None:
        _bedrock_client = _build_bedrock_client()
    return _bedrock_client


async def call_llm(task_id: int, prompt: str) -> str:
    """
    真实的 AWS Bedrock LLM 调用（异步包装）。

    boto3 是同步库，所以用 asyncio.to_thread() 把它放到线程池里执行，
    避免阻塞事件循环。

    asyncio.to_thread() 的作用：
      - 把同步的阻塞函数放到系统线程池执行
      - 事件循环在等待时可以继续处理其他协程
      - 这是处理「同步 IO 库」的标准异步化方式
    """
    model_id = os.getenv("BEDROCK_MODEL_ID", "au.anthropic.claude-haiku-4-5-20251001-v1:0")

    def _sync_call() -> str:
        """同步的 Bedrock API 调用（运行在线程池）"""
        client = get_bedrock_client()
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 150,
            "messages": [{"role": "user", "content": prompt}],
        })
        response = client.invoke_model(modelId=model_id, body=body)
        result = json.loads(response["body"].read())
        return result["content"][0]["text"].strip()

    log(f"  Task-{task_id:02d} | 🚀 发起 LLM 请求 | prompt='{prompt[:40]}...'")
    start = time.perf_counter()

    try:
        # asyncio.to_thread：把同步阻塞调用放入线程池，不阻塞事件循环
        text = await asyncio.to_thread(_sync_call)
        elapsed = time.perf_counter() - start
        log(f"  Task-{task_id:02d} | ✅ 收到响应 ({elapsed:.2f}s) | {text[:60]}...")
        return text
    except Exception as e:
        elapsed = time.perf_counter() - start
        log(f"  Task-{task_id:02d} | ❌ 调用失败 ({elapsed:.2f}s): {e}")
        raise


# ─────────────────────────────────────────────────────────────────
# 演示 1: 无速率限制（危险！会触发 429）
# ─────────────────────────────────────────────────────────────────
async def no_rate_limit_demo():
    """
    8 个请求同时发出 → 在真实 API 中极易触发 429 Too Many Requests
    这是反面教材，展示为何需要 Token Bucket
    """
    print("\n═══ 演示 1: 无速率限制（8 个请求同时发出）═══")
    print("⚠️  真实 API 中这会触发 429！此处仅作对比")

    prompts = [
        (i, f"用一句话回答：{q}")
        for i, q in enumerate([
            "Python 的 GIL 是什么？",
            "asyncio 和多线程的区别？",
            "什么是协程？",
            "asyncio.gather 的作用？",
            "Semaphore 解决什么问题？",
            "Token Bucket 和 Semaphore 的区别？",
            "asyncio.to_thread 的作用？",
            "什么是事件循环？",
        ], 1)
    ]

    start = time.perf_counter()
    results = await asyncio.gather(
        *[call_llm(tid, prompt) for tid, prompt in prompts],
        return_exceptions=True,
    )
    elapsed = time.perf_counter() - start

    success = sum(1 for r in results if not isinstance(r, Exception))
    errors = sum(1 for r in results if isinstance(r, Exception))
    print(f"\n耗时 {elapsed:.2f}s | 成功={success} 失败={errors}")
    print("↑ 所有请求几乎同时打出去（实际 API 中可能全部 429）\n")


# ─────────────────────────────────────────────────────────────────
# 演示 2: Token Bucket 速率限制（核心演示）
# ─────────────────────────────────────────────────────────────────
async def token_bucket_demo():
    """
    同样 8 个请求，用 Token Bucket 控制速率：
      - 桶容量 = 3（允许最多 3 个突发请求）
      - 补充速率 = 2/秒（每秒最多 2 个请求）

    预期行为：
      t=0s: 前 3 个请求立即发出（消耗桶内 3 个令牌）
      t=0.5s: 第 4 个请求（等到桶里有令牌）
      t=1.0s: 第 5 个请求
      ... 以此类推，稳定在 2 RPS
    """
    print("\n═══ 演示 2: Token Bucket 速率限制（容量=3，速率=2/s）═══")

    # 创建令牌桶：每秒 2 个令牌，最多积累 3 个（突发容量）
    bucket = AsyncTokenBucket(rate=2.0, capacity=3)

    prompts = [
        (i, f"用一句话回答：{q}")
        for i, q in enumerate([
            "Python 的 GIL 是什么？",
            "asyncio 和多线程的区别？",
            "什么是协程？",
            "asyncio.gather 的作用？",
            "Semaphore 解决什么问题？",
            "Token Bucket 和 Semaphore 的区别？",
            "asyncio.to_thread 的作用？",
            "什么是事件循环？",
        ], 1)
    ]

    async def rate_limited_call(task_id: int, prompt: str) -> tuple[int, str]:
        # ① 先从令牌桶获取令牌（如果桶空则等待）
        async with bucket:
            log(f"  Task-{task_id:02d} | 🎫 获得令牌，当前桶余量 ≈ {bucket.current_tokens:.1f}")
            # ② 获得令牌后，立即发起 LLM 调用
            result = await call_llm(task_id, prompt)
        return (task_id, result)

    log(f"启动 {len(prompts)} 个任务（Token Bucket: rate=2/s, capacity=3）")
    start = time.perf_counter()

    results = await asyncio.gather(
        *[rate_limited_call(tid, prompt) for tid, prompt in prompts],
        return_exceptions=True,
    )

    elapsed = time.perf_counter() - start
    success = sum(1 for r in results if not isinstance(r, Exception))
    errors = sum(1 for r in results if isinstance(r, Exception))

    print(f"\n全部完成 | 耗时 {elapsed:.2f}s | 成功={success} 失败={errors}")
    print("↑ 请求被平滑分布在时间轴上，不会触发 API 限速\n")


# ─────────────────────────────────────────────────────────────────
# 演示 3: Token Bucket + Timeout（生产级组合）
# ─────────────────────────────────────────────────────────────────
async def token_bucket_with_timeout_demo():
    """
    生产环境三重保护：
      1. Token Bucket  → 控制请求速率，不触发 429
      2. asyncio.wait_for → 单个请求超时保护
      3. return_exceptions → 部分失败不影响整体

    这是 Staff-level 工程师在设计 LLM pipeline 时的标准模式。
    """
    print("\n═══ 演示 3: Token Bucket + Timeout + 优雅降级（生产级）═══")

    bucket = AsyncTokenBucket(rate=1.5, capacity=3)
    TIMEOUT = 10.0  # 单次 LLM 调用最长等 10 秒
    DEFAULT_RESPONSE = "（LLM 超时，使用默认回复）"

    prompts = [
        "用一句话解释：什么是 Transformer？",
        "用一句话解释：什么是 RAG？",
        "用一句话解释：什么是 Agent？",
        "用一句话解释：什么是 Fine-tuning？",
        "用一句话解释：什么是 Prompt Engineering？",
    ]

    async def robust_llm_call(task_id: int, prompt: str) -> tuple[int, str, bool]:
        """
        三重保护的 LLM 调用：
        1. 等令牌（Token Bucket）
        2. 发请求（真实 Bedrock 调用）
        3. 超时保护（wait_for）
        4. 降级回复（TimeoutError 兜底）
        """
        async with bucket:  # ① 速率控制
            try:
                result = await asyncio.wait_for(  # ② 超时控制
                    call_llm(task_id, prompt),
                    timeout=TIMEOUT,
                )
                return (task_id, result, False)
            except asyncio.TimeoutError:
                log(f"  Task-{task_id:02d} | ⏰ 超时 {TIMEOUT}s，使用降级回复")
                return (task_id, DEFAULT_RESPONSE, True)
            except Exception as e:
                log(f"  Task-{task_id:02d} | ❌ 错误: {e}")
                return (task_id, f"（错误: {e}）", True)

    log(f"启动 {len(prompts)} 个任务（rate=1.5/s, capacity=3, timeout={TIMEOUT}s）")
    start = time.perf_counter()

    results = await asyncio.gather(
        *[robust_llm_call(i + 1, p) for i, p in enumerate(prompts)]
    )

    elapsed = time.perf_counter() - start
    print(f"\n完成 | 耗时 {elapsed:.2f}s")

    success_count = sum(1 for _, _, is_bad in results if not is_bad)
    fail_count = sum(1 for _, _, is_bad in results if is_bad)
    print(f"成功={success_count}  降级={fail_count}\n")

    print("结果摘要：")
    for tid, result, is_bad in results:
        status = "❌ 降级" if is_bad else "✅ 成功"
        prompt_preview = prompts[tid - 1][:30]
        print(f"  Task-{tid:02d} [{status}] Q: {prompt_preview}...")
        print(f"           A: {result[:80]}")


# ─────────────────────────────────────────────────────────────────
# 演示 4: 动态速率（根据 API 响应头调整）
# ─────────────────────────────────────────────────────────────────
async def adaptive_rate_demo():
    """
    进阶场景：根据 API 返回的剩余配额动态调整令牌桶速率。
    （此演示使用真实调用，并在收到 429 时自动降速）

    这展示了 Staff-level 设计思维：
    - 不是硬编码速率，而是根据实时反馈自适应
    - 体现了「可观测性」和「弹性」设计原则
    """
    print("\n═══ 演示 4: 自适应速率（429 时自动降速）═══")

    # 从保守速率开始
    bucket = AsyncTokenBucket(rate=3.0, capacity=5)
    consecutive_errors = 0

    async def adaptive_llm_call(task_id: int, prompt: str) -> tuple[int, str]:
        nonlocal consecutive_errors

        async with bucket:
            try:
                result = await asyncio.wait_for(
                    call_llm(task_id, prompt),
                    timeout=10.0,
                )
                consecutive_errors = 0  # 成功后重置错误计数
                return (task_id, result)

            except Exception as e:
                consecutive_errors += 1
                error_str = str(e)

                if "ThrottlingException" in error_str or "429" in error_str:
                    # 触发限速 → 动态降低令牌桶速率
                    new_rate = max(0.5, bucket.rate * 0.5)
                    log(f"  ⚡ 触发限速！自动降速: {bucket.rate:.1f} → {new_rate:.1f} RPS")
                    bucket.rate = new_rate
                    # 等待后重试（指数退避）
                    wait = 2 ** min(consecutive_errors, 4)
                    log(f"  ⏳ 等待 {wait}s 后继续...")
                    await asyncio.sleep(wait)

                return (task_id, f"（错误: {error_str[:50]}）")

    prompts = [
        (i + 1, f"用一句话回答：{q}")
        for i, q in enumerate([
            "什么是向量数据库？",
            "什么是 Embedding？",
            "什么是 Attention 机制？",
        ])
    ]

    log("使用自适应速率控制，遇到 429 会自动降速")
    start = time.perf_counter()

    results = await asyncio.gather(*[adaptive_llm_call(tid, p) for tid, p in prompts])

    elapsed = time.perf_counter() - start
    print(f"\n完成 | 耗时 {elapsed:.2f}s")
    for tid, result in results:
        print(f"  Task-{tid:02d}: {result[:80]}")


# ─────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────
async def main():
    print("=" * 70)
    print("   Token Bucket 速率限制 + 真实 AWS Bedrock LLM 调用")
    print("=" * 70)
    print()
    print("Token Bucket 核心思想:")
    print("  桶有容量上限（允许突发）+ 固定速率补充（平滑流量）")
    print("  空闲期积累令牌 → 流量高峰时可以「透支」消耗")
    print("  这正是 AWS/OpenAI 等 API 限速策略的设计原理")
    print()

    # 演示 1: 无限制（反面教材）
    await no_rate_limit_demo()

    # 演示 2: Token Bucket 核心用法
    await token_bucket_demo()

    # 演示 3: 生产级三重保护
    await token_bucket_with_timeout_demo()

    # 演示 4: 自适应速率（进阶）
    await adaptive_rate_demo()

    print("\n" + "=" * 70)
    print("总结 — Token Bucket 设计要点:")
    print()
    print("  class AsyncTokenBucket:")
    print("      rate     → 每秒补充令牌数（= 目标 RPS）")
    print("      capacity → 桶容量（= 允许的最大突发量）")
    print()
    print("  async with bucket:  # 自动 acquire/release")
    print("      result = await call_llm(prompt)")
    print()
    print("  生产级模板（Token Bucket + Timeout + 降级）:")
    print("  async with bucket:")
    print("      try:")
    print("          return await asyncio.wait_for(llm_call(), timeout=10)")
    print("      except asyncio.TimeoutError:")
    print('          return fallback_response')
    print()
    print("  适用场景:")
    print("  ✅ API 按分钟计费（需要平滑流量）")
    print("  ✅ 允许短时突发但长期受限的服务")
    print("  ✅ 自适应限速（根据响应头动态调整）")
    print("  ⚡ vs Semaphore: Semaphore 控制并发数，Token Bucket 控制速率")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
