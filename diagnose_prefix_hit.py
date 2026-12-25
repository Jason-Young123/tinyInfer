"""tinyInfer 单卡 BF16 + MXFP4 + flash，关闭 SD，隔离 Prefix Cache 命中的 TTFT。
放在项目根目录运行。无 --prompt 时按指定的剩余 token 数构造请求。
--prompt essay.txt 时使用 UI 默认 system prompt 和项目的 chat template。
每个长度均原样重放，产生 2 个 token，用第二个作为一次真正的 decode 对照。
不写模型或项目文件。--detail 额外用 CUDA Event 计时，可能扰动短算子。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import time


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=Path.home() / 'huggingface/Qwen3-4B-MXFP4')
    p.add_argument('--prompt', type=Path, help='UTF-8 文件，保留文件末尾换行')
    p.add_argument('--system', default='You are a helpful, concise assistant.')
    p.add_argument('--prefix', type=int, default=1280, help='合成测试共用的整页前缀长度')
    p.add_argument('--tails', type=int, nargs='+', default=[1, 2, 6, 7, 12, 16])
    p.add_argument('--block-size', type=int, default=16)
    p.add_argument('--budget', type=int, default=2048)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.75)
    p.add_argument('--idle', type=float, default=5.0, help='空闲对照秒数，0 跳过')
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--detail', action='store_true', help='额外测一轮热态命中，分组统计 CUDA Event')
    p.add_argument('--no-profiler', action='store_true', help='关闭项目 TimeProfiler 对照')
    a = p.parse_args()
    if a.block_size not in (16, 32, 64, 128, 256) or a.repeats < 1 or a.idle < 0:
        p.error('检查 block-size、repeats 和 idle')
    if not a.prompt and (a.prefix <= 0 or a.prefix % a.block_size or
                         not all(1 <= q <= a.block_size for q in a.tails)):
        p.error('prefix 必须是正的整页长度，每个 tail 应在 1 到 block-size 之间')
    return a


def detail(engine, torch, request):
    # 只统计命中后的第一步，各组不重叠。不在单层内部同步。
    marks, handles = {}, []
    def hook(module, name):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        end.record()
        marks.setdefault(name, []).append((start, end))
        handles.append(module.register_forward_pre_hook(lambda m, args: start.record()))
        handles.append(module.register_forward_hook(lambda m, args, out: end.record()))

    runner = engine.model_runner
    try:
        for layer in runner.model.model.layers:
            hook(layer.self_attn.qkv_proj, 'qkv')
            hook(layer.self_attn.attn, 'attention_with_store')
            hook(layer.self_attn.o_proj, 'o_proj')
            hook(layer.mlp, 'mlp')
        hook(runner.model.lm_head, 'lm_head')
        hook(runner.sampler, 'sampler')
        torch.cuda.synchronize()
        request('detail', only_first=True)
        torch.cuda.synchronize()
        print('  CUDA Event sums (ms):', ' '.join(
            f'{name}={sum(s.elapsed_time(e) for s,e in pairs):.3f}'
            for name,pairs in marks.items()), flush=True)
    finally:
        for handle in handles:
            handle.remove()


def replay(engine, a, torch, SamplingParams, TimeProfiler):
    # 与 UI 相同，在单独的工作线程中串行使用 engine。
    cfg = engine.config
    if a.prompt:
        text = a.prompt.read_text(encoding='utf-8')
        chat = engine.build_chat_prompt(text, a.system)
        cases = [engine.tokenizer.encode(chat, add_special_tokens=False)]
    else:
        cases = [[40] + [100 + i % 1024 for i in range(a.prefix + q - 1)] for q in a.tails]

    for ids in cases:
        n = len(ids)
        if not 1 <= n <= a.budget or n+2 > cfg.max_model_len:
            raise ValueError(f'需要单轮 Prefill，实际长度 {n}，请检查 --budget 与模型上限')
        if n+1 > cfg.num_kvcache_blocks * a.block_size:
            raise ValueError('KV 空间不足以容纳 Prompt 和一次 Decode')
        expected = (n-1)//a.block_size*a.block_size
        print(f'\nL={n}  expected_cached={expected}  expected_q={n-expected}', flush=True)
        def request(label, only_first=False):
            params = SamplingParams(max_tokens=1 if only_first else 2, ignore_eos=True,
                                    temperature=0.8, topk=100, greedy=False)
            engine.add_request(ids, params)
            items, _ = engine.step_with_updates()
            if len(items) != 1 or not items[0].is_prefill or not items[0].sample_after:
                raise RuntimeError('预期单请求 final prefill')
            item = items[0]
            seq = item.seq
            if not only_first:
                more, _ = engine.step_with_updates()
                if len(more) != 1 or more[0].is_prefill:
                    raise RuntimeError('预期一次 decode')
            if not engine.scheduler.is_finished():
                raise RuntimeError('请求未结束')
            if label != 'seed' and seq.num_cached_tokens != expected:
                raise RuntimeError(f'未命中预期前缀，实际 cached={seq.num_cached_tokens}，请检查容量/驱逐')
            ttft = (seq.first_token_time - seq.arrival_time)*1000
            queue = (seq.first_scheduled_time - seq.arrival_time)*1000
            d = None if only_first else (seq.output_token_times[1] - seq.output_token_times[0])*1000
            line = (f'{label:8s} cached={seq.num_cached_tokens:5d} q={item.num_tokens:4d} '
                    f'hit={seq.num_cached_tokens/n:7.2%} TTFT={ttft:8.2f} '
                    f'queue={queue:6.2f} scheduled_to_first={ttft-queue:8.2f}')
            if d is not None:
                line += f' token2_gap={d:7.2f}'
            print(line, flush=True)
            if TimeProfiler.PROFILER:
                TimeProfiler.drain_all()
            return ttft, d

        request('seed')  # 后续长度可能已命中之前种下的同一整页前缀
        request('repeat')
        hot = [request('hot') for _ in range(a.repeats)]
        print(f'  hot median TTFT={median(t for t,d in hot):.2f} ms, '
              f'token2_gap={median(d for t,d in hot):.2f} ms', flush=True)
        if a.idle:
            time.sleep(a.idle)
            request('idle')
            request('replay')
        if a.detail:
            detail(engine, torch, request)


def main():
    a = parse()
    import torch
    from tinyinfer import LLM, SamplingParams
    from tinyinfer.config import Config
    from tinyinfer.utils.profiler import TimeProfiler
    if not torch.cuda.is_available():
        raise SystemExit('需要已安装 tinyInfer 和 CUDA 的环境')
    if a.no_profiler:
        TimeProfiler.PROFILER = False
    cfg = Config(model=str(a.model.expanduser()), quantization='mxfp4', attention_backend='flash',
                 max_num_batched_tokens=a.budget, kvcache_block_size=a.block_size, max_num_seqs=1,
                 gpu_memory_utilization=a.gpu_memory_utilization, max_model_len=max(16384,a.budget+2),
                 speculative=False)
    engine = LLM(cfg, device='cuda', dtype=torch.bfloat16)
    print('CPU wall (ms). queue is included in TTFT. token2_gap is one interval, not mean TPOT.')
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(replay, engine, a, torch, SamplingParams, TimeProfiler).result()


if __name__ == '__main__':
    main()
