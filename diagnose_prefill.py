"""tinyInfer 2026-12-25 独立 Prefill 诊断。放在工程根目录，关闭原 UI 后运行。
python diagnose_prefill.py --model ~/huggingface/Qwen3-4B-MXFP4 --quantization mxfp4
python diagnose_prefill.py --model ~/huggingface/Qwen3-4B --quantization none
只测 backbone 和独立算子，不修改模型、不生成文本、不改 GPU 功率或频率。
输出 CSV 内 slot 和 layer 从 0 开始。SMI 采样时间是主机收到数据的时刻，只用于粗略关联。
"""
import argparse
import csv
import os
from pathlib import Path
import shutil
import statistics as stats
import subprocess
import threading
import time
from contextlib import contextmanager


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path)
    p.add_argument('--quantization', choices=['none', 'mxfp4'], default='mxfp4')
    p.add_argument('--tokens', type=int, default=1280, help='每轮固定的实际 token 数')
    p.add_argument('--block-size', type=int, default=16)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.75)
    p.add_argument('--idle', type=float, default=5.0, help='冷组前空闲秒数')
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--out', type=Path)
    p.add_argument('--no-smi', action='store_true')
    p.add_argument('--smi-id', default='0', help='nvidia-smi 物理 GPU 编号')
    p.add_argument('--nvtx', action='store_true', help='为 Nsight Systems 标记每个实验')
    a = p.parse_args()
    if a.tokens < 17 or a.rounds < 1 or a.idle < 0 or a.block_size not in (16,32,64,128,256):
        p.error('需要 tokens >= 17、rounds >= 1、idle >= 0 和受支持的页长')
    if not 0 < a.gpu_memory_utilization <= 1:
        p.error('gpu-memory-utilization 需在 (0,1] 内')
    if not a.model:
        a.model = Path.home() / 'huggingface' / ('Qwen3-4B-MXFP4' if a.quantization=='mxfp4' else 'Qwen3-4B')
    a.model = a.model.expanduser().resolve()
    if not a.model.is_dir():
        p.error(f'请指定本地权重目录 --model，未找到 {a.model}')
    a.out = a.out or Path(time.strftime('prefill_diag_%Y%m%d_%H%M%S') + f'_{os.getpid()}')
    return a


@contextmanager
def monitor(a):
    exe = shutil.which('nvidia-smi')
    if a.no_smi or not exe:
        print('SMI 监控已关闭或不可用。')
        yield
        return
    fields = 'timestamp,index,pstate,clocks.current.sm,clocks.current.memory,power.draw'
    cmd = [exe, '-i', a.smi_id, '--query-gpu='+fields, '--format=csv,noheader,nounits', '-lms', '25']
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    except OSError as error:
        print('SMI 无法启动', error)
        yield
        return
    def collect():
        with (a.out/'clocks.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['host_ns','smi_time','gpu','pstate','sm_mhz','mem_mhz','power_w'])
            for line in proc.stdout:
                parts = [p.strip() for p in line.strip().split(',')]
                if len(parts)==6:
                    w.writerow([time.time_ns(),*parts])
                    f.flush()
                elif line.strip():
                    print('SMI:',line.strip())
    th = threading.Thread(target=collect,daemon=True)
    th.start()
    try:
        yield
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        th.join(timeout=2)


def summary(xs):
    # 1.8x 是观察用阈值，非硬件判据。
    tail = stats.median(xs[-min(16,len(xs)//2 or 1):])
    n = 0
    for x in xs:
        if x <= 1.8 * tail:
            break
        n += 1
    return stats.median(xs[:4]),tail,n


def clock_summary(out):
    # 只比较各轮开头和结尾的采样值，不把 SMI 时间戳当成逐层硬件计数器。
    path = out/'clocks.csv'
    if not path.exists():
        return
    clocks = []
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                clocks.append((int(row['host_ns']),float(row['sm_mhz'])))
            except (ValueError, TypeError):
                continue
    if not clocks:
        print("没有有效 SM 频率数据。WSL 下可从 Windows 端另采。")
        return
    print('主机接收时间粗对齐的 SM MHz，前/后各最多 90 ms。短窗口和缓存读数不宜作定论。')
    with (out/'runs.csv').open() as f:
        for row in csv.DictReader(f):
            lo,hi = int(row['host_start_ns']),int(row['host_end_ns'])
            delta = min(90_000_000,(hi-lo)//2)
            early = [v for t,v in clocks if lo<=t<lo+delta]
            late = [v for t,v in clocks if hi-delta<=t<hi]
            if early and late:
                print(row['round'],row['case'],row['state'],stats.median(early),'->',stats.median(late))


def main(a):
    import torch
    from tinyinfer.config import Config
    from tinyinfer.engine.model_runner import ModelRunner
    from tinyinfer.utils.context import set_context, reset_context
    from tinyinfer.utils.extension import load_extension
    from tinyinfer.utils.profiler import TimeProfiler
    from tinyinfer.models import qwen3
    if not torch.cuda.is_available():
        raise SystemExit('需要在可运行 tinyInfer 的 CUDA 环境执行')
    a.out.mkdir(parents=True,exist_ok=False)
    print('输出目录',a.out.resolve(),flush=True)
    print(torch.cuda.get_device_name(), torch.__version__, load_extension().__file__,flush=True)
    print(vars(a),flush=True)
    torch.manual_seed(123)
    m = a.tokens
    cfg = Config(model=str(a.model), max_num_batched_tokens=max(2048,m), max_num_seqs=1,
                 max_model_len=max(4096,m), attention_backend='flash', kvcache_block_size=a.block_size,
                 quantization=None if a.quantization=='none' else a.quantization,
                 gpu_memory_utilization=a.gpu_memory_utilization, speculative=False)
    old = TimeProfiler.PROFILER
    TimeProfiler.PROFILER = False
    runner = ModelRunner(cfg, device='cuda', dtype=torch.bfloat16)
    model = runner.model
    layers = list(model.model.layers)
    L = len(layers)
    ids = list(range(L))
    needed = (m+a.block_size-1)//a.block_size
    if runner.kv_cache.num_blocks < needed or cfg.max_model_len < m:
        raise SystemExit('上下文或 KV 空间不足，减小 --tokens')
    print('layers',L,'M',m,'mode',layers[0].mlp.quantization,'blocks',runner.kv_cache.num_blocks)
    stream = torch.cuda.current_stream()
    prof = qwen3._MLP_PREFILL_PROFILER
    assert prof.registered and prof.enabled and prof.cycle==1, '请保持源码中 TimeProfiler 和 MLP Prefill 逐层采样开启'
    with torch.inference_mode():
        tokens = torch.randint(0, int(cfg.hf_config.vocab_size), (m,), device='cuda')
        pos = torch.arange(m, device='cuda')
        table = torch.arange(needed, device='cuda', dtype=torch.int32).unsqueeze(0)
        h = cfg.hf_config.hidden_size
        x = torch.randn((m,h),device='cuda',dtype=torch.bfloat16)
        b = torch.randn((h,h),device='cuda',dtype=x.dtype)
        y = torch.empty_like(x)
        set_context(context_lens=[m], cu_seqlens_q=[0,m], slot_mapping=pos, block_tables=table)
        def event():
            e = torch.cuda.Event(enable_timing=True)
            e.record(stream)  # 在测试开始前创建底层 Event
            return e
        t0,t1 = event(),event()
        ev = [[event() for _ in range(4)] for _ in ids]
        def hook(e):
            def record(*unused):
                e.record(stream)
            return record
        def attach():
            handles = []
            for layer,(start,before,after,end) in zip(layers,ev):
                handles.extend([layer.register_forward_pre_hook(hook(start)),
                                layer.mlp.register_forward_pre_hook(hook(before)),
                                layer.mlp.register_forward_hook(hook(after)),
                                layer.register_forward_hook(hook(end))])
            return handles
        def mm():
            torch.mm(x,b,out=y)
        # 初始化所有路径；各轮重新覆盖同一批 KV 槽，不经过 Prefix Cache 查找。
        model(tokens,pos)
        for _ in range(8):
            mm()
        stream.synchronize()
        # 对照使用 torch.mm，不访问任何 tinyInfer MLP 权重。
        repeats = 12
        with (a.out/'layers.csv').open('w',newline='') as lf, (a.out/'runs.csv').open('w',newline='') as rf, monitor(a):
            w,wr = csv.writer(lf),csv.writer(rf)
            w.writerow(['round','case','state','slot','weight_layer','offset_ms','end_ms','mlp_or_mm_ms',
                        'layer_ms','project_mlp_ms','project_cpu_ms','mm_repeats'])
            wr.writerow(['round','case','state','host_start_ns','host_end_ns','stream_ms','wall_ms',
                         'first4_median_ms','last_median_ms','prefix_above_1.8x'])
            def run(r,kind,state):
                order = ids[::-1] if kind=='reverse' else ([0]*L if kind=='same' else ids)
                full = kind.startswith('full')
                outer = kind=='full_outer'
                TimeProfiler.PROFILER = kind=='full_on'
                before_count = prof.sample_count
                if state=='idle':
                    stream.synchronize()
                    time.sleep(a.idle)
                if a.nvtx:
                    torch.cuda.nvtx.range_push(f'{r}/{kind}/{state}')
                start_ns = time.time_ns()
                start_cpu = time.perf_counter()
                t0.record(stream)
                if full:
                    model(tokens,pos)
                else:
                    for slot,idx in enumerate(order):
                        ev[slot][1].record(stream)
                        if kind=='torch_mm':
                            for _ in range(repeats):
                                mm()
                        else:
                            layers[idx].mlp(x)
                        ev[slot][2].record(stream)
                t1.record(stream)
                t1.synchronize()  # 每轮一次。层间无同步、打印、item 或 D2H。
                wall = (time.perf_counter()-start_cpu)*1000
                stop_ns = time.time_ns()
                if a.nvtx:
                    torch.cuda.nvtx.range_pop()
                total = t0.elapsed_time(t1)
                samples = []
                if TimeProfiler.PROFILER:
                    TimeProfiler.drain_all()
                    if prof.sample_count-before_count != L:
                        raise RuntimeError('MLP 采样数量和层数不一致，请检查 cycle 与本地版本')
                    samples = list(prof.data_list)[-L:]
                xs = []
                if not outer:
                    for slot,idx in enumerate(order):
                        p,u,v,q = ev[slot]
                        op = u.elapsed_time(v)
                        xs.append(op)
                        cpu,gpu = samples[slot] if samples else ('','')
                        w.writerow([r,kind,state,slot,'' if kind=='torch_mm' else idx,
                                    t0.elapsed_time(u),t0.elapsed_time(v),op,p.elapsed_time(q) if full else '',
                                    gpu,cpu,repeats if kind=='torch_mm' else ''])
                first,last,n = summary(xs) if xs else ('','','')
                wr.writerow([r,kind,state,start_ns,stop_ns,total,wall,first,last,n])
                desc = f'first4={first:.3f} tail={last:.3f} ratio={first/max(last,1e-9):.2f} prefix={n}' if xs else ''
                if samples:
                    desc += '  project_vs_hook_median_abs_ms=%.4f' % stats.median(abs(v-g) for v,(_,g) in zip(xs,samples))
                return f'{r} {kind:11} {state:4} GPU={total:7.2f} wall={wall:7.2f} ms  {desc}'
            try:
                for r in range(1,a.rounds+1):
                    kinds = ['full_on','full_off','full_outer','reverse','same','torch_mm']
                    for kind in (kinds if r%2 else kinds[::-1]):
                        handles = attach() if kind in ('full_on','full_off') else []
                        try:
                            cold = run(r,kind,'idle')
                            hot = run(r,kind,'hot')
                        finally:
                            for handle in handles:
                                handle.remove()
                        print(cold,hot,sep='\n',flush=True)
                        lf.flush()
                        rf.flush()
            finally:
                reset_context()
                TimeProfiler.PROFILER = old
    clock_summary(a.out)
    print('full_on/off 均有独立事件，full_outer 仅测整轮。same 重复第 0 层，reverse 按倒序单独跑 MLP。')
    print('torch_mm 每个采样点统计',repeats,'次相同的 torch.mm。只在同一 case 内比较前后比值。')


if __name__=='__main__':
    main(arguments())
