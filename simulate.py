import heapq
import random
from models import GenerationRequest, Job, JobStatus
from cost_model import CostModel
from scheduler import EDFPreemptiveScheduler, FIFOScheduler, SLO_MULTIPLIER


def generate_workload(n, window, seed=42):
    rng = random.Random(seed)
    resolutions = ["480p", "480p", "480p", "720p", "720p", "1080p"]
    durations = [2, 3, 4, 5, 8]

    reqs = []
    for i in range(n):
        reqs.append(GenerationRequest(
            model_name="wan2.1",
            prompt=f"prompt_{i}",
            duration=rng.choice(durations),
            resolution=rng.choice(resolutions),
            request_id=f"req_{i:04d}",
            arrived_at=rng.uniform(0, window),
        ))
    return sorted(reqs, key=lambda r: r.arrived_at)


def generate_burst_workload(seed=42):
    rng = random.Random(seed)
    reqs = []
    idx = 0

    for i in range(12):
        reqs.append(GenerationRequest(
            model_name="wan2.1",
            prompt=f"heavy_{i}",
            duration=rng.choice([5, 8]),
            resolution=rng.choice(["720p", "1080p"]),
            request_id=f"req_{idx:04d}",
            arrived_at=rng.uniform(0, 5),
        ))
        idx += 1

    for i in range(20):
        reqs.append(GenerationRequest(
            model_name="wan2.1",
            prompt=f"light_{i}",
            duration=rng.choice([2, 3]),
            resolution="480p",
            request_id=f"req_{idx:04d}",
            arrived_at=rng.uniform(15, 30),
        ))
        idx += 1

    return sorted(reqs, key=lambda r: r.arrived_at)


def clone_workload(reqs):
    return [GenerationRequest(
        model_name=r.model_name, prompt=r.prompt, duration=r.duration,
        resolution=r.resolution, request_id=r.request_id, arrived_at=r.arrived_at,
    ) for r in reqs]


def simulate(scheduler, cost_model, workload, num_gpus):
    event_seq = 0
    events = []
    for req in workload:
        heapq.heappush(events, (req.arrived_at, event_seq, "arrival", req))
        event_seq += 1

    gpus = [None] * num_gpus
    preemption_count = 0

    def start_step(gpu_idx, job, now):
        nonlocal event_seq
        gpus[gpu_idx] = job
        job.gpu_id = f"gpu_{gpu_idx}"
        job.status = JobStatus.RUNNING
        if job.started_at is None:
            job.started_at = now
        lat = cost_model.predict_step(job.request.resolution, job.request.num_frames)
        heapq.heappush(events, (now + lat, event_seq, "step_done", gpu_idx))
        event_seq += 1

    while events:
        now, _, etype, data = heapq.heappop(events)

        if etype == "arrival":
            scheduler.submit(data, now)
            for i in range(num_gpus):
                if gpus[i] is None:
                    job = scheduler.assign_gpu(None)
                    if job:
                        start_step(i, job, now)
                    else:
                        break

        elif etype == "step_done":
            gpu_idx = data
            job = gpus[gpu_idx]
            if job is None:
                continue
            job.current_step += 1

            if job.is_complete:
                scheduler.mark_complete(job, now)
                gpus[gpu_idx] = None
                next_job = scheduler.assign_gpu(None)
                if next_job:
                    start_step(gpu_idx, next_job, now)
            else:
                prev = job
                next_job = scheduler.assign_gpu(job)
                if next_job is not prev:
                    preemption_count += 1
                start_step(gpu_idx, next_job, now)

    return scheduler.completed, preemption_count


def print_stats(completed, label, preemptions=0):
    if not completed:
        print(f"\n{label}: no completed jobs")
        return {}

    latencies = []
    violations = 0
    for job in completed.values():
        lat = job.completed_at - job.request.arrived_at
        latencies.append(lat)
        if job.completed_at > job.deadline:
            violations += 1

    latencies.sort()
    n = len(latencies)
    avg = sum(latencies) / n
    p50 = latencies[n // 2]
    p95 = latencies[int(n * 0.95)]
    p99 = latencies[int(n * 0.99)]
    slo_pct = (n - violations) / n * 100

    print(f"\n{'=' * 55}")
    print(f"  {label}")
    print(f"{'=' * 55}")
    print(f"  Completed:      {n}")
    print(f"  Avg latency:    {avg:.2f}s")
    print(f"  P50 latency:    {p50:.2f}s")
    print(f"  P95 latency:    {p95:.2f}s")
    print(f"  P99 latency:    {p99:.2f}s")
    print(f"  SLO compliance: {slo_pct:.1f}% ({n - violations}/{n})")
    if preemptions:
        print(f"  Preemptions:    {preemptions}")

    return {"avg": avg, "p50": p50, "p95": p95, "p99": p99,
            "slo": slo_pct, "violations": violations}


def run_comparison(label, workload, cost_model, num_gpus):
    print(f"\n{'#' * 55}")
    print(f"  {label}")
    print(f"{'#' * 55}")

    edf_sched = EDFPreemptiveScheduler(cost_model)
    edf_completed, edf_preemptions = simulate(edf_sched, cost_model, workload, num_gpus)
    edf = print_stats(edf_completed, "EDF + Step-Level Preemption", edf_preemptions)

    fifo_workload = clone_workload(workload)
    fifo_sched = FIFOScheduler(cost_model)
    fifo_completed, _ = simulate(fifo_sched, cost_model, fifo_workload, num_gpus)
    fifo = print_stats(fifo_completed, "FIFO Baseline")

    if edf and fifo:
        print(f"\n{'-' * 55}")
        print(f"  DELTA")
        print(f"{'-' * 55}")
        print(f"  Avg latency:    {(1 - edf['avg']/fifo['avg'])*100:+.1f}%")
        print(f"  P95 latency:    {(1 - edf['p95']/fifo['p95'])*100:+.1f}%")
        print(f"  P99 latency:    {(1 - edf['p99']/fifo['p99'])*100:+.1f}%")
        print(f"  SLO compliance: {edf['slo']:.1f}% vs {fifo['slo']:.1f}%")

    return edf, fifo


def main():
    cm = CostModel()

    light = generate_workload(15, 180.0, seed=7)
    run_comparison("Light Load: 15 reqs / 180s / 4 GPUs", light, cm, 4)

    moderate = generate_workload(40, 120.0, seed=42)
    run_comparison("Moderate Load: 40 reqs / 120s / 4 GPUs", moderate, cm, 4)

    burst = generate_burst_workload(seed=99)
    run_comparison("Burst: 12 heavy then 20 light / 4 GPUs", burst, cm, 4)

    heavy = generate_workload(100, 60.0, seed=42)
    run_comparison("Heavy Load: 100 reqs / 60s / 4 GPUs", heavy, cm, 4)


if __name__ == "__main__":
    main()
