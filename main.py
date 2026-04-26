import asyncio
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from models import GenerationRequest, Job, JobStatus
from cost_model import CostModel
from scheduler import EDFPreemptiveScheduler

NUM_GPUS = 4

cost_model = CostModel()
scheduler = EDFPreemptiveScheduler(cost_model)
gpu_jobs: list = [None] * NUM_GPUS
completion_events: dict = {}
_loop_task = None


class GenRequest(BaseModel):
    model_name: str = "wan2.1"
    prompt: str
    duration: int
    resolution: str = "480p"


async def scheduling_loop():
    while True:
        did_work = False

        for i in range(NUM_GPUS):
            job = gpu_jobs[i]
            if job and job.is_complete:
                scheduler.mark_complete(job, time.time())
                gpu_jobs[i] = None
                ev = completion_events.pop(job.request.request_id, None)
                if ev:
                    ev.set()
                did_work = True

        for i in range(NUM_GPUS):
            current = gpu_jobs[i]
            next_job = scheduler.assign_gpu(current)

            if next_job is None and current is None:
                continue

            gpu_jobs[i] = next_job
            if next_job and next_job.started_at is None:
                next_job.started_at = time.time()
            if next_job:
                next_job.status = JobStatus.RUNNING
                did_work = True

        for i in range(NUM_GPUS):
            if gpu_jobs[i] and not gpu_jobs[i].is_complete:
                gpu_jobs[i].current_step += 1
                did_work = True

        if not did_work and not scheduler.has_pending:
            if all(j is None for j in gpu_jobs):
                break

        await asyncio.sleep(0.01)


async def ensure_scheduler():
    global _loop_task
    if _loop_task is None or _loop_task.done():
        _loop_task = asyncio.create_task(scheduling_loop())


app = FastAPI(title="GenServe")


@app.post("/generate")
async def generate(req: GenRequest):
    request = GenerationRequest(
        model_name=req.model_name,
        prompt=req.prompt,
        duration=req.duration,
        resolution=req.resolution,
    )
    scheduler.submit(request)
    est = cost_model.predict(request.resolution, request.num_frames, request.num_steps)
    completion_events[request.request_id] = asyncio.Event()
    await ensure_scheduler()
    return {
        "request_id": request.request_id,
        "status": "queued",
        "estimated_time": round(est, 2),
    }


@app.get("/status/{request_id}")
async def status(request_id: str):
    if request_id in scheduler.completed:
        job = scheduler.completed[request_id]
        return {
            "request_id": request_id,
            "status": "completed",
            "progress": 1.0,
            "latency": round(job.completed_at - job.request.arrived_at, 3),
        }

    for j in gpu_jobs:
        if j and j.request.request_id == request_id:
            return {
                "request_id": request_id,
                "status": "running",
                "progress": round(j.current_step / j.total_steps, 3),
            }

    for dl, seq, j in scheduler.pending:
        if j.request.request_id == request_id:
            return {
                "request_id": request_id,
                "status": j.status.value,
                "progress": round(j.current_step / j.total_steps, 3),
            }

    raise HTTPException(404, "request not found")


@app.get("/await/{request_id}")
async def await_result(request_id: str):
    if request_id in scheduler.completed:
        job = scheduler.completed[request_id]
        return {
            "request_id": request_id,
            "status": "completed",
            "latency": round(job.completed_at - job.request.arrived_at, 3),
        }
    ev = completion_events.get(request_id)
    if not ev:
        raise HTTPException(404, "request not found")
    await ev.wait()
    job = scheduler.completed[request_id]
    return {
        "request_id": request_id,
        "status": "completed",
        "latency": round(job.completed_at - job.request.arrived_at, 3),
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "gpus": NUM_GPUS,
        "active": sum(1 for j in gpu_jobs if j),
        "queued": len(scheduler.pending),
        "completed": len(scheduler.completed),
    }


@app.get("/metrics")
async def metrics():
    if not scheduler.completed:
        return {"completed": 0}
    lats = []
    violations = 0
    for j in scheduler.completed.values():
        lats.append(j.completed_at - j.request.arrived_at)
        if j.completed_at > j.deadline:
            violations += 1
    lats.sort()
    n = len(lats)
    return {
        "completed": n,
        "avg_latency": round(sum(lats) / n, 3),
        "p50": round(lats[n // 2], 3),
        "p95": round(lats[int(n * 0.95)], 3),
        "slo_compliance": round((n - violations) / n * 100, 1),
    }
