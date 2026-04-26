import heapq
from models import Job, JobStatus, GenerationRequest
from cost_model import CostModel

SLO_MULTIPLIER = 2.0


class EDFPreemptiveScheduler:

    def __init__(self, cost_model):
        self.cost_model = cost_model
        self.pending = []
        self._seq = 0
        self.completed = {}

    def submit(self, request, now=None):
        if now is None:
            now = request.arrived_at
        est = self.cost_model.predict(request.resolution, request.num_frames, request.num_steps)
        deadline = now + est * SLO_MULTIPLIER
        job = Job(request=request, deadline=deadline, total_steps=request.num_steps)
        heapq.heappush(self.pending, (deadline, self._seq, job))
        self._seq += 1
        return job

    def assign_gpu(self, current_job=None):
        if current_job is None:
            if self.pending:
                _, _, job = heapq.heappop(self.pending)
                return job
            return None

        if self.pending and self.pending[0][0] < current_job.deadline:
            heapq.heappush(self.pending, (current_job.deadline, self._seq, current_job))
            self._seq += 1
            current_job.status = JobStatus.PREEMPTED
            _, _, job = heapq.heappop(self.pending)
            return job

        return current_job

    def mark_complete(self, job, now):
        job.completed_at = now
        job.status = JobStatus.COMPLETED
        self.completed[job.request.request_id] = job

    @property
    def has_pending(self):
        return bool(self.pending)


class FIFOScheduler:

    def __init__(self, cost_model):
        self.cost_model = cost_model
        self.pending = []
        self.completed = {}

    def submit(self, request, now=None):
        if now is None:
            now = request.arrived_at
        est = self.cost_model.predict(request.resolution, request.num_frames, request.num_steps)
        deadline = now + est * SLO_MULTIPLIER
        job = Job(request=request, deadline=deadline, total_steps=request.num_steps)
        self.pending.append(job)
        return job

    def assign_gpu(self, current_job=None):
        if current_job is not None:
            return current_job
        if self.pending:
            return self.pending.pop(0)
        return None

    def mark_complete(self, job, now):
        job.completed_at = now
        job.status = JobStatus.COMPLETED
        self.completed[job.request.request_id] = job

    @property
    def has_pending(self):
        return bool(self.pending)
