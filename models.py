from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import time
import uuid


class JobStatus(Enum):
    QUEUED = "queued"
    RUNNING = "running"
    PREEMPTED = "preempted"
    COMPLETED = "completed"


@dataclass
class GenerationRequest:
    model_name: str
    prompt: str
    duration: int
    resolution: str
    request_id: str = field(default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}")
    arrived_at: float = field(default_factory=time.time)

    @property
    def num_frames(self):
        return max(1, self.duration * 16)

    @property
    def num_steps(self):
        return 50


@dataclass
class Job:
    request: GenerationRequest
    deadline: float
    total_steps: int = 50
    current_step: int = 0
    latent_state: Any = None
    status: JobStatus = JobStatus.QUEUED
    gpu_id: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None

    @property
    def remaining_steps(self):
        return self.total_steps - self.current_step

    @property
    def is_complete(self):
        return self.current_step >= self.total_steps
