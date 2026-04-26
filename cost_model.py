class CostModel:

    BASE_STEP_LATENCY = 0.85
    BASE_FRAMES = 33
    BASE_PIXELS = 480 * 848

    RESOLUTION_DIMS = {
        "480p": (480, 848),
        "720p": (720, 1280),
        "1080p": (1080, 1920),
    }

    def _step_latency(self, resolution, num_frames):
        h, w = self.RESOLUTION_DIMS.get(resolution, (480, 848))
        res_scale = ((h * w) / self.BASE_PIXELS) ** 0.85
        frame_scale = (num_frames / self.BASE_FRAMES) ** 0.7
        return self.BASE_STEP_LATENCY * res_scale * frame_scale

    def predict(self, resolution, num_frames, num_steps):
        return self._step_latency(resolution, num_frames) * num_steps

    def predict_step(self, resolution, num_frames):
        return self._step_latency(resolution, num_frames)
