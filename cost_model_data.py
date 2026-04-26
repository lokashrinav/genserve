import modal

app = modal.App("cost-model-profiler")

image = modal.Image.debian_slim().pip_install("diffusers", "torch", "transformers", "accelerate")

@app.function(gpu="H100", image=image, timeout=600)
def profile_step_latency(num_frames):
    import time
    from diffusers import WanPipeline
    
    step_times = []
    
    def timing_callback(pipe, step, timestep, kwargs):
        step_times.append(time.time())
        return kwargs
    
    pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers")    
    pipe.to("cuda")
    pipe("a cat playing piano", num_frames=num_frames, callback_on_step_end=timing_callback)
    
    latencies = [step_times[i] - step_times[i-1] for i in range(1, len(step_times))]
    return latencies

@app.local_entrypoint()
def main():
    results = profile_step_latency.remote(81)
    for i, t in enumerate(results):
        print(f"Step {i+1}: {t:.3f} seconds")