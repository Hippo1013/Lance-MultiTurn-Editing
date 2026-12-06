"""Whole-device NVML sampling, including the vLLM engine subprocess."""
import threading
import time


class DeviceSampler:
    def __init__(self,gpu,interval=.2):
        import pynvml
        pynvml.nvmlInit();self.nvml=pynvml
        self.handle=pynvml.nvmlDeviceGetHandleByIndex(gpu)
        self.interval=interval;self.samples=[];self.stop_event=threading.Event()
        self.thread=threading.Thread(target=self._run,daemon=True)
    def sample(self):
        self.samples.append(dict(time=time.time(),memory_bytes=int(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used),
            utilization=int(self.nvml.nvmlDeviceGetUtilizationRates(self.handle).gpu)))
    def _run(self):
        while not self.stop_event.is_set():
            self.sample();self.stop_event.wait(self.interval)
    def start(self):self.thread.start();return self
    def stop(self):
        self.stop_event.set();self.thread.join();self.sample()
        return dict(scope='whole assigned GPU including detector and vLLM subprocess',sampling_interval_seconds=self.interval,
            peak_gpu_memory_bytes=max(s['memory_bytes'] for s in self.samples),
            mean_gpu_utilization=sum(s['utilization'] for s in self.samples)/len(self.samples),samples=self.samples)
