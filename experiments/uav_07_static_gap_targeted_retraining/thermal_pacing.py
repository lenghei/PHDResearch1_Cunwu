"""Temperature-aware host pacing; training tensors and RNG are unchanged."""
import ctypes as c
import json
from pathlib import Path
from time import perf_counter,sleep

UUID="GPU-1dcc4d8e-3346-93c1-53db-f899d1f9efaf"
POLICY={"cooldown_trigger_C":82,"cooldown_release_C":78,"recent_seconds":2.0,
        "telemetry_max_age_seconds":2.0,"max_cooling_wait_seconds":90.0,
        "base_delay_seconds":.18,"warm_delay_seconds":.30,"hot_delay_seconds":.45,
        "hard_stop_C":90,"sustained_stop_C":87,"sustained_seconds":30}


def delay_for(temperature):
    return .18 if temperature<75 else .30 if temperature<80 else .45


def recent_telemetry(path,now):
    with path.open("rb") as f:
        size=f.seek(0,2);f.seek(max(0,size-16000))
        lines=f.read().splitlines()
    rows=[]
    for b in lines:
        try:row=json.loads(b)
        except (ValueError,UnicodeDecodeError):continue
        if row.get("uuid")==UUID and "temperature_C" in row and "monotonic_seconds" in row:
            rows.append(row)
    if not rows or now-rows[-1]["monotonic_seconds"]>POLICY["telemetry_max_age_seconds"]:
        raise RuntimeError("Pacing telemetry is missing or stale.")
    active=[r for r in rows if 0<=now-r["monotonic_seconds"]<=POLICY["recent_seconds"]]
    if not active:raise RuntimeError("Pacing telemetry has no recent samples.")
    return max(int(r["temperature_C"]) for r in active)


class Sensor:
    def __init__(self):
        self.lib=c.WinDLL("nvml.dll")
        self.call("nvmlInit_v2")
        self.handle=c.c_void_p()
        self.call("nvmlDeviceGetHandleByIndex_v2",0,c.byref(self.handle))
        uuid=c.create_string_buffer(96)
        self.call("nvmlDeviceGetUUID",self.handle,uuid,len(uuid))
        if uuid.value.decode("ascii")!=UUID:raise RuntimeError("Pacing GPU identity differs.")
    def call(self,name,*args):
        code=getattr(self.lib,name)(*args)
        if code:raise RuntimeError(f"{name}: NVML {code}")
    def read(self):
        value=c.c_uint();self.call("nvmlDeviceGetTemperature",self.handle,0,c.byref(value))
        return int(value.value)
    def close(self):
        self.call("nvmlShutdown")


class Pacer:
    def __init__(self,folder,sensor=None,clock=perf_counter,pause=sleep):
        self.folder=Path(folder)
        self.sensor=sensor or Sensor()
        self.clock=clock;self.pause=pause
        self.file=self.folder/"thermal_pacing.jsonl"
        self.count=0
        self.total=0.
    def log(self,**row):
        with self.file.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row)+"\n")
    def observe(self):
        direct=self.sensor.read()
        recent=recent_telemetry(self.folder/"gpu_telemetry.jsonl",self.clock())
        peak=max(direct,recent)
        if peak>=POLICY["hard_stop_C"]:
            self.log(event="THERMAL_HARD_STOP",direct_C=direct,recent_peak_C=recent)
            raise RuntimeError("Pacing observed 90C hard stop.")
        return direct,recent,peak
    def wait(self,phase):
        began=self.clock();self.count+=1
        direct,recent,peak=self.observe()
        beginning=peak
        self.pause(delay_for(peak))
        direct,recent,peak=self.observe()
        cooling=beginning>=82 or peak>=82
        if cooling:
            while peak>78:
                if self.clock()-began>=POLICY["max_cooling_wait_seconds"]:
                    self.log(event="COOLING_TIMEOUT",phase=phase,step=self.count,direct_C=direct,recent_peak_C=recent)
                    raise RuntimeError("Temperature did not return to the pacing release threshold.")
                self.pause(.25)
                direct,recent,peak=self.observe()
        elapsed=self.clock()-began;self.total+=elapsed
        self.log(event="PACING",phase=phase,step=self.count,initial_peak_C=beginning,
                 release_direct_C=direct,release_peak_C=peak,cooling=cooling,wait_seconds=elapsed,total_wait_seconds=self.total)
    def close(self):
        self.sensor.close()


def wrap_factory(factory):
    def make(plan,out):
        Parent=factory(plan,out)
        class Paced(Parent):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self._pacer=Pacer(out)
                self.add_callback("on_val_batch_end",self._cool_validation)
            def batch_end(self,trainer):
                super().batch_end(trainer)
                self._pacer.wait("train")
            def _cool_validation(self,validator):
                self._pacer.wait("val")
            def train(self):
                try:return super().train()
                finally:
                    self._pacer.close()
        return Paced
    return make
