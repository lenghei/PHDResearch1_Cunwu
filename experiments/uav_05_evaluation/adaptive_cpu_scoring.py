"""Bound CPU scoring concurrency independently of the GPU producer."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import os

import psutil

GIB=2**30


@dataclass(frozen=True)
class Resources:
    available_bytes: int
    cpu_percent: float


def snapshot():
    return Resources(psutil.virtual_memory().available,psutil.cpu_percent(interval=None))


def scoring_limit(resources,active,pending,maximum=3):
    if maximum not in (2,3):
        raise ValueError("Expected two or three scoring slots.")
    if resources.available_bytes<8*GIB:
        return 0
    if (maximum==3 and active>=2 and pending>0 and resources.available_bytes>=14*GIB
            and resources.cpu_percent<=75):
        return 3
    return 2


def bootstrap_thread_limit(available_bytes,logical_cores=None,maximum=8,concurrent=3):
    cores=logical_cores or os.cpu_count() or 1
    if concurrent not in (2,3):
        raise ValueError("Unexpected scorer concurrency.")
    cpu=max(1,(cores-8)//concurrent)
    memory=max(1,int(available_bytes//GIB)-4)
    return min(maximum,cpu,memory)


class AdaptiveScoringPool:
    def __init__(self,score,collect,*,resources=snapshot,maximum=3,on_limit=None):
        if maximum not in (2,3):
            raise ValueError("Expected two or three scoring slots.")
        self.score=score
        self.collect=collect
        self.resources=resources
        self.maximum=maximum
        self.on_limit=on_limit
        self.pending=deque()
        self.active={}
        self.last_limit=None
        self.executor=ThreadPoolExecutor(max_workers=maximum)

    def pump(self,block=False):
        for future,job in list(self.active.items()):
            if future.done():
                del self.active[future]
                self.collect(future,*job)
        if block and self.active:
            wait(tuple(self.active),timeout=1,return_when=FIRST_COMPLETED)
            for future,job in list(self.active.items()):
                if future.done():
                    del self.active[future]
                    self.collect(future,*job)
        while self.pending:
            observed=self.resources()
            limit=scoring_limit(observed,len(self.active),len(self.pending),self.maximum)
            if limit!=self.last_limit:
                self.last_limit=limit
                if self.on_limit:
                    self.on_limit({"limit":limit,"active":len(self.active),"pending":len(self.pending),
                        "available_GiB":observed.available_bytes/GIB,"cpu_percent":observed.cpu_percent})
            if limit<=len(self.active):
                if not self.active and limit==0:
                    raise RuntimeError("CPU memory reserve below 8 GiB.")
                break
            job=self.pending.popleft()
            future=self.executor.submit(self.score,*job)
            self.active[future]=job

    def before_inference(self):
        self.pump()
        while self.pending or self.resources().available_bytes<8*GIB:
            if not self.active and not self.pending:
                raise RuntimeError("CPU memory reserve below 8 GiB.")
            self.pump(block=True)

    def enqueue(self,*job):
        self.pending.append(job)
        self.pump()

    def finish(self):
        while self.pending or self.active:
            self.pump(block=True)

    def __enter__(self):
        return self

    def __exit__(self,exc_type,exc,tb):
        try:
            if exc_type is None:
                self.finish()
        finally:
            self.executor.shutdown(wait=True,cancel_futures=exc_type is not None)
