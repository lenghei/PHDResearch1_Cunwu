"""Resource-admission and queue tests for the adaptive scoring pool."""
import threading
from adaptive_cpu_scoring import AdaptiveScoringPool,Resources,GIB,scoring_limit,bootstrap_thread_limit


def test_admission():
    assert scoring_limit(Resources(18*GIB,10),2,1)==3
    assert scoring_limit(Resources(13*GIB,10),2,1)==2
    assert scoring_limit(Resources(18*GIB,85),2,1)==2
    assert scoring_limit(Resources(7*GIB,10),2,1)==0
    assert scoring_limit(Resources(18*GIB,10),2,1,2)==2
    assert bootstrap_thread_limit(18*GIB,32,8,3)==8
    assert bootstrap_thread_limit(6*GIB,32,8,3)==2


def test_third_slot_only_with_headroom():
    available=[13*GIB]
    gate=threading.Event()
    seen=[]
    done=[]
    def work(i):
        seen.append(i)
        assert gate.wait(10)
        return i
    def collect(future,i):
        assert future.result()==i
        done.append(i)
    with AdaptiveScoringPool(work,collect,resources=lambda:Resources(available[0],10)) as pool:
        for i in (1,2,3):
            pool.enqueue(i)
        assert len(pool.active)==2 and len(pool.pending)==1
        available[0]=16*GIB
        pool.pump()
        assert len(pool.active)==3 and not pool.pending
        available[0]=10*GIB
        pool.enqueue(4)
        assert len(pool.active)==3 and len(pool.pending)==1
        gate.set()
    assert sorted(seen)==sorted(done)==[1,2,3,4]


def test_reject_low_memory():
    with AdaptiveScoringPool(lambda i:i,lambda f,i:f.result(),resources=lambda:Resources(7*GIB,1)) as pool:
        try:
            pool.enqueue(1)
        except RuntimeError:
            pool.pending.clear()
        else:
            raise AssertionError("Unsafe admission accepted")


if __name__=="__main__":
    test_admission()
    test_third_slot_only_with_headroom()
    test_reject_low_memory()
    print("PASS: 3 adaptive scheduling tests")
