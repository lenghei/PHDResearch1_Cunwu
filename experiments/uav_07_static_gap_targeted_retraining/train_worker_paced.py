"""Run the previous training worker with bounded, recorded cooling waits."""
import argparse
from pathlib import Path
from unittest.mock import patch

from train_worker import train
from thermal_pacing import wrap_factory

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--arm",required=True)
    a=p.parse_args()
    import trainer48
    with patch.object(trainer48,"trainer_factory",wrap_factory(trainer48.trainer_factory)):
        train(a.run.resolve(),a.arm)
