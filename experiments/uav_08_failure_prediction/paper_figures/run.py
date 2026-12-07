"""Rebuild the paper figures from the public CSV tables only."""
import argparse
from pathlib import Path
from export_data import OUT
import plot_figures
import additional_figures
import publish_index
import normal_baseline
import p_rank_figures

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=OUT);a=p.parse_args()
    plot_figures.main(a.out)
    additional_figures.main(a.out,False)
    normal_baseline.main(a.out)
    p_rank_figures.main(a.out)
    publish_index.main(a.out)


