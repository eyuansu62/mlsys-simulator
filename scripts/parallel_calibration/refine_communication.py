"""Predeclared larger-sample repeat for the two noisy collective groups.

Keeps v1 intact. v2 uses 100 retained samples/size and 20 warmups; the model is
again frozen before a fresh validation process. No validation samples enter fit.
"""
from pathlib import Path
import comm_study
import stage_study

comm_study.ROOT=Path('/work/communication-refinement')
comm_study.GROUPS=[(0,1,2,3),tuple(range(8))]
comm_study.ITERATIONS=100
comm_study.WARMUP=20
if __name__=='__main__':
    # Initial TP8 acquisition hit the pre-existing TP<=4 configuration guard.
    # Reacquire with the explicitly extended, tested TP8 implementation.
    stage_study.ROOT=Path('/work/stage-retry')
    stage_study.LAYOUTS=[('tp8',8,1,list(range(8)))]
    stage_study.main()
    comm_study.main()
