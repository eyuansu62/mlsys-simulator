"""Independent larger-payload coverage for Qwen4B B8 x 1024 prefill PP."""
from pathlib import Path
import comm_study

comm_study.ROOT=Path('/work/communication-extension')
comm_study.SIZES=[16777216,20971520,33554432,41943040,67108864]
comm_study.ITERATIONS=20
comm_study.WARMUP=10
if __name__=='__main__':
    comm_study.main()
