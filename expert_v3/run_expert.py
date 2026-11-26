"""Single-episode entry point. Explicit strategy selection prevents silent policy changes."""
import argparse,json
from pathlib import Path
from benchmark_full import one,ROOT


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--shape',choices=['T','S'],required=True)
    ap.add_argument('--strategy',choices=['baseline','v3'],default='v3')
    ap.add_argument('--seed',type=int,required=True);ap.add_argument('--angle',type=float,required=True)
    ap.add_argument('--max-steps',type=int,default=2000);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if not -180<=a.angle<=180:raise ValueError('angle must be in [-180,180]')
    if a.shape=='S':
        from t_aligned_adapter import build_model
        build_model(out/'s_model')
    row=one((a.shape,a.strategy,a.seed,a.angle,str(out),a.max_steps))
    if 'error' in row:raise RuntimeError(row['error'])


if __name__=='__main__':main()

