"""Запуск заданий 4.1 (данные original) и 4.2: python run_all.py --step 0.1."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--step',type=float,default=.1)
args=parser.parse_args()
outputs=[]
for name in ['lr4_1','lr4_2']:
    r=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'code'/f'{name}.py'),'--step',str(args.step)],
                     capture_output=True,text=True,encoding='utf-8',check=True)
    print(r.stdout)
    outputs.append(r.stdout)
(ROOT/'results'/'all_results.txt').write_text('\n'.join(outputs),encoding='utf-8')
