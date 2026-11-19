"""Запустить все пять задач и сохранить полный текст результатов."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
output = ROOT/'results'
output.mkdir(exist_ok=True)
parts = []
for task in range(1,6):
    completed = subprocess.run([sys.executable,str(ROOT/'code'/f'lr3_{task}.py')],
                               capture_output=True,text=True,encoding='utf-8',check=True)
    text = completed.stdout
    print(text)
    parts.append(text)
    (output/f'lr3_{task}.txt').write_text(text,encoding='utf-8')
(output/'all_results.txt').write_text('\n\n'.join(parts),encoding='utf-8')
