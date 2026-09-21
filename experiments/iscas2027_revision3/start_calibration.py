import subprocess
from pathlib import Path
BASE=Path(__file__).resolve().parent
(BASE/'results').mkdir(exist_ok=True)
try:
    subprocess.run(['python','prepare_shift_workload.py'],cwd=BASE,check=True)
    subprocess.run(['python','-u','run_case.py','--mode','calibrate','--split','calibration',
                    '--concurrency','8','--output-tokens','256','--interval','64',
                    '--name','math_calibration_v1'],cwd=BASE,check=True)
    (BASE/'results/calibration.exit').write_text('0\n')
except Exception:
    (BASE/'results/calibration.exit').write_text('1\n');raise
