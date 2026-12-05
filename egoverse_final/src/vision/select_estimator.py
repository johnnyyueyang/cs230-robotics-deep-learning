"""Freeze a visual estimator by calibration validation before opening test images."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'results/vision'
direct=json.loads((out/'validation.json').read_text())['validation']
scores={'cnn': [direct[f'cnn_{i}']['mean_mm'] for i in range(3)],'heatmap': [json.loads((out/f'heatmap_validation_seed{i}.json').read_text())['validation']['mean_mm'] for i in range(3)]}
family=min(scores,key=lambda name:np.mean(scores[name]))
file=out/('locator_seed0.pt' if family=='cnn' else 'heatmap_seed0.pt')
record=dict(method=family+'_0',reason='Compare the two neural architectures by mean validation Euclidean error across three prespecified seeds, use seed 0 for robot trials.',validation_by_seed_mm=scores,checkpoint=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),training='Corrected calibration set, twelve zero-time renders per scene.')
(out/'deployment_choice.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
