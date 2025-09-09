# Cloud Resource Utilization Prediction (Random Forest + Baselines)

Production-ready, **GitHub-friendly** code for the paper (AICompS 2025, Track 2.1).

## Quickstart
```bash
pip install -r requirements.txt
python scripts/train.py   --data data/borg_traces_subset_5k.csv   --target cycles_per_instruction   --test-size 0.2   --random-state 42
```
