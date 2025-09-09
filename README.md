# Cloud Resource Utilization Prediction (Random Forest + Baselines)


## Quickstart
```bash
pip install -r requirements.txt
python scripts/train.py   --data data/borg_traces_subset_5k.csv   --target cycles_per_instruction   --test-size 0.2   --random-state 42
```
