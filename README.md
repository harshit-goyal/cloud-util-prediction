
---

## Data
- A **5,000-row subset** of the uploaded Kaggle dataset is included for quick runs:
  - `data/borg_traces_subset_5k.csv`
- To run on your full dataset, pass `--data <path-to-your-full-csv>`.

## Train commands (subset example)
```bash
python scripts/train.py   --data data/borg_traces_subset_5k.csv   --target cycles_per_instruction   --test-size 0.2   --random-state 42
```

## Upload to GitHub (two options)

### Option A: Using GitHub CLI (recommended)
```bash
# From repo root
git init
git add .
git commit -m "Initial commit: RF baseline + subset data"
gh repo create cloud-util-prediction --public --source . --remote origin --push
# If the repo already exists:
# git remote add origin https://github.com/<your-username>/cloud-util-prediction.git
# git push -u origin main
```

### Option B: Using HTTPS remote (without GitHub CLI)
```bash
git init
git add .
git commit -m "Initial commit: RF baseline + subset data"
git branch -M main
git remote add origin https://github.com/<your-username>/cloud-util-prediction.git
git push -u origin main
```

### (Optional) Large files
If you decide to track the full dataset:
```bash
git lfs install
git lfs track "*.csv"
git add .gitattributes
git add data/your_full_dataset.csv
git commit -m "Add full dataset with Git LFS"
git push
```
