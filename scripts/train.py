import argparse, json, os
import pandas as pd
from sklearn.model_selection import train_test_split
from joblib import dump

from src.data import load_dataset, preprocess
from src.models import get_models
from src.evaluate import compute_metrics
from src.plot import plot_pred_vs_actual

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--target', required=True)
    p.add_argument('--id-cols', nargs='*', default=None)
    p.add_argument('--test-size', type=float, default=0.2)
    p.add_argument('--random-state', type=int, default=42)
    p.add_argument('--outdir', default='outputs')
    p.add_argument('--figdir', default='figures')
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)

    df = load_dataset(args.data)
    X, y, _, _ = preprocess(df, target=args.target, id_cols=args.id_cols)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=args.test_size, random_state=args.random_state)

    results = {}
    best_name, best_score = None, -1e9

    for name, model in get_models(random_state=args.random_state).items():
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        metrics = compute_metrics(yte, pred)
        results[name] = metrics
        if metrics['R2'] > best_score:
            best_name, best_score = name, metrics['R2']
            dump(model, os.path.join(args.outdir, 'model.joblib'))
            pd.DataFrame({'y_true': yte.values, 'y_pred': pred}).to_csv(os.path.join(args.outdir, 'predictions.csv'), index=False)
            plot_pred_vs_actual(yte.values, pred, os.path.join(args.figdir, 'pred_vs_actual.png'))

    with open(os.path.join(args.outdir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print('Results:\n', json.dumps(results, indent=2))
    print('Best model:', best_name, 'R2=', best_score)

if __name__ == '__main__':
    main()
