import matplotlib.pyplot as plt

def plot_pred_vs_actual(y_true, y_pred, out_path):
    plt.figure()
    plt.plot(range(len(y_true)), y_true, label='Actual')
    plt.plot(range(len(y_pred)), y_pred, label='Predicted')
    plt.xlabel('Sample Index')
    plt.ylabel('Resource Utilization')
    plt.title('Predicted vs Actual')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
