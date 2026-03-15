for task in TASK_NAMES:
    y_true = np.array(all_labels[task])
    y_pred = np.array(all_predictions[task])
    print(f"{task}: n_true={y_true.size}, n_pred={y_pred.size}, unique_true={np.unique(y_true) if y_true.size>0 else '[]'}")
