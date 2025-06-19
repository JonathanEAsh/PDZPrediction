Graph Attention Code
=====================
Script list:

gatv3.py - graph model, current set up for 3 GAT blocks + MLP

test_hyper.py - hyperparameter optimization in parallel - staggered submission to minimize graph read issues

FULL/gnn_probs.py - get binding probabilities of gnn for roc / performance stats

FULL/gnn_tsne.py - extract graph model embeddings and plot - color by activity

FULL/plot_roc.py - make roc curves

FULL/check_spearman .py - calculate correlation between validation and test set balanced accuracy

FULL/compare_graphs.py - plot best fit line between validation and test set balanced accuracy for all model types in ablation
