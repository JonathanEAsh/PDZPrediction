Graph Attention Code
=====================
Script list:

gatv3.py - graph model, current set up for 3 GAT blocks + MLP

test_hyper.py - hyperparameter optimization in parallel - staggered submission to minimize graph read issues

FULL/gnn_probs.py - get binding probabilities of gnn for roc / performance stats

FULL/gnn_tsne.py - extract graph model embeddings and plot - color by activity

FULL/plot_roc.py - make roc curves

FULL/check_spearman.py - calculate correlation between validation and test set balanced accuracy

FULL/compare_graphs.py - plot best fit line between validation and test set balanced accuracy for all model types in ablation

FULL/extract_esm_embeddings_for_tsne.py - ESM embedding extraction followed by TSNE as baseline for dimensionality reduction plots

get_dist_and_e.py - Calculate CA distance and interaction energies for graph creation

get_esm.py - Compute averages of each slice of the ESM matrix for all samples for graph creation

get_interface_indices.py - Find indices corresponding to 30 closest PDZ residues to peptide for graph creation

joey_utils.py - Utility PyRosetta wrapper

make_e_graphs_knn.py - Assemble graph datasets

run_dist_calc.sh -Used for parallelizing distance calculations 

submit_dist_calc.py - Monitors parallelization of distance calculations using run_dist_calc.sh and get_dist_and_e.py

concat_matrix.py - Combines all distance and energy data into one csv for graph creation
