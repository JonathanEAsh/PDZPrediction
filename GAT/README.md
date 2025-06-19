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

compile_results.py - compile model performances

To replicate our results:
===
TRAINING 

Ensure test set graphs are built beforehand

1 - Download structural database from our zenodo repository

2 - If you wish to parallelize the distance calculation, split the database into separate subdirectories of 1000 files each

3 - "python submit_dist_calc.py" - ensure that all paths are adjusted as necessary, but this script will loop through each subdirectory and submit 1 job per 1000 samples.

4 - "python concat_matrix.py" - combine all dataframes into one

5 - "python get_esm.py" - get ESM embedding averages

6 - "mkdir -p profaff_graphs/raw profaff_graphs/processed profaff_graphs_test/raw profaff_graphs_test/processed"

7 - "python make_e_graphs_knn.py" - graph creation

8 - "mkdir FULL/model_out FULL/saved_models_all loss_plots"

9 - "python test_hyper.py" - perform hyperparameter optimization

ANALYSIS

10 - "python compile_results.py"

11 - choose best model for use in gnn_probs.py and gnn_tsne.py
