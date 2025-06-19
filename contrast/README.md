Contrastive Learning Model
====
Script List:

analyze_negin_generated_pdzs.py - compares top 5 most similar generated PDZs to target peptide to real binding PDZ in validation set by sequence alignment, reads in designs from negin_pdz_generation_nr.csv / outputs to negin_pdz_generation_profaff_similarity_fullscore.csv

analyze_negin_generated_peps.py - same but for gen peps to target PDZs 

check_val_sets.py - check for data leakage.

cl_model_newload.py - contrastive model with dictionary batching

compile_classifier.py - compiles acc, diff, and ranking acc for all models into one file

compile_ranking.py - compile ranking acc into one fine for all models

compile_stats.py - collects statistics from model out includes hyperparameter info 

decoder.py - creates de novo peptides and pdzs by noising Esm embeddings - records number of muts from seed and scaling factor as well

decoder_for_model_ranking.py - similar, but uses test set (negin) pdzs and peptides as seeds - computes similarity between gen seq and target

extract_esm_embeddings.py - encode seqs w/ esm

filter_negin.py - remove any profaff matches from test set

filter_negin_redundant.py - drop duplicates from test set

get_pdz_interface.py - define interface of each PDZ as 30 closest indices to peptide for alignment w/ de novo designs

get_peps.py - get peptide seqs from profaff

get_spearman.py - measure correlation between ranking and difference metrics

get_test_set.py - assemble the 3 validation sets

monitor_classifier.py - monitor script for random forest

monitor_ranking.py - monitor ranking w/ all models saved

negin_sim_analysis.py - classify peptides from negin set based on similarity (50th percentile, compare w/ profaff nonbinders)

plot_decoder.py  - look at ESM decoder sequence recovery on profaff PDZs and peps

plot_distance_vs_noise.py - look at generated PDZ and peptide hamming distance from seed as function of noise factor

plot_generation_sim.py - make histograms of best alignments between generated PDZs and real PDZs

plot_roc.py - plot roc curve for negin preds

plot_similarities.py - plot histograms of positive and negative pairs for each model and dataset

plot_stats.py - make bar and violin plots of model performance metrics

similarity_ranking.py - compute ranking metrics for specified model

sort_stats.py - sort big csv by ranking acc mean on validation seto to find best model

test_hyper.py - model submission

testing_methods.py - get similarities between negin peps and profaff nb peps to pdzs that negin peps bind for selected modell

train_classifier.py - train random forest on similarities to predict binding for specified model

To replicate our results:
===
TRAINING

1 - "mkdir -p embed/pep embed/pdz"

2 - "python extract_esm_embeddings.py" - makes separate ESM embeddings for each unique PDZ and peptide in Profaff - point it to all relevant .fa files to fully encode datasets

3 - "mkdir saved_models model_out loss_plots sim_df"

4 - "python test_hyper.py" - perform hyperparameter optimization 

ANALYSIS

5 - "mkdir classifier_results ranking_results" - directories to store model analysis output

6 - "python compile_stats.py" - compiles similarity differences stored in model_out

7 - "python monitor_ranking.py" - monitors parallelization of ranking computation based on raw similarities in sim_df, stores in ranking_results

8 - "python compile_ranking.py" - compiles ranking accuracies stored in ranking_results

9 - "python monitor_classifier.py" - monitors parallelization of classifier performance trained on raw similarities in sim_df, stores in classifier_results

10 - "python compile_classifier.py" - compiles classifier results and combines them with ranking and difference data into a single dataframe to select best model

11 - "python testing_methods.py" - creates negin_sims.csv using the specified model, screening test set binder peptides and validation set nonbinder peptides for cosine similarity to target PDZs

12 - "python negin_sim_analysis.py" - sorts validation and test peptides by predicted similarity, assigns labels based on 50th percentile threshold for test set accuracy calculation

DESIGN

13 - "python decoder_for_model_ranking.py" - performs design as specified in paper for all samples in selected dataset, computing similarities between noised embeddings and targets

14 - "python analyze_negin_generated_pdzs/peptides.py" - performs sequences alignments for binder recovery protocol on pdz and peptide design set, respectively



