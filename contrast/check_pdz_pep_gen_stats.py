import pandas as pd
import statistics
df = pd.read_csv('negin_pdz_generation_profaff_similarity.csv')
print('PDZ')
print(statistics.mean(df['top_blosum_score']))
print(statistics.median(df['top_blosum_score']))
print(statistics.stdev(df['top_blosum_score']))
print(max(df['top_blosum_score']))
df = pd.read_csv('negin_peptide_generation_profaff_similarity.csv')
print('PBM')
print(statistics.mean(df['top_blosum_score']))
print(statistics.median(df['top_blosum_score']))
print(statistics.stdev(df['top_blosum_score']))
print(max(df['top_blosum_score']))
