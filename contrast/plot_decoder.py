import pandas as pd
import matplotlib.pyplot as plt
import statistics
df=pd.read_csv('pdz_decoder.csv')
fr = []
for a in df['norm_distance']:
	fr.append(1-a)
print(statistics.median(fr))
df['seq_rec']=fr
fig, ax = plt.subplots(layout='constrained',figsize=(8,8))
plot = df['seq_rec'].hist(grid=False, bins=30, edgecolor='black')
plt.xlabel('Normalized PDZ Sequence Recovery', size=20)
plt.ylabel('Sample Count', size=20)
plt.title('ESM Sequence Recovery for Profaff PDZs')
plt.xticks(size=16)
plt.yticks(size=16)
#plt.savefig('esm_decoder_hist_pdz.png')
plt.show()

df=pd.read_csv('pep_decoder.csv')
fr = []
for a in df['norm_distance']:
	fr.append(1-a)
df['seq_rec']=fr
fig, ax = plt.subplots(layout='constrained',figsize=(8,8))
plot = df['seq_rec'].hist(grid=False, bins=30, edgecolor='black')
plt.xlabel('Normalized Peptide Sequence Recovery', size=20)
plt.ylabel('Sample Count', size=20)
plt.title('ESM Sequence Recovery for Profaff Peptides')
plt.xticks(size=16)
plt.yticks(size=16)
#plt.savefig('esm_decoder_hist_pep.png')
plt.show()
