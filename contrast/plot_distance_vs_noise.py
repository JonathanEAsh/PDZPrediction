import pandas as pd
import matplotlib.pyplot as plt

#PEPTIDE
# df=pd.read_csv('peptide_generation.csv')
# md={0.00:[],0.01:[],0.02:[],0.03:[],0.04:[]}
# for a, b in zip(df['blosum_score_last4'], df['noise_factor']):
# 	md[b].append(a/4)
# fig, ax = plt.subplots(ncols=2, nrows=2, figsize=(10,10))
# ax[0][0].boxplot(md.values())
# ax[0][1].violinplot(md.values())
# for a in ax[0]:
# 	a.set_xticks(ticks = [1, 2, 3, 4, 5], labels=md.keys())
# 	a.set_xlabel('noise_factor')
# 	a.set_ylabel('percent_mutated_last4')
# 	a.set_title('peptide hamming distance vs noise factor')

# #PDZ
# df=pd.read_csv('pdz_generation.csv')
# md={0.00:[],0.01:[],0.02:[],0.03:[],0.04:[]}
# for a, b in zip(df['norm_blosum_score'], df['noise_factor']):
# 	md[b].append(a)
# ax[1][0].boxplot(md.values())
# ax[1][1].violinplot(md.values())
# for a in ax[1]:
# 	a.set_xticks(ticks = [1, 2, 3, 4, 5], labels=md.keys())
# 	a.set_xlabel('noise_factor')
# 	a.set_ylabel('percent_mutated')
# 	a.set_title('pdz hamming distance vs noise factor')
# #plt.savefig('seq_generation_hamming_vs_noise_factor.png')
# plt.show()

#PEPTIDE
fig, ax = plt.subplots(ncols=2, nrows=2, figsize=(10,10),layout='constrained')

df=pd.read_csv('peptide_generation_new.csv')
md={0.00:[],0.01:[],0.02:[],0.03:[],0.04:[]}
for a, b in zip(df['avg_blosum_score'], df['noise_factor']):
	md[b].append(a)
vp = ax[0][0].violinplot(md.values(), showmedians=True)
vp['cmedians'].set_color('red')
ax[0][0].set_ylim((-4,10))
ax[0][0].set_yticks([-3,0,3,6,9])
ax[0][0].set_yticklabels([-3,0,3,6,9],fontsize=18)
ax[0][0].set_xticks([])
ax[0][0].set_xticklabels([])
#ax[0][0].set_xticks(ticks = [1, 2, 3, 4, 5], labels=md.keys())
#ax[0][0].set_xlabel('noise_factor')
ax[0][0].set_ylabel('Average Blosum Score',fontsize=22)
ax[0][0].set_title('Peptide ESM Perturbation',fontsize=22)

md={0.00:[],0.01:[],0.02:[],0.03:[],0.04:[]}
for a, b in zip([1-x for x in df['avg_hamming_distance']], df['noise_factor']):
	md[b].append(a)
vp = ax[1][0].violinplot(md.values(), showmedians=True)
vp['cmedians'].set_color('red')
ax[1][0].set_xticks(ticks = [1, 2, 3, 4, 5], labels=md.keys(),fontsize=18)
ax[1][0].set_ylim((-0.1,1.1))
ax[1][0].set_yticks([0,0.5,1])
ax[1][0].set_yticklabels([0,0.5,1],fontsize=18)

#ax[0][1].set_xlabel('noise_factor')
ax[1][0].set_ylabel('Sequence Recovery',fontsize=22)
#ax[1][0].set_title('peptide distance vs noise factor')
ax[1][0].set_xlabel('Noise Factor', size=22)
#PDZ
df=pd.read_csv('pdz_generation_new.csv')
md={0.00:[],0.01:[],0.02:[],0.03:[],0.04:[]}
for a, b in zip(df['avg_blosum_score'], df['noise_factor']):
	md[b].append(a)
vp = ax[0][1].violinplot(md.values(), showmedians=True)
vp['cmedians'].set_color('red')
ax[0][1].set_ylim((-4,10))
ax[0][1].set_yticks([-3,0,3,6,9])
ax[0][1].set_yticklabels([],fontsize=18)
ax[0][1].set_xticks([])
ax[0][1].set_xticklabels([])
#ax[0][1].set_xticks(ticks = [1, 2, 3, 4, 5], labels=md.keys())
#ax[0][1].set_ylabel('Average Blosum Score PDZ')
ax[0][1].set_title('PDZ ESM Perturbation',fontsize=22)

md={0.00:[],0.01:[],0.02:[],0.03:[],0.04:[]}
for a, b in zip([1-x for x in df['avg_hamming_distance']], df['noise_factor']):
	md[b].append(a)
vp = ax[1][1].violinplot(md.values(), showmedians=True)
vp['cmedians'].set_color('red')

ax[1][1].set_xticks(ticks = [1, 2, 3, 4, 5], labels=md.keys(), fontsize=18)
ax[1][1].set_xlabel('Noise Factor', size=22)
ax[1][1].set_ylim((-0.1,1.1))
ax[1][1].set_yticks([0,0.5,1])
ax[1][1].set_yticklabels([],fontsize=18)
ax[0][0].grid(axis='y',zorder=0)
ax[0][1].grid(axis='y',zorder=0)
ax[1][0].grid(axis='y',zorder=0)
ax[1][1].grid(axis='y',zorder=0)
#ax[1][1].set_ylabel('Average Hamming Distance PDZ')
#ax[1][1].set_title('pdz distance vs noise factor')
plt.savefig('AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA.png')
plt.show()