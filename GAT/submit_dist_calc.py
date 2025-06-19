import subprocess
import os
for i in range(63):
	if os.path.isfile('matrices_bi_4mer_30_tote_sasa_ss/dist_ie_matrix_'+str(i)+'.csv') == False:
		print(i)
		subprocess.call(['sbatch','--time=48:00:00','--requeue','--mem=64G','./run_dist_calc.sh',str(i)])