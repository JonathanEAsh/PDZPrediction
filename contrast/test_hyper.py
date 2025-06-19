import subprocess
import os
import time
lr_list=[0.00001, 0.000001, 0.0000001]
bs_list=[2000]
epoch_list=[500]
temp_list=[0.1, 1.0, 10.0]
head_pdz_list=[1, 2, 4, 8, 16]
head_pep_list=[1, 2, 4, 8, 16]
ccb_ctr=2
sdk_ctr=2
for a in bs_list:
	for b in lr_list:
		for c in epoch_list:
			for d in temp_list:
				for e in head_pdz_list:
					for f in head_pep_list:
						model_name = 'model_'+str(c)+'_'+str(a)+'_'+str(b)+'_'+str(d)+'_'+str(e)+'_'+str(f)+'.txt'
						if not os.path.isfile('model_out/'+model_name):
							print('NOT COMPLETE: '+model_name)
							process1=subprocess.Popen(['squeue','-u','ja961'], stdout=subprocess.PIPE)
							process2=subprocess.check_output(['wc','-l'], stdin=process1.stdout)
							while int(process2)>=700:
								print('SLEEP')
								time.sleep(300)
								process1=subprocess.Popen(['squeue','-u','ja961'], stdout=subprocess.PIPE)
								process2=subprocess.check_output(['wc','-l'], stdin=process1.stdout)
							if ccb_ctr < 2:
								subprocess.call(['sbatch','--time=3-00:00:00','--mem=64G','--partition=p_ccb_1','--gres=gpu:1','--requeue','./submit_new_model.sh',str(a),str(b),str(c),str(d),str(e),str(f)])
								ccb_ctr+=1
							elif sdk_ctr < 2:
								subprocess.call(['sbatch','--time=3-00:00:00','--mem=64G','--partition=p_sdk94_1','--gres=gpu:1','--requeue','./submit_new_model.sh',str(a),str(b),str(c),str(d),str(e),str(f)])
								ccb_ctr+=1
							else:
								subprocess.call(['sbatch','--output=/dev/null','--error=/dev/null','--requeue','--time=3-00:00:00','--mem=64G','--partition=gpu','--gres=gpu:1','./submit_new_model.sh',str(a),str(b),str(c),str(d),str(e),str(f)])
						else:
							print('COMPLETED: '+model_name)