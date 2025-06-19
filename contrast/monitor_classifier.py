import subprocess
import os
import time
model_names=[]
for files in os.listdir('sim_df/'):
	cur_name = files.replace('_pep.csv','').replace('_pdz.csv','').replace('_joint.csv','').replace('_train.csv','')
	if cur_name not in model_names:
		model_names.append(cur_name)
for a in model_names:
	if not os.path.isfile('classifier_results/'+a+'.txt'):
		print('NOT COMPLETE: '+a)
		if os.path.isfile('sim_df/'+a+'_pep.csv') and os.path.isfile('sim_df/'+a+'_pdz.csv') and os.path.isfile('sim_df/'+a+'_joint.csv') and os.path.isfile('sim_df/'+a+'_train.csv'):
			process1=subprocess.Popen(['squeue','-u','ja961'], stdout=subprocess.PIPE)
			process2=subprocess.check_output(['wc','-l'], stdin=process1.stdout)
			while int(process2)>=500:
				print('SLEEP')
				time.sleep(180)
				process1=subprocess.Popen(['squeue','-u','ja961'], stdout=subprocess.PIPE)
				process2=subprocess.check_output(['wc','-l'], stdin=process1.stdout)
			subprocess.call(['sbatch','--output=/dev/null','--error=/dev/null','--time=1:00:00','--mem=64G','--partition=main','./submit_new_classifier.sh',str(a)])
		else:
			print('STILL FINISHING: '+a)
