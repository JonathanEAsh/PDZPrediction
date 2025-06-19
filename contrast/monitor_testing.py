import subprocess
import os
import time
model_names=[]
for files in os.listdir('saved_models/'):
	model_names.append(files.replace('.pt',''))
for a in model_names:
	if not os.path.isfile('classifier_results/'+a+'.txt'):
		process1=subprocess.Popen(['squeue','-u','ja961'], stdout=subprocess.PIPE)
		process2=subprocess.check_output(['wc','-l'], stdin=process1.stdout)
		while int(process2)>=200:
			print('SLEEP')
			time.sleep(180)
			process1=subprocess.Popen(['squeue','-u','ja961'], stdout=subprocess.PIPE)
			process2=subprocess.check_output(['wc','-l'], stdin=process1.stdout)
		subprocess.call(['sbatch','--output=/dev/null','--error=/dev/null','--time=20:00','--mem=32G','--partition=gpu','--gres=gpu:1','./submit_testing.sh',str(a)])

