#!/bin/bash
#python cl_model.py --bs $1 --lr $2 --epochs $3 --temp $4
#python -u cl_model.py --bs $1 --lr $2 --epochs $3 --temp $4 --heads_pdz $5 --heads_pep $6 > loss/model_$3_$1_$2_$4_$5_$6.txt
python -u cl_model_newload.py --bs $1 --lr $2 --epochs $3 --temp $4 --heads_pdz $5 --heads_pep $6 > loss/model_$3_$1_$2_$4_$5_$6.txt