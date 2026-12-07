#!/bin/bash
#$ -cwd
#$ -V
#$ -N ABC_QSP
#$ -o logs/abc_qsp.out
#$ -e logs/abc_qsp.err
#$ -pe orte 16
#$ -v DATA_TYPE="qsp"

Rscript train-smc-abc.R