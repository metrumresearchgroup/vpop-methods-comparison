#!/bin/bash
#$ -cwd
#$ -V
#$ -N ABC_FULL
#$ -o logs/abc_full.out
#$ -e logs/abc_full.err
#$ -pe orte 16
#$ -v DATA_TYPE="train"

Rscript train-smc-abc.R