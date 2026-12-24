# randomized-pdap
Implementation of the randomized PDAP and NLGCG methods. Companion code for the paper [Sparse minimization over continuous dictionaries via randomized point insertion](https://arxiv.org/abs/2612.39022)

To create a conda environment with the required dependencies, run the command
```
conda create --name rpdap_env --file requirements.txt
conda activate rpdap_env
```

To recreate the experiments from the paper, run
```
python test/signal_processing.py
python test/rkhs.py
python test/rkhs_hd.py
```