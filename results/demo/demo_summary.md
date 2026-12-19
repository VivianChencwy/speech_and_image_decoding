# Dutch sEEG demo summary (10 participants)

## Spectral correlation (mean over participants)
r_ridge        0.623
r_mlp          0.660
r_ridge_vm     0.623
r_mlp_vm       0.660
r_mlp_us       0.636
r_neural_us    0.362

## Word identification among 100 words (chance: top-1 0.01, top-5 0.05, median rank 50.5)
         top1               top5             median_rank            
         mean   min   max   mean   min   max        mean   min   max
method                                                              
mlp     0.022  0.00  0.04  0.107  0.04  0.19       34.25  26.0  41.5
mlp_us  0.026  0.01  0.06  0.112  0.06  0.16       33.40  24.0  42.0
ridge   0.023  0.01  0.06  0.091  0.02  0.16       39.25  30.0  50.0

pooled over participants, one-sided binomial tests; Wilcoxon across participants on median rank vs 50.5
   method  pooled_top1   p_top1  pooled_top5  p_top5  participants_above_chance_top5  p_wilcoxon_median_rank
0     mlp      0.02211  0.00061      0.10653     0.0                               8                 0.00098
1  mlp_us      0.02613  0.00001      0.11156     0.0                              10                 0.00098
2   ridge      0.02312  0.00025      0.09045     0.0                               9                 0.00098

## Whisper word recognition
           correct    cer  chance_correct
cond                                     
ceiling      0.316  0.464           0.000
mlp          0.000  0.995           0.000
mlp_us       0.000  0.960           0.001
mlp_vm       0.000  0.986           0.000
neural_us    0.006  0.982           0.007
original     0.333  0.446           0.000
ridge        0.000  0.996           0.000
ridge_vm     0.001  0.982           0.000

## STOI / ESTOI vs original (full session)
            stoi  estoi
cond                   
ceiling    0.973  0.946
mlp        0.337  0.025
mlp_us     0.315  0.026
mlp_vm     0.316  0.034
neural_us  0.187  0.010
ridge      0.395  0.025
ridge_vm   0.348  0.027

best = sub-06, median = sub-08
Podcast ECoG figure subject: sub-06
