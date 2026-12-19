"""HB02: convert Whisper 50-way forced-choice ranks into 2- and 4-alternative forced-choice (AFC) accuracy,
the test format used in the reconstruction literature (Herff 2019 4AFC, Berezutskaya 2023 2AFC).

For a trial whose true word is ranked r (0 = best) among the 50 vocabulary words, the expected k-AFC accuracy
with k-1 foils drawn at random from the other 49 words is C(49-r, k-1) / C(49, k-1).
Control: the same audio scored against a *wrong* word (label of trial (i+25) mod n; trials where that label equals
the true word or either label is the non-vocabulary "e" are dropped). Whisper prefers some words regardless of the
audio, so the control is not 0.5; the test is target vs control, paired over trials (one-sided Wilcoxon).
Input: results/hb02/data/asr_*.csv (columns cond, trial, word, closed_rank, control_rank; from speechdec.hb02.evaluate).
Output: results/hb02/data/afc.csv
Usage: python -m speechdec.hb02.afc
"""
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from speechdec.paths import RESULTS

D = RESULTS / "hb02" / "data"
d = pd.concat([pd.read_csv(D / "asr_original_ceiling_seq_ridge.csv"),
               pd.read_csv(D / "asr_trial_ridge_word_template_word_exemplar.csv")])
afc = lambda r, k: comb(49 - r, k - 1) / comb(49, k - 1)  # noqa: E731
rows = []
for c in ["original", "ceiling", "seq", "ridge", "trial_ridge", "word_template", "word_exemplar"]:
    g = d[d.cond == c].sort_values("trial").reset_index(drop=True)
    labs = g.word.values
    other = np.array([labs[(k + 25) % len(labs)] for k in range(len(labs))])
    m = (labs != "e") & (other != "e") & (other != labs)
    t2 = np.array([afc(int(x), 2) for x in g.closed_rank[m]]); c2 = np.array([afc(int(x), 2) for x in g.control_rank[m]])
    t4 = np.array([afc(int(x), 4) for x in g.closed_rank[m]]); c4 = np.array([afc(int(x), 4) for x in g.control_rank[m]])
    rows.append(dict(cond=c, n=int(m.sum()), afc2=t2.mean(), afc2_control=c2.mean(),
                     p_afc2=wilcoxon(t2, c2, alternative="greater").pvalue, afc4=t4.mean(), afc4_control=c4.mean(),
                     p_afc4=wilcoxon(t4, c4, alternative="greater").pvalue))
r = pd.DataFrame(rows)
r.to_csv(D / "afc.csv", index=False)
print(r.round(4).to_string(index=False))
