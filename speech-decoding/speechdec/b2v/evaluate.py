"""Intelligibility of T15 brain-to-voice audio by automatic open transcription (Whisper large-v3-turbo, English).

For every row of a manifest from synth.py and every audio condition column given, transcribe and score
against the cue sentence:
  WER per sentence; WER per sentence pair (consecutive trials of the same block/session, as the paper grouped
  two sentences to avoid quantised WERs on short sentences); pooled corpus WER; PER (g2p_en phonemes, stress removed).
Null: the same transcripts scored against the cue of a different trial (shifted by half the set), i.e. what WER a
transcript gets by chance from the shared vocabulary and sentence structure.
Outputs in <out_dir> (<tag> = manifest name without "manifest_"):
  asr_<tag>.csv                   one row per trial and condition (cue, transcript, WER, null WER, PER)
  asr_summary_<tag>.csv           one row per condition over all trials
  asr_summary_<tag>_by_type.csv   one row per condition and trial type (sessions: "Evaluation trial" is the main
                                  held-out set of the paper; other types are preliminary / mimed / free-response trials)
Usage: python -m speechdec.b2v.evaluate <out_dir> <manifest.csv> <cond> [<cond> ...]
       python -m speechdec.b2v.evaluate <out_dir> <manifest.csv> --summary-only    (re-summarise an existing asr_<tag>.csv)
"""
import re
import sys
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SUMMARY_ONLY = "--summary-only" in sys.argv
argv = [a for a in sys.argv[1:] if a != "--summary-only"]
OUT, MAN, CONDS = Path(argv[0]), Path(argv[1]), argv[2:]
tag = MAN.stem.replace("manifest_", "")
dev = "cuda"
NAME = "openai/whisper-large-v3-turbo"
proc = model = g2p = None
if not SUMMARY_ONLY:
    proc = WhisperProcessor.from_pretrained(NAME)
    model = WhisperForConditionalGeneration.from_pretrained(NAME, torch_dtype=torch.float16).to(dev).eval()
    try:
        from g2p_en import G2p
        g2p = G2p()
    except Exception as e:                               # PER is optional
        print("g2p unavailable:", e)

NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
       "8": "eight", "9": "nine", "10": "ten"}


def norm(t):
    t = str(t).lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    return " ".join(NUM.get(w, w) for w in t.split())


def phones(t):
    return " ".join(re.sub(r"\d", "", p) for p in g2p(t) if re.match(r"[A-Z]", p)) if g2p and t else ""


def load16(p):
    w, sr = sf.read(p, dtype="float32")
    w = torch.from_numpy(w if w.ndim == 1 else w.mean(1))
    return (torchaudio.functional.resample(w, sr, 16000) if sr != 16000 else w).numpy()


def transcribe(wavs, bs=8):
    out = []
    for i in range(0, len(wavs), bs):
        chunk = wavs[i:i + bs]
        feat = proc([w[:16000 * 30] for w in chunk], sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            g = model.generate(feat.to(dev, torch.float16), language="en", task="transcribe", max_new_tokens=96)
        out += [norm(x) for x in proc.batch_decode(g, skip_special_tokens=True)]
    return out


def wer(ref, hyp):
    return jiwer.wer(ref, hyp) if ref else np.nan


def summarize(d):
    """One row per condition. Sentence pairs = consecutive trials within a block/session."""
    summ = []
    for c, g in d.groupby("cond", sort=False):
        g = g.sort_values(["session", "block", "trial"])
        pairs = []
        for _, gg in g.groupby(["session", "block"]):
            gg = gg.reset_index(drop=True)
            for j in range(0, len(gg) - 1, 2):
                ref = gg.ref[j] + " " + gg.ref[j + 1]; hyp = gg.hyp[j] + " " + gg.hyp[j + 1]
                pairs.append(jiwer.wer(ref, hyp))
        summ.append(dict(cond=c, n=len(g), median_wer_sentence=g.wer.median(),
                         median_wer_pair=np.median(pairs) if pairs else np.nan,
                         pooled_wer=jiwer.wer(list(g.ref), [h if h else "<empty>" for h in g.hyp]),
                         median_per_sentence=g.per.median(), median_wer_null=g.wer_null.median(),
                         frac_sentences_perfect=(g.wer == 0).mean()))
    return pd.DataFrame(summ)


if SUMMARY_ONLY:
    d = pd.read_csv(OUT / f"asr_{tag}.csv")
else:
    man = pd.read_csv(MAN)
    man["ref"] = man.sentence.map(norm)
    rows = []
    for c in CONDS:
        mc = man[man[c].notna() & (man[c].astype(str) != "")].reset_index(drop=True)   # a condition may be missing for some trials
        hyps = transcribe([load16(OUT / p) for p in mc[c]])
        n = len(mc); shift = n // 2
        for i, r in mc.iterrows():
            h = hyps[i]; other = mc.ref[(i + shift) % n]
            rows.append(dict(cond=c, id=r.id, session=r.session, block=r.block, trial=r.trial,
                             desc=r.get("trial_description", ""), ref=r.ref, hyp=h,
                             wer=wer(r.ref, h), wer_null=wer(other, h),
                             per=jiwer.wer(phones(r.ref), phones(h)) if g2p and h else (1.0 if g2p else np.nan)))
        print(c, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"asr_{tag}.csv", index=False)
d["hyp"] = d.hyp.fillna("").astype(str)
d["desc"] = d.desc.fillna("").astype(str).str.strip() if "desc" in d else ""

pd.set_option("display.width", 200)
s = summarize(d)
s.to_csv(OUT / f"asr_summary_{tag}.csv", index=False)
print(s.round(3).to_string(index=False))
if d.desc.nunique() > 1:
    t = pd.concat([summarize(g).assign(desc=k) for k, g in d.groupby("desc", sort=False)])
    t = t[["desc"] + [c for c in t.columns if c != "desc"]]
    t.to_csv(OUT / f"asr_summary_{tag}_by_type.csv", index=False)
    print(t.round(3).to_string(index=False))
grp = "block" if d.block.nunique() > 1 else "session"
main = d[d.desc == "Evaluation trial"] if (d.desc == "Evaluation trial").any() else d
print(f"median sentence WER per {grp}:")
print(main.groupby([grp, "cond"]).wer.median().unstack().round(3).T.to_string())
print("EVAL_DONE")
