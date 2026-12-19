"""Synthesize voice from T15 neural data with the authors' pretrained brain-to-voice decoders (Wairagkar 2025).

Two modes
  control  <data_dir>/t15_control_experiment: day 482, 10 blocks, 50-word vocabulary; the decoder of each
           block was trained on the other nine blocks (block held out). Also writes the participant's residual
           speech (stethoscopic microphone on the mastoid, 30 kHz -> 16 kHz) as a control.
  sessions <data_dir>/t15_neural_data: for each session folder that ships a decoder (trained on all *earlier*
           sessions and used closed-loop in that session), synthesize every trial of that session.
Pipeline (as in the authors' inference.ipynb): [spike-band power | threshold crossings] (512 features, 10 ms)
-> 600 ms sliding windows -> decoder -> 20 LPCNet features in [-1, 1] -> original range -> LPC from cepstrum
-> lpcnet_demo -synthesis -> 16 kHz int16 PCM.
Output: <out>/wav/<cond>/<id>.wav and <out>/manifest_<mode>.csv (id, session, block, trial, sentence, files).
Usage: python synth_b2v.py <mode> <data_dir> <out_dir> <repo_dir> <lpcnet_dir> [max_sessions]
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.signal
import soundfile as sf

mode, DATA, OUT, REPO, LPC = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
MAXS = int(sys.argv[6]) if len(sys.argv) > 6 else 10 ** 6
sys.path.insert(0, str(REPO))
os.chdir(REPO)
from keras.models import load_model  # noqa: E402
from lib import data_utils, speech_processor  # noqa: E402

SEQ = 60
lo, hi = data_utils.load_lpc_norm("dependencies/T15_lpcnet_features_norm_macOS_TTS.json")
TMP = Path(tempfile.mkdtemp())                     # local temp for LPCNet feature/PCM files


def synth(model, sp, tc, reorder):
    if reorder:
        sp = data_utils.reorder_channels(sp.copy(), "dependencies/T15_electrode_mapping_256.json")
        tc = data_utils.reorder_channels(tc.copy(), "dependencies/T15_electrode_mapping_256.json")
    x = np.concatenate([sp, tc], 1).astype(np.float32)
    if len(x) < SEQ:
        x = np.concatenate([np.repeat(x[:1], SEQ - len(x), 0), x])
    win = np.squeeze(data_utils.get_sliding_windows(x, window_len=SEQ, step_size=1), axis=1)
    pred = model.predict(win, batch_size=512, verbose=0)
    pred = data_utils.scale_to_original_range(pred, lo, hi)
    feats = speech_processor.reconstruct_lpcnet_features(pred.copy()).astype(np.float32)
    f32, pcm = TMP / "f.f32", TMP / "o.pcm"
    feats.reshape(-1).tofile(f32)
    subprocess.run([str(LPC / "lpcnet_demo"), "-synthesis", str(f32), str(pcm)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return np.fromfile(pcm, dtype=np.int16).astype(np.float32) / 32768, pred


def write(cond, uid, wav, sr=16000):
    p = OUT / "wav" / cond / f"{uid}.wav"
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, wav, sr)
    return str(p.relative_to(OUT))


PARTS = OUT / "parts"; PARTS.mkdir(parents=True, exist_ok=True)


def part_done(name):
    f = PARTS / f"{name}.csv"
    return pd.read_csv(f).to_dict("records") if f.exists() else None


def part_save(name, rs):
    tmp = PARTS / f".{name}.tmp"; pd.DataFrame(rs).to_csv(tmp, index=False); tmp.rename(PARTS / f"{name}.csv")


rows = []
if mode == "control":
    root = DATA / "t15_control_experiment"
    for b in range(10):
        prev = part_done(f"control_b{b:02d}")
        if prev is not None:
            rows += prev; print("block", b, "already done", flush=True); continue
        rs = []
        m = scipy.io.loadmat(root / f"t15_day482_block{b:02d}.mat", squeeze_me=True)
        model = load_model(root / f"brain2voice_t15_day482_block{b:02d}.h5", compile=False)
        sents, sp, tc = np.atleast_1d(m["sentences"]), np.atleast_1d(m["spikepow_trials"]), np.atleast_1d(m["threshcross_trials"])
        st = np.atleast_1d(m["stethoscope_trials"]); fs_st = int(np.squeeze(m["Fs_steth"]))
        for t in range(len(sents)):
            uid = f"b{b:02d}_t{t:02d}"
            wav, _ = synth(model, sp[t], tc[t], reorder=False)
            s = np.asarray(st[t], dtype=np.float64).ravel()
            s = scipy.signal.resample_poly(s - s.mean(), 8, 15)            # 30 kHz -> 16 kHz
            s = (s / (np.abs(s).max() + 1e-9) * 0.9).astype(np.float32)
            rs.append(dict(id=uid, session="t15_day482", block=b, trial=t, sentence=str(sents[t]).strip(),
                             n_bins=len(sp[t]), neural=write("neural", uid, wav), stethoscope=write("stethoscope", uid, s)))
        part_save(f"control_b{b:02d}", rs); rows += rs
        print("block", b, "trials", len(sents), flush=True)
        del model
else:
    root = DATA / "t15_neural_data"
    done = 0
    for sess in sorted(p for p in root.iterdir() if p.is_dir()):
        h5 = sorted(sess.glob("brain2voice_*.h5"))
        if not h5 or done >= MAXS:
            continue
        if not (sess / f"{sess.name}_neural_data.mat").exists():
            print(sess.name, "has a decoder but no neural_data.mat (incomplete download) - skipped", flush=True)
            continue
        prev = part_done(sess.name)
        if prev is not None:
            rows += prev; done += 1; print(sess.name, "already done", flush=True); continue
        rs = []
        day = int(sess.name.split("day")[1][:3])
        m = scipy.io.loadmat(sess / f"{sess.name}_neural_data.mat", squeeze_me=True)
        key = "cues" if "cues" in m else "sentences"
        sents, sp, tc = np.atleast_1d(m[key]), np.atleast_1d(m["spikepow_trials"]), np.atleast_1d(m["threshcross_trials"])
        td = np.atleast_1d(m["trial_description"]) if "trial_description" in m else np.array(["?"] * len(sents))
        cl = np.atleast_1d(m["brain2voice_pred_audio_16kHz"]) if "brain2voice_pred_audio_16kHz" in m else None
        model = load_model(h5[0], compile=False)
        # only evaluation trials (the decoder never saw this session; training-data trials are skipped to save time)
        for t in [t for t in range(len(sents)) if str(td[t]).strip().startswith("Evaluation")]:
            uid = f"{sess.name}_t{t:03d}"
            wav, _ = synth(model, sp[t], tc[t], reorder=day <= 195)
            a = np.asarray(cl[t], dtype=np.float32).ravel() if cl is not None else np.zeros(0)
            if a.size and np.abs(a).max() > 1.5:                       # int16 scale -> [-1, 1]
                a = a / 32768
            rs.append(dict(id=uid, session=sess.name, block=-1, trial=t, sentence=str(sents[t]).strip(),
                             trial_description=str(td[t]).strip(), n_bins=len(sp[t]), decoder=h5[0].name,
                             neural=write("neural", uid, wav),
                             closedloop=write("closedloop", uid, a) if a.size > 1600 else ""))
        part_save(sess.name, rs); rows += rs
        print(sess.name, "decoder", h5[0].name, "trials", len(sents), flush=True)
        done += 1
        del model
pd.DataFrame(rows).to_csv(OUT / f"manifest_{mode}.csv", index=False)
print("SYNTH_DONE", len(rows))
