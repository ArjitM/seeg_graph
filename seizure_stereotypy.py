"""One patient, implantation and seizure group per run. Use a unique output directory.
Requires helper_methods.py, MNE, mne-connectivity and NumPy. Cache contains
sensitive bipolar data. One EDF and matching JSON per seizure.
"""
import argparse, csv, datetime, hashlib, json, os, re, warnings
from pathlib import Path
import numpy as np
import mne
from mne.preprocessing import ICA
from mne_connectivity import spectral_connectivity_epochs

UTILITY_FREQ = 60
FREQ_BANDS = {
    'delta': [0.5, 4],
    'theta': [4, 8],
    'alpha': [8, 13],
    'beta': [13, 30],
    'beta1': [13, 18],
    'beta2': [18, 30],
    'gamma1': [30, 58],
    'gamma2': [62, 118],
    'gamma3': [122, 150],
}
NON_IEEG = re.compile(
    r"^(?:"
    r"[A-Z]\d+"                              # A1, C3, E128, etc.
    r"|(?:FP|AF|FT|FC|CP|TP|PO)\d+"         # Scalp 10-10 electrodes
    r"|(?:FP|AF|F|FC|C|CP|P|PO|O)Z"        # Midline electrodes
    r"|(?:EOG|HEOG|VEOG|EMG|DC)\d*"
    r"|(?:REF|GND|GROUND|CMS|DRL|AVG|PR|TRIG)"
    r"|(?:RESP|SPO2|PLETH|PULSE|ETCO2|CO2WAVE|CO2|OSAT)\d*"
    r"|(?:LM|RM|LMA|RMA|LE|RE|MASTOID)\d*"
    r")$",
    re.IGNORECASE
)

### ======================= DO NOT EDIT BELOW THIS LINE ======================= ###

def is_non_ieeg(ch):
    ch = re.sub(r"^(EEG|POL)\s+", "", ch.strip(), flags=re.I)
    ch = re.sub(r"-(?:REF|AVG)$", "", ch, flags=re.I)
    return bool(NON_IEEG.fullmatch(ch))

def make_bipolar(raw: mne.io.BaseRaw, exclude_pairs):
    from helper_methods import getBipolarChannels
    bp_args = getBipolarChannels(raw.copy().pick(picks='eeg').ch_names, exclude_pairs=exclude_pairs)
    names = list(bp_args['ch_name'])
    if not names or len(names) != len(set(names)):
        raise ValueError('Bipolar names must be nonempty and unique.')
    bp_referenced = mne.set_bipolar_reference(raw, **bp_args)
    bp_referenced.pick(names)  # Preserve helper order; never use set() here.
    return bp_referenced, dict(zip(names, zip(bp_args["anode"], bp_args["cathode"])))


def _preprocess_to_bipolar(raw, exclude_pairs, skip_ica=False):
    exclude = [ch for ch in raw.ch_names if is_non_ieeg(ch)]
    print("Excluded:", exclude)
    raw.drop_channels(exclude)
    raw.set_channel_types({c: 'ecg' if ('ecg' in c.lower() or 'ekg' in c.lower()) else 'eeg'
                           for c in raw.ch_names})
    raw.filter(l_freq=0.5, h_freq=None, picks='eeg')
    if UTILITY_FREQ >= raw.info['sfreq'] / 2:
        raise ValueError('Sampling rate must permit the 60-Hz notch.')
    raw.notch_filter(UTILITY_FREQ, picks='eeg')
    ecg = raw.copy().pick(picks='ecg').ch_names if 'ecg' in raw.get_channel_types() else []
    if not skip_ica and ecg:
        ica = ICA(n_components=None, method='fastica', random_state=14)
        ica.fit(raw, picks='eeg')
        ecg_inds, _ = ica.find_bads_ecg(raw, ch_name=ecg[0], method='correlation')
        ica.exclude = ecg_inds
        ica.apply(raw)
    elif not skip_ica:
        warnings.warn('No ECG channel: skipping ECG ICA.')
    return make_bipolar(raw, exclude_pairs)


def timing(meta, raw):
    def seconds(key):
        val = meta.get(key)
        if val is None:
            match = re.search(rf'{key}:\s*([\d.]+)', meta.get('TaskDescription') or '')
            if not match:
                return None
            val = match.group(1)
        if not np.isfinite(float(val)):
            raise ValueError(key)
        return float(val)

    t = seconds('sz_onset_time_s')
    if t is None:
        start = raw.info['meas_date']
        dt = datetime.datetime.fromisoformat(meta['sz_onset_datetime'])
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=start.tzinfo)
        t = (dt - start).total_seconds()
    return t, seconds('sz_offset_time_s')


def extract(path, args):
    side = path.with_suffix('.json').read_bytes()
    meta = json.loads(side)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns, args.skip_ica, args.bad_channels,
           args.baseline, args.require_offset)
    digest = hashlib.sha256(side + repr(key).encode() + Path(__file__).read_bytes()).hexdigest()
    cache = args.output_dir / 'cache' / (digest + '.npz')
    if not cache.exists():
        with mne.io.read_raw_edf(path, preload=False) as raw:
            t, end = timing(meta, raw)
            fs = raw.info['sfreq']
            a = round(t * fs)
            b = a + round(30 * fs)
            a -= round(10 * fs) if args.baseline else 0
            if end is not None and not t < end <= raw.n_times / fs:
                raise ValueError(f'{path}: invalid offset')
            if a < 0 or b > raw.n_times or (end is not None and end - t < 30):
                return 'incomplete interval'
            if end is None and args.require_offset:
                return 'missing offset'
            raw.drop_channels([c for c in args.bad_channels if c in raw.ch_names])
            raw.load_data()
            bp, pairs = _preprocess_to_bipolar(raw, meta.get('bad_channels') or [], args.skip_ica)
            data = bp.get_data(start=a, stop=b)
            tmp = cache.with_suffix(f'.{os.getpid()}.npz')
            np.savez(tmp, data=data, fs=fs, pairs=json.dumps(pairs), unknown=end is None)
            tmp.replace(cache)
    with np.load(cache) as z:
        return z['data'], float(z['fs']), json.loads(z['pairs'].item()), bool(z['unknown'])


def analyze(x, fs, pairs, bands, out, patient, baseline):
    names = list(pairs)
    i, j = np.triu_indices(len(names), 1)
    keep = [k for k, (a, b) in enumerate(zip(i, j))
            if set(pairs[names[a]]).isdisjoint(pairs[names[b]])]
    if not keep:
        raise ValueError('No disjoint bipolar pairs')
    i, j = i[keep], j[keep]
    lo, hi = zip(*(FREQ_BANDS[b] for b in bands))
    if max(hi) >= fs / 2:
        raise ValueError('Select bands below Nyquist')
    methods = ['ppc', 'dpli', 'pli2_unbiased']
    rows = []
    for start in range(-10 if baseline else 0, 30, 10):
        print(f'{start} to {start+10} s, {len(i)} edges', flush=True)
        k = start + 10 * baseline
        y = x[:, :, round(k * fs):round((k + 10) * fs)]
        if not np.isfinite(y).all() or (np.ptp(y, axis=-1) == 0).any():
            raise ValueError('Nonfinite or flat channel')
        results = spectral_connectivity_epochs(y, sfreq=fs, mode='multitaper', indices=(i, j),
                    method=methods, fmin=lo, fmax=hi, faverage=True, block_size=128, n_jobs=1)
        scores = {m: r.get_data() for m, r in zip(methods, results)}
        if any(v.shape != (len(i), len(bands)) or not np.isfinite(v).all() for v in scores.values()):
            raise ValueError('Inspect connectivity dimensions or invalid estimates')
        np.savez(out / f'edges_{start}_{start+10}.npz', names=names, i=i, j=j, bands=bands,
                 endpoints=list(pairs.values()), sfreq=fs, **scores)
        for n, band in enumerate(bands):
            rows.append(dict(patient=patient, start_s=start, stop_s=start+10, band=band,
                             seizures=len(x), edges=len(i), ppc=scores['ppc'][:, n].mean(),
                             pli2_unbiased=scores['pli2_unbiased'][:, n].mean()))
        tmp = out / 'sz_stereotypy.tmp'
        with tmp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(out / 'sz_stereotypy.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--patient_id', required=True)
    p.add_argument('--seizure_files', nargs='+', type=Path, required=True)
    p.add_argument('--output_dir', type=Path, required=True)
    p.add_argument('--bands', nargs='+', choices=FREQ_BANDS, default=['theta','alpha','beta'])
    p.add_argument('--bad_channels', nargs='*', default=[])
    p.add_argument('--skip_ica', action='store_true')
    p.add_argument('--baseline', action='store_true', help='Require and analyze -10 to 0 seconds')
    p.add_argument('--require_offset', action='store_true')
    args = p.parse_args()
    mne.set_log_level('WARNING')
    out = args.output_dir
    (out / 'cache').mkdir(exist_ok=True, parents=True)
    files = [f.resolve() for f in args.seizure_files]
    if len(set(files)) != len(files) or len(set(args.bands)) != len(args.bands):
        p.error('Duplicate files or bands')
    arrays, pairs, log = [], None, {}
    for path in files:
        print(path.name, flush=True)
        result = extract(path, args)
        if isinstance(result, str):
            log[str(path)] = result
            print('Excluded', result, flush=True)
            continue
        y, rate, defs, unknown = result
        log[str(path)] = 'included, unknown offset' if unknown else 'included'
        if unknown:
            print('Offset unknown. Postictal samples possible.', flush=True)
        if pairs is None:
            pairs, fs = defs, rate
        if defs != pairs or rate != fs:
            raise ValueError(f'{path}: check bipolar endpoints, polarity and sampling rate')
        arrays.append(y[[list(defs).index(c) for c in pairs]])
    (out / 'selection.json').write_text(json.dumps(log, indent=2))
    if len(arrays) < 2:
        p.error('Need at least two eligible seizures')
    x = np.stack(arrays)
    arrays.clear()
    analyze(x, fs, pairs, args.bands, out, args.patient_id, args.baseline)


if __name__ == '__main__':
    main()
