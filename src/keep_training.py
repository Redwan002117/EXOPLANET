"""Run everything, one stage after another, without anyone starting it.

    python src/keep_training.py              # start, or continue where it stopped
    New-Item auto/STOP                       # stop at the next safe point (PowerShell)

1. Every model in JOBS is compared on all stars; finished folds are skipped.
2. Report and learning curve.
3. Endless improvement rounds (improve.py). Once a week NASA's labels are read again.

Runs at low priority, so the computer stays usable. A second start ends immediately.
"""
import argparse, ctypes, glob, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import improve, vetting

DATA, OUT, LOGS = 'data/kepler_full.npz', 'results/cv_full', 'data/logs/full'
FIRST = ['xgb_fixed', 'xgb_full', 'rf_fixed', 'oe_full', 'nb_cnn', 'full_no_oe', 'oe_plus', 'oe_star', 'oe_centroid', 'oe_bilstm', 'no_secondary',
         'no_odd_even', 'primary_only', 'oe_cnn', 'xgb_plus', 'xgb_star', 'xgb_centroid']        # the list of run_full.sh
JOBS = FIRST + ['rf_full', 'xgb_all', 'rf_all', 'cnn_full']       # the same information for every sub-model
PY = [sys.executable, '-u', '-W', 'ignore']


def missing(jobs):
    return [(m, f) for m in jobs for f in range(5) if not os.path.exists(f'{OUT}/{m}__{f}.npz')]


def wait_for_other_run(quiet_hours=3):
    """run_full.sh may still be working: wait until it is done, or silent for hours."""
    while missing(FIRST):
        improve.check_stop()
        logs = glob.glob(f'{LOGS}/*_*.log')
        if not logs or time.time() - max(map(os.path.getmtime, logs)) > 3600 * quiet_hours:
            return
        time.sleep(30)


def compare(processes, threads):
    os.makedirs(LOGS, exist_ok=True)
    def one(job):
        if os.path.exists('auto/STOP'):
            return
        m, f = job
        with open(f'{LOGS}/{m}_{f}.log', 'w') as log:
            code = subprocess.run(PY + ['src/evaluate_models.py', '--model', m, '--folds', str(f), '--threads', str(threads), '--data', DATA, '--out', OUT], stdout=log, stderr=log).returncode
        print(time.strftime('%H:%M'), m, 'fold', f, 'done' if code == 0 else f'FAILED, see {log.name}', flush=True)
    with ThreadPoolExecutor(processes) as ex:
        list(ex.map(one, missing(JOBS)))
    improve.check_stop()


def new_labels(days=7):
    """Read NASA's current labels once a week. Star files are kept, so this is quick."""
    try:
        vetting.add(DATA)                               # only the first time
    except Exception as e:
        print(f'The checks could not be added ({type(e).__name__}); training goes on without them until the next round.', flush=True)
    if time.time() - os.path.getmtime(DATA) < 86400 * days:
        return
    tmp = 'data/refresh.npz'
    if all(subprocess.run(PY + cmd).returncode == 0 for cmd in (['src/build_dataset.py', '--per-class', '4000', '--threads', '14', '--out', tmp], ['src/vetting.py', tmp])):
        os.makedirs('data/earlier', exist_ok=True); os.replace(DATA, f'data/earlier/kepler_full_{time.strftime("%Y%m%d")}.npz'); os.replace(tmp, DATA)
    else:
        print('NASA could not be reached; continuing with the present stars.', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--processes', type=int, default=4); ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--minutes', type=float, default=60); a = ap.parse_args()
    if os.name == 'nt':
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)      # below normal; child programs inherit it
    with improve.only_one():
        try:
            if missing(JOBS) or not os.path.exists(f'{OUT}/learning_curve.json'):
                wait_for_other_run()
                compare(a.processes, a.threads)
                subprocess.run(PY + ['src/evaluate_models.py', '--report', '--out', OUT])
                if not os.path.exists(f'{OUT}/learning_curve.json'):
                    subprocess.run(PY + ['src/learning_curve.py', '--data', DATA, '--out', OUT])
                print('COMPARISON FINISHED', flush=True)
            improve.rounds(0, a.minutes, threads=6, before_round=new_labels)
        except improve.Stop:
            print('Stopped by auto/STOP. Delete that file to allow the next start.')
