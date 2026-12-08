import json, glob, os
import numpy as np

base = r'D:\JIO_INSTITUTE\HACKATHON\HUGGING FACE\KUSHAGRA\fogo-space\results\modal_paperconfig_full'
rows = []
for f in sorted(glob.glob(base + '/*/fogo_order*_seed*/run_metrics.json')):
    parts = f.replace('\\', '/').split('/')
    if parts.count('20261206-204820-paperconfig-full') > 1:
        continue
    d = json.loads(open(f).read())
    cell = os.path.basename(os.path.dirname(f))
    rows.append((cell, d.get('average_forgetting'), d.get('average_accuracy')))

seen = {}
for cell, af, ap in rows:
    if cell not in seen:
        seen[cell] = (af, ap)

print('paper-config FOGO cells:')
afs = []
for c in sorted(seen):
    print('  %s: AF %.2f AP %.2f' % (c, seen[c][0], seen[c][1]))
    afs.append(seen[c][0])
afs = np.array(afs)
print('paper-config FOGO aggregate: AF %.2f ± %.2f  (paper claim 4.21±0.85; repo-config measured 6.63±1.36)' % (afs.mean(), afs.std(ddof=1)))

rb = {}
for f in glob.glob(r'D:\JIO_INSTITUTE\HACKATHON\HUGGING FACE\KUSHAGRA\fogo-space\results\modal_parallel_full\20261206-193507-parallel-full-with-adam\fogo_*\run_metrics.json'):
    d = json.loads(open(f).read())
    cell = os.path.basename(os.path.dirname(f))
    if cell.startswith('fogo_'):
        rb[cell] = d['average_forgetting']

print('paired per-cell comparison (paper-config vs repo-config AF):')
diffs = []
for c in sorted(seen):
    if c in rb:
        diffs.append(seen[c][0] - rb[c])
        print('  %s: paper %.2f vs repo %.2f -> %+.2f' % (c, seen[c][0], rb[c], seen[c][0] - rb[c]))
    else:
        print('  %s: repo cell missing' % c)
if diffs:
    print('mean paired change: %+.2f points' % np.mean(diffs))
    # paired t-test
    from scipy import stats
    t, p = stats.ttest_rel([seen[c][0] for c in sorted(seen) if c in rb], [rb[c] for c in sorted(seen) if c in rb])
    print('paired t-test paper-config vs repo-config AF: t=%.2f p=%.4f' % (t, p))
