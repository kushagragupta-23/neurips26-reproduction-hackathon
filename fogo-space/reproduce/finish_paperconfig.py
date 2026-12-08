"""Poll the paper-config diagnostic FOGO runs, aggregate, and publish the comparison.

This diagnostic tests whether the hyperparameters literally stated in the paper
appendix (stronger long-term protection, K_frz=21/stage, gamma_lt=0.6, scale 0.1)
reproduce the paper AF~4.21 better than the upstream repository's replay profile.
"""
import json, statistics, subprocess, time, collections
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN_ID='20261206-204820-paperconfig-full'
VOLUME='kushagra-fogo-pacs-results'
LOCAL=ROOT/'results'/'modal_paperconfig_full'
OUT=ROOT/'analysis'
MODAL=r'C:\Users\Eldoria\AppData\Roaming\Python\Python314\Scripts\modal.exe'

def run(cmd,timeout=120):return subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
def download():
    LOCAL.mkdir(parents=True,exist_ok=True)
    r=run([MODAL,'volume','get','--force',VOLUME,RUN_ID,str(LOCAL)],timeout=600)
    (ROOT/'results'/'paperconfig_download.log').write_text((r.stdout or '')+(r.stderr or ''))
def load():
    rows=[]
    for p in list(LOCAL.glob('fogo_order*_seed*/run_metrics.json'))+list(LOCAL.glob('*/fogo_order*_seed*/run_metrics.json'))+list(LOCAL.glob('*/*/fogo_order*_seed*/run_metrics.json')):
        try:
            d=json.loads(p.read_text())
            if 'average_forgetting' in d:rows.append(d)
        except Exception:pass
    return rows
def ms(xs):return statistics.mean(xs),(statistics.stdev(xs) if len(xs)>1 else 0.0)

def main():
    deadline=time.time()+4*3600
    while time.time()<deadline:
        download();rows=load()
        print('paperconfig cells',len(rows),flush=True)
        if len(rows)>=6:break
        time.sleep(180)
    rows=load()
    if len(rows)<6:
        print('INCOMPLETE',len(rows),flush=True);return
    af=[x['average_forgetting'] for x in rows];ap=[x['average_performance'] for x in rows]
    afm,afs=ms(af);apm,aps=ms(ap)
    gpuh=sum(x['gpu_hours'] for x in rows)
    # reference numbers from primary run
    prim=json.loads((OUT/'summary.json').read_text()) if (OUT/'summary.json').exists() else None
    interp=[]
    if afm<=5.0 and afm<=7.42-2.0:
        verdict_note='PAPER-CONFIG CONSISTENT: paper-appendix hyperparameters approximately reproduce the paper forgetting result; the failure of the primary run is explained by the mismatch between the paper-stated configuration and the repository auto-selected replay profile.'
    elif afm<6.63-0.75:
        verdict_note='PARTIAL: paper-appendix hyperparameters reduce forgetting versus the repository profile but do not reach the paper value; the paper claim remains not reproduced.'
    else:
        verdict_note='STRONG FALSIFICATION: even with the paper-appendix hyperparameters, forgetting remains far above the paper value 4.21.'
    cells=sorted(({'order':x['order'],'seed':x['seed'],'ap':x['average_performance'],'af':x['average_forgetting']} for x in rows),key=lambda c:(c['order'],c['seed']))
    out={'run_id':RUN_ID,'paperconfig':{'ap_mean':apm,'ap_std':aps,'af_mean':afm,'af_std':afs,'gpu_hours':gpuh,'cells':cells},'interpretation':verdict_note,'reference':{'paper_fogo_ap':90.24,'paper_fogo_af':4.21,'repro_upstream_fogo_ap':89.25,'repro_upstream_fogo_af':6.63,'repro_muon_ap':88.92,'repro_muon_af':7.42}}
    (OUT/'paperconfig_diagnostic.json').write_text(json.dumps(out,indent=2))
    lines=['# FOGO paper-config diagnostic','',verdict_note,'',
    '| configuration | AP mean±std | AF mean±std |','|---|---:|---:|',
    '| paper claim (ER+FOGO) | 90.24±3.13 | 4.21±0.85 |',
    '| reproduction, upstream repo auto profile | 89.25±1.83 | 6.63±1.36 |',
    '| reproduction, upstream Muon control | 88.92±0.98 | 7.42±2.07 |',
    f'| diagnostic, paper-appendix config override | {apm:.2f}±{aps:.2f} | {afm:.2f}±{afs:.2f} |','',
    '## Per-cell diagnostic results','','| order | seed | AP | AF |','|---:|---:|---:|---:|']
    for c in cells:lines.append('| {} | {} | {:.1f} | {:.1f} |'.format(c['order'],c['seed'],c['ap'],c['af']))
    lines+=['','## Code–paper mismatch documented','',
    'The pinned upstream repository auto-selects order- and CL-dependent FOGO hyperparameter profiles (`fogo_config.py`). For ER replay those profiles use substantially weaker long-term protection than the single configuration stated in the paper appendix:',
    '',
    '| hyperparameter | paper appendix | repo default-with-replay | repo sketch-first-with-replay (order 2) |','|---|---:|---:|---:|',
    '| backbone freeze quota per stage | 21 (uniform) | 1/2/3/5 by depth | 0/0/1/2 by depth |',
    '| head freeze quota | 12 | 2 | 0 |',
    '| gamma_lt backbone | 0.6 | 0.10 | 0.05 |',
    '| gamma_lt head | 0.4 | 0.05 | 0.05 |',
    '| update scale | 0.1 | 0.2 | 0.3 |',
    '| beta_ema | 0.95 | 0.97 | 0.97 |',
    '| reset threshold | 0.03 | 0.10 | 0.10 |','',
    'The diagnostic overrides these to the paper-stated values (opt-in patch `reproduce/paper_config_patch.py`, env `FOGO_PAPER_CONFIG=1`) and reruns all 6 order/seed ER cells with everything else identical.','',
    f'Diagnostic GPU time: {gpuh:.3f} T4 GPU-hours. Raw logs: `results/modal_paperconfig_full/`. Modal app `ap-YJRxvGtEy1QWXjOvpXeGJv`.']
    (OUT/'PAPERCONFIG_DIAGNOSTIC.md').write_text('\n'.join(lines),encoding='utf-8')
    print('PAPERCONFIG_DONE',verdict_note,flush=True)
    # publish
    try:
        from huggingface_hub import HfApi
        api=HfApi()
        for f in ['analysis/PAPERCONFIG_DIAGNOSTIC.md','analysis/paperconfig_diagnostic.json']:
            api.upload_file(path_or_fileobj=str(ROOT/f),path_in_repo=f,repo_id='kushagragupta1998/neurips26-repro-2606.10406-results',repo_type='dataset',commit_message='Add paper-config diagnostic results')
            api.upload_file(path_or_fileobj=str(ROOT/f),path_in_repo=f,repo_id='kushagragupta1998/neurips26-repro-2606.10406',repo_type='space',commit_message='Add paper-config diagnostic results')
        api.upload_folder(folder_path=str(ROOT/'results'/'modal_paperconfig_full'),path_in_repo='results/modal_paperconfig_full',repo_id='kushagragupta1998/neurips26-repro-2606.10406-results',repo_type='dataset',commit_message='Add paper-config diagnostic raw artifacts')
        api.upload_folder(folder_path=str(ROOT/'reproduce'),path_in_repo='reproduce',repo_id='kushagragupta1998/neurips26-repro-2606.10406',repo_type='space',commit_message='Add paper-config diagnostic runner',ignore_patterns=['**/__pycache__/**'])
        print('PAPERCONFIG_PUBLISHED',flush=True)
    except Exception as e:
        print('PUBLISH_ERROR',e,flush=True)

if __name__=='__main__':main()
