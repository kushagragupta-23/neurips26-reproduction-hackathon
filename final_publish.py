import os
from huggingface_hub import HfApi

base = r'D:\JIO_INSTITUTE\HACKATHON\HUGGING FACE\KUSHAGRA'
api = HfApi()

# 1) submission.yaml verdict refinement
sy = os.path.join(base, 'fogo-space', 'submission.yaml')
t = open(sy, encoding='utf-8').read()
t = t.replace('verdict: falsified', 'verdict: configuration-dependent partial reproduction (falsified for released-code defaults)')
open(sy, 'w', encoding='utf-8', newline='\n').write(t)
print('submission.yaml verdict refined')

# 2) republish final artifacts
for repo, typ in [('kushagragupta1998/neurips26-repro-2606.10406', 'space'),
                  ('kushagragupta1998/neurips26-repro-2606.10406-results', 'dataset')]:
    for src, dst in [(os.path.join(base, 'fogo-space', 'analysis', 'RESULTS.md'), 'analysis/RESULTS.md'),
                     (os.path.join(base, 'fogo-space', 'submission.yaml'), 'submission.yaml')]:
        try:
            api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=repo, repo_type=typ,
                            commit_message='Final verdict refinement + complete billing ledger')
        except Exception as e:
            print('warn', dst, str(e)[:60])
print('final fogo artifacts republished')

# 3) billing exports to dataset
for f in ['modal_billing_today.json', 'modal_billing_yesterday.json']:
    fp = os.path.join(base, f)
    if os.path.exists(fp):
        try:
            api.upload_file(path_or_fileobj=fp, path_in_repo='analysis/' + f,
                            repo_id='kushagragupta1998/neurips26-repro-2606.10406-results',
                            repo_type='dataset', commit_message='Exact billing exports')
        except Exception as e:
            print('billing warn', str(e)[:60])
print('billing exports published')

# 4) final verification sweep
import requests
ok = []
for sp in ['neurips26-repro-2606.10406', 'neurips26-repro-2606.16454', 'neurips26-forgetting-live']:
    j = requests.get('https://huggingface.co/api/spaces/kushagragupta1998/' + sp, timeout=15).json()
    ok.append((sp, (j.get('runtime') or {}).get('stage')))
print('spaces:', ok)
r = requests.get('https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.10406/raw/main/analysis/PAPERCONFIG_DIAGNOSTIC.md', timeout=15)
print('diagnostic live:', r.status_code == 200)
r2 = requests.get('https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.10406/raw/main/index.html', timeout=15)
print('dashboard has final verdict:', 'configuration-dependent partial reproduction' in r2.text)
