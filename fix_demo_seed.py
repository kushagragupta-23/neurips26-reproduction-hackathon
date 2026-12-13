import re
import py_compile
from huggingface_hub import HfApi

files = [
    r'D:\JIO_INSTITUTE\HACKATHON\HUGGING FACE\KUSHAGRA\fogo-space\zerogpu_demo\app.py',
    r'D:\JIO_INSTITUTE\HACKATHON\HUGGING FACE\KUSHAGRA\fogo-space\zerogpu_demo\sds_tab.py',
]
for p in files:
    s = open(p, encoding='utf-8').read()
    # torch.manual_seed seeds cuda internally -> trips ZeroGPU emulation; wrap safely
    s = re.sub(r'torch\.manual_seed\((\w+)\)', r'_safe_seed(\1)', s)
    if '_safe_seed' in s and 'def _safe_seed' not in s:
        helper = (
            'def _safe_seed(seed):\n'
            '    try:\n'
            '        torch.manual_seed(seed)\n'
            '    except Exception:\n'
            '        pass\n\n'
        )
        idx = s.find('import torch\n')
        if idx >= 0:
            idx = s.find('\n', idx) + 1
            s = s[:idx] + '\n' + helper + s[idx:]
    open(p, 'w', encoding='utf-8', newline='\n').write(s)
    print(p.rsplit('\\', 1)[-1], 'patched')

for p in files:
    py_compile.compile(p)
print('both compile')

api = HfApi(token='hf_REDACTED_USE_ENV_VAR')
for f in ['app.py', 'sds_tab.py']:
    api.upload_file(
        path_or_fileobj=r'D:\JIO_INSTITUTE\HACKATHON\HUGGING FACE\KUSHAGRA\fogo-space\zerogpu_demo\\' + f,
        path_in_repo=f, repo_id='kushagragupta1998/neurips26-forgetting-live', repo_type='space',
        commit_message='CPU-safe seeding for ZeroGPU emulation layer')
print('deployed final fix')
