import requests
from PIL import Image, ImageDraw, ImageFont

base = r'D:\JIO_INSTITUTE\HACKATHON\HUGGING FACE\KUSHAGRA'

# ── VERIFY EVERYTHING (5 checks per item) ──
print('=== VERIFICATION SWEEP ===')
ok = []
for ns, sp in [('Neurips-2026-MLIntern-Repro', 'neurips26-repro-2606.10406'),
               ('Neurips-2026-MLIntern-Repro', 'neurips26-repro-2606.16454'),
               ('kushagragupta1998', 'neurips26-repro-2606.10406'),
               ('kushagragupta1998', 'neurips26-repro-2606.16454'),
               ('kushagragupta1998', 'neurips26-forgetting-live')]:
    j = requests.get('https://huggingface.co/api/spaces/' + ns + '/' + sp, timeout=15).json()
    stage = (j.get('runtime') or {}).get('stage')
    ok.append((ns + '/' + sp, stage))

# content checks on org copies
r1 = requests.get('https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2606.10406/raw/main/index.html', timeout=15)
r2 = requests.get('https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2606.16454/raw/main/index.html', timeout=15)
print('spaces:', ok)
print('org fogo: verdict present:', 'configuration-dependent partial reproduction' in r1.text,
      '| figure:', 'fogo_main_results.png' in r1.text,
      '| demo link:', 'neurips26-forgetting-live' in r1.text,
      '| target blank:', 'target="_blank"' in r1.text,
      '| overlap fix:', 'Math.min' in r1.text)
print('org sds: figure:', 'sds_main_results.png' in r2.text,
      '| demo link:', 'neurips26-forgetting-live' in r2.text,
      '| erank:', 'effective-rank' in r2.text or 'effective rank' in r2.text)
for extra in ['analysis/RESULTS.md', 'analysis/PAPERCONFIG_DIAGNOSTIC.md', 'TUTORIAL.md', 'submission.yaml']:
    rr = requests.get('https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2606.10406/raw/main/' + extra, timeout=15)
    print('org fogo file', extra, ':', rr.status_code == 200)

# ── SUBMISSION FORM check ──
t = requests.get('https://huggingface.co/Neurips-2026-MLIntern-Repro', timeout=20).text
print('submission form linked on org page:', 'submit' in t.lower() and 'submission form' in t.lower())

# ── LINKEDIN GRAPHICS ──
for src, title, out in [
    (base + '/fogo-space/analysis/figures/fogo_main_results.png',
     'FOGO reproduction: controls match the paper - the claim does not', 'linkedin_fogo.png'),
    (base + '/sds-lora-space/analysis/figures/sds_main_results.png',
     'SDS-LoRA reproduction: mechanism is real, accuracy claim is rank-dependent', 'linkedin_sds.png')]:
    img = Image.open(src).convert('RGB')
    w, h = img.size
    card = Image.new('RGB', (w, h + 64), 'white')
    card.paste(img, (0, 64))
    d = ImageDraw.Draw(card)
    try:
        font = ImageFont.truetype('arial.ttf', 24)
    except Exception:
        font = ImageFont.load_default()
    d.text((14, 18), title + '  |  NeurIPS 2026 Reproduction Hackathon', fill='#1a1a2e', font=font)
    card.save(base + '/' + out)
    print('saved', out)
print('DONE')
