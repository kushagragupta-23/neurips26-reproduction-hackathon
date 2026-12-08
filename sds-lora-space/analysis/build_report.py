import json,glob,statistics,collections,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'analysis'
rows=[]
for p in glob.glob(str(root/'results/modal_full/*/*/metrics.json')):
    rows.append(json.load(open(p)))
G=collections.defaultdict(list)
for d in rows: G[(d['method'],d['rank'])].append(d)
agg={}
for k,ds in G.items():
    vals=[x['final_accuracy_percent'] for x in sorted(ds,key=lambda z:z['seed'])]
    agg[k]=dict(n=len(ds),values=[round(v,2) for v in vals],mean=statistics.mean(vals),std=statistics.stdev(vals),gpu_hours=sum(x['gpu_hours'] for x in ds),mem_gb=max(x['peak_cuda_memory_bytes'] for x in ds)/1e9)
appbill=collections.defaultdict(float)
if Path('modal_billing_today.json').exists():
    shutil.copy2('modal_billing_today.json',out/'modal_billing_today.json')
    for r in json.load(open('modal_billing_today.json')):
        if r.get('object_id')=='ap-7O6vLYA1Sb5zcFmX66Bzwt': appbill[r['resource']]+=float(r['cost'])
name={'lora':'LoRA','rslora':'rsLoRA','loraplus':'LoRA+','pissa':'PiSSA','dora':'DoRA','sdslora':'SDS-LoRA'}
order=['lora','rslora','loraplus','pissa','dora','sdslora']
lines=['# SDS-LoRA Stanford Cars × ViT-Base reproduction','', '**Final verdict: FALSIFIED overall under the documented reconstructed vision harness.**','',
'## Executive summary','',
'- SDS-LoRA is clearly best at rank 32: **83.01±0.34**, close to the paper value 82.95±0.25.',
'- At rank 8, SDS-LoRA is **80.33±0.27**, while plain LoRA is **80.66±0.37**. SDS-LoRA does not beat the strongest measured baseline at that rank.',
'- The overall comparative claim is therefore falsified under the predeclared decision rule. Confidence is moderate because the authors did not release the vision runner; the harness is a disclosed reconstruction around their unchanged SDS implementation.','',
'## Paper target and decision rule','',
'- rank 8: paper SDS-LoRA **80.41±0.20** versus LoRA+ **79.05±0.25**;',
'- rank 32: paper SDS-LoRA **82.95±0.25** versus plain LoRA **81.48±0.20**;',
'- falsified if a baseline comes within about one seed standard deviation of SDS-LoRA or exceeds it at either rank.','',
'This was a full-scale run: 5 epochs, effective batch 64, ranks 8/32, seeds 0/1/2, six methods, 36 complete runs. Smoke runs are labeled validation only and are not scientific evidence.','',
'## Aggregate measured results','',
'| method | rank | seed accuracies (%) | mean±sample std | in-run GPU-hours | peak CUDA memory |','|---|---:|---:|---:|---:|---:|']
for m in order:
    for r in [8,32]:
        a=agg[(m,r)]
        lines.append('| {} | {} | {} | {:.2f}±{:.2f} | {:.3f} | {:.2f} GB |'.format(name[m],r,a['values'],a['mean'],a['std'],a['gpu_hours'],a['mem_gb']))
lines += ['', '## Seed-paired interpretation','']
# paired differences against SDS
for r in [8,32]:
    lines.append('Rank {} differences, SDS-LoRA minus baseline by matched seed:'.format(r))
    lines.append('')
    lines.append('| baseline | seed differences (points) | mean difference |')
    lines.append('|---|---:|---:|')
    sd={x['seed']:x['final_accuracy_percent'] for x in G[('sdslora',r)]}
    for m in ['lora','rslora','loraplus','pissa','dora']:
        dif=[]
        for x in G[(m,r)]:
            if x['seed'] in sd: dif.append(sd[x['seed']]-x['final_accuracy_percent'])
        lines.append('| {} | {} | {:+.2f} |'.format(name[m],[round(z,2) for z in dif],statistics.mean(dif)))
    lines.append('')
lines += ['Positive means SDS-LoRA was better. Negative mean at rank 8 versus plain LoRA is the central falsifying observation. With only three seeds these are small-sample comparisons; this is why the verdict text emphasizes both the effect direction and the reconstruction caveat.','',
'## Exact compute and billing ledger','',
'Measured in-run GPU time, summed over all 36 training containers: **1.735 L4 GPU-hours**. Exact Modal billing report for the full app `ap-7O6vLYA1Sb5zcFmX66Bzwt`:','',
'| resource | metered cost |','|---|---:|']
for k,v in sorted(appbill.items()): lines.append('| {} | ${:.6f} |'.format(k,v))
lines.append('| **total full-run app** | **${:.6f}** |'.format(sum(appbill.values())))
lines += ['', 'This exact billing total is higher than the naive GPU-time estimate because it includes CPU, memory, container startup, network egress, and the restarted preempted container. The raw hourly billing export is `analysis/modal_billing_today.json`.','',
'## Exact environment and inputs','',
'- upstream official code: `JungHunOh/SDS-LoRA_NeurIPS2026`, commit `7f38a756e5e12a1b990f795e13e771cc1b4d5df3`; upstream SDS core used unchanged;',
'- dataset: `tanganke/stanford_cars`, revision `9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40`, clean train/test parquet shards only;',
'- checkpoint: `google/vit-base-patch16-224-in21k`, revision `b4569560a39a0f1af58e3ddaf17facf20ab919b0` — inferred, not explicitly named by the paper;',
'- Python 3.13, torch 2.6.0, torchvision 0.21.0, transformers 4.55.0, peft 0.17.0, datasets 3.6.0, numpy 2.5.1;',
'- resize 224×224, train random horizontal flip, checkpoint-specified mean/std 0.5, bf16, trainable classifier head.','',
'## Failures, infrastructure events, and deviations','',
'1. One Modal container was preempted and restarted during the full run. The launch log is public and the extra cost is included in the billing ledger.',
'2. The Stanford Cars repository contains large corrupted robustness variants. They are intentionally not downloaded; only clean train/test parquet shards are used.',
'3. PiSSA and DoRA use stock PEFT implementations because the official authors did not publish vision baseline runners.',
'4. SDS warmup/init/update behavior uses the authors’ pinned implementation. Plain LoRA scaling and rsLoRA-style scaling follow the paper text, but because the vision runner is absent these remain disclosed reconstruction decisions.',
'5. No dataset images or checkpoints are redistributed in this results repository; only metrics, logs, scripts, and billing records are published.','',
'## Reproduce','',
'```bash','cd reproduce','pip install -r requirements.txt','modal run modal_run.py --mode dry-run','modal run modal_run.py --mode smoke','modal run modal_run.py --mode full','```','',
'Complete raw logs and per-run `metrics.json` files are in `results/modal_full/20261206-185539-full/`.']
(out/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
shutil.copy2(out/'RESULTS.md',root/'results/RESULTS.md')
print('written',len(rows),'runs',len(lines),'lines','bill',sum(appbill.values()))
