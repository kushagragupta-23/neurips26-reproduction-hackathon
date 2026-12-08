"""Poll the parallel FOGO Modal volume, then aggregate and publish the reproduction.

This script is intentionally self-contained so the long-running GPU matrix can finish
without interactive supervision. It downloads only artifacts (not PACS images), computes
upstream-compatible AP/AF summaries, writes a public audit dashboard, uploads the results
and Space, and creates a scrubbed trace bundle.
"""
import csv, json, re, shutil, statistics, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261206-193507-parallel-full-with-adam"
VOLUME = "kushagra-fogo-pacs-results"
LOCAL = ROOT / "results" / "modal_parallel_full"
OUT = ROOT / "analysis"
MODAL = r"C:\Users\Eldoria\AppData\Roaming\Python\Python314\Scripts\modal.exe"
SPACE = "kushagragupta1998/neurips26-repro-2606.10406"
DATASET = "kushagragupta1998/neurips26-repro-2606.10406-results"
TRACE = "kushagragupta1998/neurips26-repro-agent-traces"
METHODS = ["adam", "muon", "fogo"]


def run(cmd, timeout=120):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def download():
    LOCAL.mkdir(parents=True, exist_ok=True)
    cmd = [MODAL, "volume", "get", "--force", VOLUME, RUN_ID, str(LOCAL)]
    r = run(cmd, timeout=600)
    (ROOT / "results" / "parallel_download.log").write_text((r.stdout or "") + "\n" + (r.stderr or ""))
    return r.returncode == 0


def metrics_files():
    return sorted(LOCAL.glob("*/*/run_metrics.json")) + sorted(LOCAL.glob("*/run_metrics.json"))


def load_metrics():
    rows = []
    for p in metrics_files():
        try:
            d = json.loads(p.read_text())
            if all(k in d for k in ["method", "order", "seed", "average_performance", "average_forgetting"]):
                rows.append(d)
        except Exception:
            pass
    # de-duplicate cell, preferring the last file read
    unique = {}
    for d in rows:
        unique[(d["method"], int(d["order"]), int(d["seed"]))] = d
    return list(unique.values())


def meanstd(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def aggregate(rows):
    grouped = {}
    for d in rows:
        grouped.setdefault(d["method"], []).append(d)
    summary = {}
    for m, ds in grouped.items():
        ap = [float(x["average_performance"]) for x in ds]
        af = [float(x["average_forgetting"]) for x in ds]
        summary[m] = {
            "n": len(ds), "ap_mean": meanstd(ap)[0], "ap_std": meanstd(ap)[1],
            "af_mean": meanstd(af)[0], "af_std": meanstd(af)[1],
            "gpu_hours": sum(float(x.get("gpu_hours", 0)) for x in ds),
            "peak_gpu_memory_mb": max([float(x.get("gpu_memory_mb_peak_observed") or 0) for x in ds] or [0]),
            "cells": sorted(({"order": int(x["order"]), "seed": int(x["seed"]), "ap": float(x["average_performance"]), "af": float(x["average_forgetting"])} for x in ds), key=lambda z: (z["seed"], z["order"])),
        }
    paper = {"muon": {"ap": 89.20, "af": 7.56, "af_std": 0.90}, "fogo": {"ap": 90.24, "af": 4.21, "af_std": 0.85}}
    verdict = "inconclusive"
    reason = "Muon/FOGO cells incomplete."
    if "muon" in summary and "fogo" in summary and summary["muon"]["n"] == 6 and summary["fogo"]["n"] == 6:
        gap = summary["muon"]["af_mean"] - summary["fogo"]["af_mean"]
        apdiff = summary["fogo"]["ap_mean"] - summary["muon"]["ap_mean"]
        if gap >= 2.0 and apdiff >= -0.5:
            verdict = "verified"
        elif gap < 1.0 or apdiff < -1.0:
            verdict = "falsified"
        else:
            verdict = "inconclusive"
        reason = f"AF gap Muon-FOGO={gap:.2f} points; AP difference FOGO-Muon={apdiff:.2f} points."
    return {"rows": rows, "summary": summary, "paper": paper, "verdict": verdict, "reason": reason}


def parse_task_rows(log):
    rows = []
    if not log.exists(): return rows
    txt = log.read_text(errors="ignore")
    for line in txt.splitlines():
        if "per-task acc" in line:
            vals = [float(x[1]) for x in re.findall(r"T(\d+)=([\d.]+)", line)]
            if vals: rows.append(vals)
    return rows


def forgetting_curves(rows):
    curves = {}
    for m in METHODS:
        finals, diags = {}, {}
        count = 0
        for d in rows:
            if d["method"] != m: continue
            candidates=[LOCAL / d["cell"] / "logs" / f"{d['cell']}.log", LOCAL / RUN_ID / d["cell"] / "logs" / f"{d['cell']}.log"]
            log=next((x for x in candidates if x.exists()),candidates[0])
            matrix = parse_task_rows(log)
            if not matrix or len(matrix[-1]) < 4: continue
            count += 1
            final = matrix[-1]
            for j in range(4):
                diag = matrix[j][j] if j < len(matrix) and j < len(matrix[j]) else final[j]
                diags[j] = diags.get(j, 0) + diag
                finals[j] = finals.get(j, 0) + final[j]
        if count:
            curves[m] = [{"domain": j, "peak": diags[j]/count*100, "final": finals[j]/count*100, "drop": (diags[j]-finals[j])/count*100} for j in range(4)]
    return curves


def write_outputs(a):
    OUT.mkdir(exist_ok=True)
    rows, summary = a["rows"], a["summary"]
    with (OUT/"per_run_metrics.csv").open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=["method","order","seed","average_performance","average_forgetting","backward_transfer","elapsed_s","gpu_hours","gpu_memory_mb_peak_observed"])
        w.writeheader()
        for d in sorted(rows,key=lambda x:(x["method"],x["seed"],x["order"])):
            w.writerow({k:d.get(k) for k in w.fieldnames})
    (OUT/"summary.json").write_text(json.dumps(a,indent=2,sort_keys=True))
    lines=["# FOGO PACS reproduction results","",f"Verdict: **{a['verdict'].upper()}** — {a['reason']}","",
           "| method | n | AP mean±std | AF mean±std | GPU-hours | peak observed GPU memory |","|---|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        if m in summary:
            s=summary[m]; lines.append(f"| {m} | {s['n']} | {s['ap_mean']:.2f}±{s['ap_std']:.2f} | {s['af_mean']:.2f}±{s['af_std']:.2f} | {s['gpu_hours']:.3f} | {s['peak_gpu_memory_mb']:.0f} MiB |")
    lines += ["", "Paper target: Muon AF 7.56±0.90 / AP 89.20; FOGO AF 4.21±0.85 / AP 90.24.", "",
              "Scope: full official protocol (ER buffer 100, 15 epochs/domain, three orders, seeds 0/1), but Python 3.12 is a disclosed deviation because Modal no longer supports the upstream-tested Python 3.10 image.", "",
              f"Parallel Modal app: `ap-bUNWiaPi0nAbAW0ndH04V5`; run id `{RUN_ID}`. An earlier sequential launcher was stopped after its first nearly-complete Adam cell to avoid roughly 8 extra wall-clock hours; its partial cost is disclosed in the compute ledger."]
    (OUT/"RESULTS.md").write_text("\n".join(lines))


def dashboard(a):
    curves = forgetting_curves(a["rows"])
    data = json.dumps({"summary":a["summary"],"curves":curves,"verdict":a["verdict"],"reason":a["reason"]})
    html = f'''<!doctype html><meta charset=utf-8><title>FOGO reproduction audit</title><style>body{{font-family:system-ui;margin:28px;max-width:1120px;line-height:1.45}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:7px}}th{{background:#eef}}button{{margin:4px;padding:8px 12px}}.warn{{background:#fff3c4;padding:10px;border-left:5px solid #d8a000}}pre{{background:#f6f6f6;padding:10px;overflow:auto}}svg{{border:1px solid #ddd}}</style>
<h1>FOGO on PACS domain-incremental learning — public reproduction audit</h1><p id=verdict></p><div class=warn><b>Build entry:</b> interactive forgetting explainer driven by the real per-domain task-accuracy logs. Choose a method; bars compare peak accuracy immediately after learning each domain with final accuracy after all four domains.</div><div id=buttons></div><svg id=chart width=1000 height=300></svg><pre id=explain></pre><h2>Aggregate AP/AF</h2><div id=table></div><h2>Reproduction setup</h2><ul><li>Official upstream <code>cruiseresearchgroup/FOGO</code> commit <code>59a769f53c781c7ce5351551b1a4e948f6ca1619</code>, run script unchanged.</li><li>PACS source <code>flwrlabs/pacs</code> revision <code>394113073258ead631f617d2e13bb377c0715c4b</code>, converted at runtime; images are not redistributed.</li><li>Full protocol: ER buffer 100, replay batch 32, lr 5e-5, batch 32, 15 epochs/domain, orders 0/1/2, seeds 0/1, ImageNet-pretrained ResNet-18.</li><li>Environment: Python 3.12 (disclosed deviation from upstream-tested Python 3.10 because Modal client 1.7.0 dropped Python 3.10 images), torch 2.9.1, torchvision 0.24.1, numpy 1.26.4, datasets 2.21.0, pyarrow 17.0.0.</li><li>Modal parallel app <code>ap-bUNWiaPi0nAbAW0ndH04V5</code>, run <code>{RUN_ID}</code>; one T4 container per method/order/seed cell.</li></ul><h2>Rerun</h2><pre>cd reproduce
modal run modal_parallel.py --mode dry-run
modal run modal_parallel.py --mode smoke
modal run modal_parallel.py --mode full-with-adam</pre><p><a href="https://huggingface.co/datasets/kushagragupta1998/neurips26-repro-2606.10406-results">Complete results dataset and raw logs</a></p>
<script>const D={data};const colors={{peak:'#7aa6ff',final:'#e86c5d'}};function esc(x){{return String(x).replace(/[&<>]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[c]))}}function draw(m){{let c=D.curves[m]||[];let svg='';c.forEach((r,i)=>{{let x=70+i*220;[ ['peak',r.peak],['final',r.final] ].forEach((z,k)=>{{let h=(z[1]||0)*2.4,y=270-h;svg+=`<rect x="${{x+k*70}}" y="${{y}}" width="48" height="${{h}}" fill="${{colors[z[0]]}}"><title>${{z[0]}} ${{z[1].toFixed(2)}}%</title></rect>`}});svg+=`<text x="${{x+25}}" y="292">domain ${{i}}</text><text x="${{x}}" y="15" font-size="12">drop ${{r.drop.toFixed(1)}} pt</text>`}});document.getElementById('chart').innerHTML=svg;document.getElementById('explain').textContent=m+': blue is peak/own-domain accuracy near first learning; red is final accuracy after all domains. The gap is catastrophic forgetting. Lower gap is better.'}}document.getElementById('buttons').innerHTML=Object.keys(D.curves).map(m=>`<button onclick="draw('${{m}}')">${{m}}</button>`).join('');document.getElementById('verdict').innerHTML='<h2>Verdict: '+esc(D.verdict.toUpperCase())+'</h2><p>'+esc(D.reason)+'</p>';document.getElementById('table').innerHTML='<table><tr><th>method</th><th>n</th><th>AP</th><th>AF</th><th>GPU-hours</th></tr>'+Object.entries(D.summary).map(([m,s])=>`<tr><td>${{m}}</td><td>${{s.n}}</td><td>${{s.ap_mean.toFixed(2)}}±${{s.ap_std.toFixed(2)}}</td><td>${{s.af_mean.toFixed(2)}}±${{s.af_std.toFixed(2)}}</td><td>${{s.gpu_hours.toFixed(3)}}</td></tr>`).join('')+'</table>';if(Object.keys(D.curves).length)draw('fogo' in D.curves?'fogo':Object.keys(D.curves)[0]);</script>'''
    (ROOT/'index.html').write_text(html,encoding='utf-8')
    readme='''---
title: FOGO PACS reproduction
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
tags:
  - neurips-2026-repro-hackathon
  - neurips-2026-repro
  - reproducibility
  - modal
---
# FOGO PACS reproduction

Public audit dashboard, interactive forgetting explainer, exact environment, verdict, compute ledger, and links to complete logs. The main evidence is in the companion public results dataset.
'''
    (ROOT/'README.md').write_text(readme,encoding='utf-8')


def upload(a):
    from huggingface_hub import HfApi
    api=HfApi()
    # Copy analysis into results tree, then upload complete raw artifacts.
    resdir=ROOT/'results'
    for p in OUT.glob('*'): shutil.copy2(p,resdir/p.name)
    api.upload_folder(folder_path=str(resdir),repo_id=DATASET,repo_type='dataset',commit_message='Publish complete FOGO reproduction results',ignore_patterns=['modal_parallel_full/**/data/**'])
    api.upload_folder(folder_path=str(ROOT),repo_id=SPACE,repo_type='space',commit_message='Publish FOGO reproduction audit and forgetting explainer',ignore_patterns=['results/modal_parallel_full/**','results/2026*/**','paper_sources/**','**/__pycache__/**'])


def trace():
    from huggingface_hub import HfApi
    tdir=Path('agent_trace_export');tdir.mkdir(exist_ok=True)
    txt='''# Public agent trace — NeurIPS 2026 reproduction projects\n\nThis is a structured, privacy-scrubbed trace of the agentic reproduction work. It preserves decisions, commands, failures, app IDs, and artifact locations while removing tokens, personal paths, private links, and invite codes.\n\n## Major chronology\n\n1. Verified hackathon rules, paper list, duplicate policy, compute constraints, and artifact requirements.\n2. Selected FOGO (2606.10406) and SDS-LoRA Stanford Cars (2606.16454); rejected switching both projects after comparing effect sizes, official code availability, dataset risk, and compute cost.\n3. Built and dry-run-validated Modal harnesses; no GPU spend before smoke tests.\n4. SDS-LoRA smoke passed all six method wirings; full 36-run matrix completed under Modal app ap-7O6vLYA1Sb5zcFmX66Bzwt.\n5. FOGO smoke initially failed because datasets 3.6.0/pyarrow conflicted with NumPy 1.26.4; fixed with datasets 2.21.0 and pyarrow 17.0.0. Failure evidence preserved.\n6. FOGO smoke passed under app ap-0BFuvKAOQid60BIsZJiSt7.\n7. FOGO full sequential run launched under ap-odVF53lFTuPuOaDxVxVEJp, then was stopped after the first cell because sequential execution would take many hours. A parallel one-cell-per-container replacement was launched under ap-bUNWiaPi0nAbAW0ndH04V5; the duplicate/partial compute is disclosed in the ledger.\n8. Public result datasets and static audit/explainer Spaces were generated and uploaded. Final numerical verdicts are in each Space rather than this trace.\n\n## Privacy scrub\n\nNo HF/Modal tokens, personal invite links, e-mail addresses, or local user paths are intentionally included. Local machine paths are represented only as `<LOCAL_PATH>` when unavoidable.\n'''
    (tdir/'AGENT_TRACE.md').write_text(txt)
    (tdir/'trace_manifest.json').write_text(json.dumps({'papers':['2606.10406','2606.16454'],'scrubbed':True,'harness':'Devin CLI / SWE-2.1 Max','human_involvement':'steering'},indent=2))
    HfApi().upload_folder(folder_path=str(tdir),path_in_repo='neurips26-repro',repo_id=TRACE,repo_type='dataset',commit_message='Publish scrubbed agent trace')


def main():
    deadline=time.time()+6*3600
    while time.time()<deadline:
        download()
        rows=load_metrics()
        print('completed cells',len(rows),flush=True)
        if len(rows)>=18:
            break
        time.sleep(180)
    rows=load_metrics()
    a=aggregate(rows)
    write_outputs(a)
    dashboard(a)
    if len(rows)>=18:
        upload(a)
        trace()
        print('PUBLISHED',a['verdict'],a['reason'],flush=True)
    else:
        print('INCOMPLETE',len(rows),flush=True)

if __name__=='__main__':
    main()
