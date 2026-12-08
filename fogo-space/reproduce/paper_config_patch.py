"""Patch the FOGO PACS train.py inside a disposable Modal image.

The upstream repository auto-selects replay-specific/order-specific FOGO profiles.
The paper appendix instead states one PACS configuration with stronger long-term
protection. This patch inserts an opt-in FOGO_PAPER_CONFIG=1 override so we can
test the paper-described configuration as a transparent follow-up diagnostic. It
does not alter the pristine upstream checkout used for the primary reproduction.
"""
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit('usage: paper_config_patch.py /path/to/train.py')
path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
anchor = '        cfg.fogo.update(fogo_profile)\n'
if 'FOGO_PAPER_APPENDIX_OVERRIDE' in text:
    print('already patched')
    raise SystemExit(0)
if anchor not in text:
    raise SystemExit('patch anchor not found')
block = anchor + '''        if __import__('os').environ.get('FOGO_PAPER_CONFIG') == '1':
            # FOGO_PAPER_APPENDIX_OVERRIDE: values explicitly stated in the
            # paper appendix for PACS Domain-IL. Unspecified short-term filtering
            # values retain the upstream standalone-PACS defaults and are
            # disclosed in the reproduction report.
            cfg.fogo.update({
                'K_frz': 21,
                'head_K_frz': 12,
                'momentum': 0.95,
                'momentum_fast': 0.35,
                'ns_steps_slow': 5,
                'ns_steps_fast': 5,
                'xi': 0.3,
                'epsilon_st': 0.15,
                'epsilon_lt': 0.10,
                'gamma_lt': 0.6,
                'head_gamma_lt': 0.4,
                'beta_ema': 0.95,
                'reset_every': 50,
                'reset_threshold': 0.03,
                'lambda_prox': 1.0,
                'update_scale': 0.1,
                'head_update_scale': 0.1,
                'gamma_st_min': 0.1,
                'gamma_st_max': 0.3,
                'cb_drift_weight': 0.5,
                'stage_freeze_quotas': {
                    'backbone.stem': 21,
                    'backbone.layer1': 21,
                    'backbone.layer2': 21,
                    'backbone.layer3': 21,
                    'backbone.layer4': 21,
                    'head.classifier': 12,
                },
            })
            print('[FOGO-PACS] FOGO_PAPER_APPENDIX_OVERRIDE active')
'''
path.write_text(text.replace(anchor, block, 1), encoding="utf-8")
print('patched', path)
