"""Run all original OPT-1.3B quantization comparisons without reducing budgets."""
import ast
import gc
import hashlib
import json
import math
import random
import subprocess
import traceback
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

out = Path('lab4-quantization-results')
out.mkdir(exist_ok=True)
summary = dict(source_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               model_id='facebook/opt-1.3b', model_revision='3f5c25d0bc631cb57ac65913f76e22c2dfb61d62',
               device='cpu', dtype='float32', weight_bits=3, group_size=128,
               evaluation_windows=40, window_tokens=2048, predicted_tokens=40*2047,
               calibration_dataset='mit-han-lab/pile-val-backup', calibration_samples=256,
               calibration_block_size=512, calibration_shuffle_seed=42,
               auto_scale_grid=[i/20 for i in range(20)], results=[], formal_submission=False,
               storage_note='FP32 pseudo quantization; theoretical bit counts are not actual packed storage or speedups.')

def save():
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')

try:
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    torch.set_num_threads(2)
    nb = json.loads(Path('lab4.ipynb').read_text())
    ns = dict(torch=torch, nn=nn, tqdm=tqdm, load_dataset=load_dataset, partial=partial)
    selected = {'evaluate', 'get_model_size', 'pseudo_quantize_tensor', 'pseudo_quantize_model_weight',
                'get_calib_dataset', 'get_calib_feat', 'pseudo_quantize_model_salient_weight_fp16',
                'pseudo_quantize_model_random_weight_fp16', 'pseudo_quantize_model_weight_scaleup',
                'scale_ln_fcs', 'scale_fc_fc', 'auto_scale_block', 'pseudo_quantize_model_weight_auto_scale'}
    found = set()
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        try:
            tree = ast.parse(''.join(cell['source']))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in selected:
                exec(compile(ast.Module(body=[node], type_ignores=[]), 'lab4.ipynb:original-functions', 'exec'), ns)
                found.add(node.name)
    assert found == selected, selected-found
    original_dataset = ns['get_calib_dataset']
    def recorded_dataset(*args, **kwargs):
        samples = original_dataset(*args, **kwargs)
        summary['calibration_actual_blocks'] = len(samples)
        summary['calibration_actual_tokens'] = sum(x.numel() for x in samples)
        summary['calibration_token_sha256'] = hashlib.sha256(b''.join(x.numpy().tobytes() for x in samples)).hexdigest()
        save()
        return samples
    ns['get_calib_dataset'] = recorded_dataset
    tokenizer = AutoTokenizer.from_pretrained(summary['model_id'], revision=summary['model_revision'], use_fast=False)
    def fresh_model():
        return AutoModelForCausalLM.from_pretrained(summary['model_id'], revision=summary['model_revision'], dtype=torch.float32).to('cpu').eval()
    model = fresh_model()
    input_feat = ns['get_calib_feat'](model, tokenizer)
    torch.save(input_feat, out/'original-calibration-features.pt')
    summary['calibration_features_sha256'] = hashlib.sha256((out/'original-calibration-features.pt').read_bytes()).hexdigest()
    summary['calibrated_linear_modules'] = len(input_feat)
    del model
    gc.collect()
    experiments = [('plain_3bit', 'pseudo_quantize_model_weight', {}),
                   ('salient_1percent', 'pseudo_quantize_model_salient_weight_fp16', {'input_feat': input_feat}),
                   ('random_1percent', 'pseudo_quantize_model_random_weight_fp16', {'input_feat': input_feat})]
    experiments += [(f'scale_{scale}', 'pseudo_quantize_model_weight_scaleup', {'input_feat': input_feat, 'scale_factor': scale}) for scale in [1, 2, 3, 4]]
    experiments += [('auto_scale_20ratios', 'pseudo_quantize_model_weight_auto_scale', {'input_feat': input_feat})]
    for name, function, kwargs in experiments:
        print('BEGIN_ORIGINAL_EXPERIMENT', name, flush=True)
        torch.manual_seed(0)
        model = fresh_model()
        ns[function](model, w_bit=3, q_group_size=128, **kwargs)
        ppl = float(ns['evaluate'](model, tokenizer))
        assert math.isfinite(ppl) and ppl > 0, (name, ppl)
        result = dict(experiment=name, perplexity=ppl,
                      original_size_estimate_bits=ns['get_model_size'](model, data_width=3, group_size=128),
                      actual_parameter_storage_bytes=sum(p.numel()*p.element_size() for p in model.parameters()))
        summary['results'].append(result)
        save()
        print('ORIGINAL_QUANTIZATION_RESULT', json.dumps(result), flush=True)
        del model
        gc.collect()
    summary['status'] = 'eight_original_quantization_comparisons_completed'
except Exception as error:
    summary.update(status='failed', error_type=type(error).__name__, error=str(error))
    traceback.print_exc()
    raise
finally:
    save()
