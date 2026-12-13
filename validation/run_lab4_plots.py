"""Save the original public fixtures and full layer-10 OPT weight histograms."""
import ast
import hashlib
import json
import math
import random
import subprocess
import traceback
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM

out = Path('lab4-plot-results')
out.mkdir(exist_ok=True)
summary = dict(source_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               model_id='facebook/opt-1.3b', model_revision='3f5c25d0bc631cb57ac65913f76e22c2dfb61d62',
               device='cpu', dtype='float32', layer_index=10, sample_ratio=1.0,
               figures=[], formal_submission=False)
try:
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    torch.set_num_threads(2)
    notebook = json.loads(Path('lab4.ipynb').read_text())
    scope = dict(torch=torch, nn=nn, plt=plt, ListedColormap=ListedColormap, math=math, np=np)
    required = {'test_linear_quantize', 'test_quantized_fc', 'get_quantized_range',
                'linear_quantize', 'get_quantization_scale_and_zero_point', 'linear_quantize_feature',
                'plot_weight_distribution', 'get_quantization_scale_for_weight',
                'linear_quantize_weight_per_channel', 'peek_linear_quantization', 'quantized_linear'}
    found = set()
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        try:
            tree = ast.parse(''.join(cell['source']))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in required:
                exec(compile(ast.Module(body=[node], type_ignores=[]), 'lab4.ipynb:original-plots', 'exec'), scope)
                found.add(node.name)
    assert found == required, required-found
    figure_names = iter(['original-linear-fixture', 'original-fc-fixture',
                         'opt-layer10-fp32', 'opt-layer10-4bit', 'opt-layer10-2bit'])
    def save_figure(*args, **kwargs):
        name = next(figure_names)
        figure = plt.gcf()
        path = out/(name+'.png')
        figure.savefig(path, dpi=130, bbox_inches='tight')
        summary['figures'].append(dict(name=name, file=path.name, axes=len(figure.axes),
                                       sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        plt.close(figure)
    plt.show = save_figure
    scope['test_linear_quantize']()
    scope['test_quantized_fc']()
    model = AutoModelForCausalLM.from_pretrained(summary['model_id'], revision=summary['model_revision'],
                                                dtype=torch.float32).to('cpu').eval()
    weights = {name: parameter for name, parameter in model.named_parameters()
               if 'layers.10.' in name and parameter.dim() > 1}
    assert len(weights) == 6, list(weights)
    original = {name: parameter.detach().clone() for name, parameter in weights.items()}
    summary['target_weight_shapes'] = {name: list(parameter.shape) for name, parameter in weights.items()}
    summary['target_weight_elements'] = sum(parameter.numel() for parameter in weights.values())
    summary['recovery_scope'] = 'Exact clones of all six layer-10 matrices; these are the only parameters changed by the original peek function.'
    @torch.no_grad()
    def recover_model():
        for name, parameter in weights.items():
            parameter.copy_(original[name])
    scope.update(model=model, recover_model=recover_model)
    scope['plot_weight_distribution'](model)
    scope['peek_linear_quantization'](layer_idx=10)
    assert all(torch.equal(parameter, original[name]) for name, parameter in weights.items())
    assert len(summary['figures']) == 5
    summary.update(status='five_original_figures_completed', original_weights_restored=True,
                   limitation='CPU pseudo quantization histograms and original fixture checks; no packed low-bit storage or speed claim.')
except Exception as error:
    summary.update(status='failed', error_type=type(error).__name__, error=str(error))
    traceback.print_exc()
    raise
finally:
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
