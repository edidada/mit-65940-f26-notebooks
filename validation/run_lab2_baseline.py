"""Execute the notebook's real-model baseline on Actions with an explicit CPU adapter."""
import ast
import json
import math
import os
from pathlib import Path
import random
import subprocess
import traceback

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path('lab2-baseline-results')
OUT.mkdir(exist_ok=True)
MODEL_ID = 'google/gemma-3-270m-it'
metadata = {
    'source_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'model_id': MODEL_ID,
    'device': 'cpu',
    'device_adapter': 'Original CUDA requirement is not executed; original FP32 model and evaluation functions run on CPU.',
    'scope': 'Real dense model baseline only; pruning, finetuning, GPU timing and full Lab2 acceptance remain pending.',
    'formal_submission': False,
}
try:
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    notebook = json.loads(Path('lab2.ipynb').read_text(encoding='utf-8'))
    namespace = dict(torch=torch, nn=torch.nn, Dataset=Dataset, load_dataset=load_dataset,
                     AutoModelForCausalLM=AutoModelForCausalLM, AutoTokenizer=AutoTokenizer,
                     tqdm=tqdm, device='cpu')
    selected = {'LMDataset', 'get_wikitext_data', 'load_model_tokenizer', 'evaluate',
                'get_num_parameters', 'get_model_size'}
    extracted = []
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in selected:
                extracted.append(node)
    assert {node.name for node in extracted} == selected
    exec(compile(ast.Module(body=extracted, type_ignores=[]), 'lab2.ipynb:original-functions', 'exec'), namespace)
    model, tokenizer = namespace['load_model_tokenizer'](MODEL_ID, None)
    metadata['model_revision'] = getattr(model.config, '_commit_hash', None)
    metadata['parameter_count'] = namespace['get_num_parameters'](model)
    metadata['dense_model_bits'] = namespace['get_model_size'](model)
    namespace['test_encodings'] = namespace['get_wikitext_data'](tokenizer, 'test')
    tokens = min(namespace['test_encodings'].input_ids.size(1), 4000)
    metadata['input_tokens'] = tokens
    metadata['predicted_tokens'] = tokens - 1
    metadata['dense_ppl'] = namespace['evaluate'](model)
    assert tokens == 4000 and math.isfinite(metadata['dense_ppl']) and metadata['dense_ppl'] > 0
    metadata['status'] = 'baseline_completed'
    print(json.dumps(metadata, indent=2), flush=True)
except Exception as error:
    metadata.update(status='failed', error_type=type(error).__name__, error=str(error))
    traceback.print_exc()
    raise
finally:
    (OUT / 'summary.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
