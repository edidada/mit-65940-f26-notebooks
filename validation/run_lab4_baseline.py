"""Original OPT-1.3B dense baseline; all 40 original WikiText windows on Actions."""
import ast,json,math,subprocess,traceback
from pathlib import Path
import torch
from torch import nn
import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM,AutoTokenizer
out=Path('lab4-baseline-results');out.mkdir(exist_ok=True)
summary={'source_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'model_id':'facebook/opt-1.3b','device':'cpu','dtype':'float32','scope':'Dense baseline only; quantized model experiments and complete Lab4 pending.','formal_submission':False}
try:
 torch.manual_seed(0);torch.set_num_threads(2)
 notebook=json.loads(Path('lab4.ipynb').read_text());namespace=dict(torch=torch,nn=nn,tqdm=tqdm,load_dataset=load_dataset)
 selected={'evaluate','get_model_size'};found=set()
 for cell in notebook['cells']:
  if cell['cell_type']!='code':continue
  try:tree=ast.parse(''.join(cell['source']))
  except SyntaxError:continue
  for node in tree.body:
   if isinstance(node,ast.FunctionDef) and node.name in selected:
    exec(compile(ast.Module(body=[node],type_ignores=[]),'lab4.ipynb:original-functions','exec'),namespace);found.add(node.name)
 assert found==selected
 tokenizer=AutoTokenizer.from_pretrained(summary['model_id'],use_fast=False)
 model=AutoModelForCausalLM.from_pretrained(summary['model_id'],dtype=torch.float32).to('cpu')
 summary.update(model_revision=getattr(model.config,'_commit_hash',None),parameter_count=sum(p.numel() for p in model.parameters()),evaluation_windows=40,window_tokens=2048,predicted_tokens=40*2047)
 ppl=float(namespace['evaluate'](model,tokenizer));assert math.isfinite(ppl) and ppl>0
 summary.update(status='dense_baseline_completed',dense_ppl=ppl,original_size_estimate_bits=namespace['get_model_size'](model,data_width=32,group_size=128),actual_parameter_storage_bytes=sum(p.numel()*p.element_size() for p in model.parameters()))
 print(json.dumps(summary,indent=2),flush=True)
except Exception as e:
 summary.update(status='failed',error_type=type(e).__name__,error=str(e));traceback.print_exc();raise
finally:
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
