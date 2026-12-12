"""Full original Lab0 training on Actions; CPU device adapter, unchanged notebook."""
import ast,json,os,random,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path('lab0-results');out.mkdir(exist_ok=True)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class DeviceAdapter(ast.NodeTransformer):
 def visit_Call(self,node):
  node=self.generic_visit(node)
  if isinstance(node.func,ast.Attribute) and node.func.attr=='cuda':
   return ast.copy_location(ast.Call(func=ast.Attribute(value=node.func.value,attr='to',ctx=ast.Load()),args=[ast.Name(id='device',ctx=ast.Load())],keywords=[]),node)
  return node
notebook=json.loads(Path('lab0.ipynb').read_text())
ns={'device':device}
for index in [8,10,13,17,23,24,37,39,41,44,46]:
 source=''.join(notebook['cells'][index]['source'])
 tree=ast.fix_missing_locations(DeviceAdapter().visit(ast.parse(source)))
 exec(compile(tree,f'lab0.ipynb:cell{index}','exec'),ns)
 if index==24:print('ORIGINAL_PUBLIC_SHAPE_ASSERTION_PASSED_WITH_DEVICE_ADAPTER',device,flush=True)
 if index==41:plt.savefig(out/'learning-rate.png');plt.close('all')
model,optimizer,scheduler=ns['model'],ns['optimizer'],ns['scheduler']
start=0;history=[];checkpoint=out/'checkpoint.pt'
if checkpoint.exists():
 state=torch.load(checkpoint,map_location=device,weights_only=False)
 model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
 start=state['epoch'];history=state['history'];random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'].cpu())
 if device.type=='cuda' and 'cuda_rng' in state:torch.cuda.set_rng_state_all(state['cuda_rng'])
print('FULL_DATA_COUNTS',len(ns['dataset']['train']),len(ns['dataset']['test']),flush=True)
assert len(ns['dataset']['train'])==50000 and len(ns['dataset']['test'])==10000
for epoch in range(start,ns['num_epochs']):
 began=time.time();ns['train'](model,ns['dataflow']['train'],ns['criterion'],optimizer,scheduler)
 metric=ns['evaluate'](model,ns['dataflow']['test']);history.append({'epoch':epoch+1,'accuracy':metric,'seconds':time.time()-began})
 state={'epoch':epoch+1,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'history':history,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state()}
 if device.type=='cuda':state['cuda_rng']=torch.cuda.get_rng_state_all()
 temp=out/'checkpoint.tmp';torch.save(state,temp);os.replace(temp,checkpoint)
 if metric>=max(r['accuracy'] for r in history):torch.save(model.state_dict(),out/'best-model.pt')
 (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
 print('LAB0_FULL_EPOCH',json.dumps(history[-1]),flush=True)
fig,ax=plt.subplots();ax.plot([r['epoch'] for r in history],[r['accuracy'] for r in history]);ax.set(xlabel='Epoch',ylabel='Full CIFAR-10 test accuracy (%)');fig.tight_layout();fig.savefig(out/'accuracy.png');plt.close(fig)
# Original 40-image qualitative visualization, with only the same device adapter.
exec(compile(ast.fix_missing_locations(DeviceAdapter().visit(ast.parse(''.join(notebook['cells'][53]['source'])))),'lab0.ipynb:cell53','exec'),ns)
plt.savefig(out/'predictions.png',bbox_inches='tight');plt.close('all')
summary={'epochs':len(history),'best_accuracy':max(r['accuracy'] for r in history),'final_accuracy':history[-1]['accuracy'],'device':str(device),'formal_submission':False,'criterion_met':max(r['accuracy'] for r in history)>92.5}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('LAB0_FULL_TRAINING_RESULT',json.dumps(summary),flush=True)
assert len(history)==20 and summary['criterion_met'],summary
