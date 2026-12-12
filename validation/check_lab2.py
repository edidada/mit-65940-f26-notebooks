import ast,json,unittest,copy,io,contextlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from functools import partial
from types import SimpleNamespace
import torch
from torch import nn
n=json.load(open('lab2.ipynb'));ns={'torch':torch,'copy':copy,'partial':partial,'device':torch.device('cpu'),'plt':plt,'tqdm':lambda xs,**kwargs:xs}
for c in n['cells']:
 if c['cell_type']!='code':continue
 s=''.join(c['source'])
 if any(t in s for t in ['def fine_grained_prune(', 'def get_magnitude_importance(', 'class WandaPruner:', 'def get_wanda_importance(', 'def test_fine_grained_prune(', 'def get_sparsity(', 'def evaluate(model):']):
  tree=ast.parse(s);tree.body=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in ['fine_grained_prune','get_magnitude_importance','WandaPruner','get_wanda_importance','apply_structured_pruning','test_fine_grained_prune','get_sparsity','evaluate']]
  exec(compile(tree,'lab2.ipynb','exec'),ns)
class TinyMLP(nn.Module):
 def __init__(self):
  super().__init__();self.gate_proj=nn.Linear(4,3,bias=False);self.up_proj=nn.Linear(4,3,bias=False);self.down_proj=nn.Linear(3,4,bias=False)
 def forward(self,x):return self.down_proj(self.gate_proj(x).relu()*self.up_proj(x))
class TinyModel(nn.Module):
 def __init__(self):
  super().__init__();self.model=nn.Module();self.model.layers=nn.ModuleList([nn.Module()]);self.model.layers[0].mlp=TinyMLP()
 @property
 def device(self):return next(self.parameters()).device
 def forward(self,x):return self.model.layers[0].mlp(x)

class Checks(unittest.TestCase):
 def test_perplexity_window_boundary_and_token_weighting(self):
  class KnownLoss:
   device=torch.device('cpu')
   def eval(self):return self
   def __call__(self,input_ids,labels,attention_mask):
    self.seen.extend(input_ids.flatten().tolist())
    valid=labels[:,1:];valid=valid[valid!=-100].float()
    return SimpleNamespace(loss=valid.mean()/1000)
  model=KnownLoss();model.seen=[]
  ns['test_encodings']=SimpleNamespace(input_ids=torch.arange(4100).reshape(1,-1))
  got=ns['evaluate'](model)
  self.assertLessEqual(max(model.seen),3999)
  expected=torch.exp(torch.arange(1,4000).float().mean()/1000).item()
  self.assertAlmostEqual(got,expected,places=5)
 def fixture(self):
  torch.manual_seed(13);m=TinyModel();x=torch.tensor([[[1.,2.,0.,-1.],[2.,0.,3.,1.],[0.,1.,2.,3.]]])
  ns['test_encodings']=SimpleNamespace(input_ids=x)
  ns['get_wikitext_data']=lambda tokenizer,split:SimpleNamespace(input_ids=x)
  return m,x
 def test_wanda_masks_and_application(self):
  m,x=self.fixture();mlp=m.model.layers[0].mlp
  with torch.no_grad():down_input=mlp.gate_proj(x).relu()*mlp.up_proj(x)
  masks=ns['WandaPruner'].prune(m,None,[.5],3)
  for label,inp in [('gate_proj',x),('up_proj',x),('down_proj',down_input)]:
   layer=getattr(mlp,label);score=layer.weight.detach().abs()*inp.square().sum((0,1)).sqrt()
   expected=torch.ones_like(score,dtype=torch.bool)
   for row in range(score.shape[0]):
    ranked=sorted(range(score.shape[1]),key=lambda col:(float(score[row,col]),col))
    for col in ranked[:score.shape[1]//2]:expected[row,col]=False
   torch.testing.assert_close(masks['model.layers.0.mlp.'+label+'.weight'],expected)
   self.assertEqual(len(layer._forward_hooks),0)
  pruner=object.__new__(ns['WandaPruner']);pruner.masks=masks;pruner.apply(m)
  for name,weight in m.named_parameters():self.assertTrue((weight[~masks[name]]==0).all())
 def test_wanda_channel_scores(self):
  m,x=self.fixture();mlp=m.model.layers[0].mlp
  with torch.no_grad():activations=mlp.gate_proj(x).relu()*mlp.up_proj(x)
  expected=(mlp.down_proj.weight.detach().square().sum(0)*activations.square().sum((0,1))).sqrt()
  got=ns['get_wanda_importance'](m,None,3)
  torch.testing.assert_close(got[0],expected)
  self.assertEqual(len(mlp.down_proj._forward_hooks),0)
 def test_structured_pruning_coupled_shapes(self):
  m,x=self.fixture();sparse=ns['apply_structured_pruning','test_fine_grained_prune','get_sparsity','evaluate'](m,{0:torch.tensor([1.,3.,2.])},.5)
  mlp=sparse.model.layers[0].mlp
  self.assertEqual(mlp.gate_proj.out_features,2);self.assertEqual(mlp.up_proj.out_features,2);self.assertEqual(mlp.down_proj.in_features,2)
  self.assertEqual(m.model.layers[0].mlp.down_proj.in_features,3)
  self.assertEqual(tuple(sparse(x).shape),tuple(x.shape));self.assertTrue(torch.isfinite(sparse(x)).all())

 def test_original_public_pruning_checks(self):
  output=io.StringIO()
  with contextlib.redirect_stdout(output):
   ns['test_fine_grained_prune']()
   ns['test_fine_grained_prune'](target_sparsity=.6,target_nonzeros=10)
  self.assertEqual(output.getvalue().count('* Test passed.'),2)
  self.assertNotIn('* Test failed.',output.getvalue());plt.close('all')
 def test_magnitude_pruning(self):
  fn=ns['fine_grained_prune'];x=torch.tensor([-4.,1.,-2.,3.]);mask=fn(x,.5)
  torch.testing.assert_close(x,torch.tensor([-4.,0.,0.,3.]))
  self.assertEqual(mask.tolist(),[True,False,False,True])
  for rate in [-1,0,.01]:
   x=torch.ones(3);self.assertTrue(ns['fine_grained_prune'](x,rate).all())
  x=torch.ones(3);self.assertFalse(fn(x,2).any());self.assertEqual(x.sum(),0)
 def test_tie_rule(self):
  x=torch.tensor([1.,-1.,2.,-2.]);mask=ns['fine_grained_prune'](x,.25)
  self.assertEqual(mask.tolist(),[False,False,True,True])
 def test_channel_norms(self):
  down=nn.Linear(3,2,bias=False)
  with torch.no_grad():down.weight.copy_(torch.tensor([[3.,0.,5.],[4.,2.,12.]]))
  layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=down))]
  got=ns['get_magnitude_importance'](SimpleNamespace(model=SimpleNamespace(layers=layers)))
  torch.testing.assert_close(got[0],torch.tensor([5.,2.,13.]))
if __name__=='__main__':unittest.main()
