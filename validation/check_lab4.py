"""Independent quantization checks and unchanged notebook public checks; no OPT inference."""
import ast,copy,contextlib,io,json,math,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
nb=json.loads(Path('lab4.ipynb').read_text());ns=dict(torch=torch,nn=nn,plt=plt,ListedColormap=ListedColormap)
for cell in nb['cells']:
 if cell['cell_type']!='code':continue
 try:tree=ast.parse(''.join(cell['source']))
 except SyntaxError:continue
 for node in tree.body:
  if isinstance(node,ast.FunctionDef):exec(compile(ast.Module(body=[node],type_ignores=[]),'lab4.ipynb:functions','exec'),ns)
class Checks(unittest.TestCase):
 def test_original_public_checks(self):
  stream=io.StringIO()
  with contextlib.redirect_stdout(stream):ns['test_linear_quantize']();ns['test_quantized_fc']()
  self.assertEqual(stream.getvalue().count('* Test passed.'),2);plt.close('all')
 def test_round_shift_saturation_and_channel_scale(self):
  x=torch.tensor([[-9.,-.5,0.,.5,9.]])
  self.assertTrue(ns['linear_quantize'](x,3,.5,-1).equal(torch.tensor([[-4,-2,-1,0,3]],dtype=torch.int8)))
  weights=torch.tensor([[0.,0.,0.],[-7.,0.,7.]])
  q,s,z=ns['linear_quantize_weight_per_channel'](weights,4)
  torch.testing.assert_close(s,torch.ones(2,1));self.assertEqual(z,0)
  self.assertTrue(q.equal(weights.to(torch.int8)));self.assertTrue(torch.isfinite(s).all())
 def test_asymmetric_scale_and_constant_finite(self):
  s,z=ns['get_quantization_scale_and_zero_point'](torch.tensor([-1.,2.]),4)
  self.assertAlmostEqual(s,.2);self.assertEqual(z,-3)
  for value in [0.,2.,-2.]:
   x=torch.full((2,3),value);s,z=ns['get_quantization_scale_and_zero_point'](x,8)
   self.assertTrue(math.isfinite(s) and s>0);self.assertTrue(-128<=z<=127)
   self.assertTrue(torch.isfinite(ns['linear_quantize'](x,8,s,z).float()).all())
 def test_integer_fc_against_scalar_oracle(self):
  x=torch.tensor([[3,-2,5],[-4,1,2]],dtype=torch.int8);w=torch.tensor([[2,-3,1],[-1,4,-2]],dtype=torch.int8)
  scales=torch.tensor([[.25],[.5]]);expected=[]
  for row in x.tolist():
   expected.append([max(-128,min(127,round(sum((row[k]-2)*wc[k] for k in range(3))*.5*scales[j].item()/.25-3))) for j,wc in enumerate(w.tolist())])
  actual=ns['quantized_linear'](x,w,8,8,2,-3,.5,scales,.25)
  self.assertTrue(actual.equal(torch.tensor(expected,dtype=torch.int8)))
 def test_salient_and_random_channel_restoration(self):
  torch.manual_seed(5);base=nn.Sequential(nn.Linear(200,3,bias=False));original=base[0].weight.detach().clone();importance=torch.arange(200,dtype=torch.float)
  features={'0':[importance]};quant=ns['pseudo_quantize_tensor'](original,3,100)
  salient=copy.deepcopy(base);ns['pseudo_quantize_model_salient_weight_fp16'](salient,3,100,features)
  self.assertTrue(torch.equal(salient[0].weight[:,198:],original[:,198:]));torch.testing.assert_close(salient[0].weight[:,:198],quant[:,:198])
  random_model=copy.deepcopy(base)
  with patch.object(torch,'randperm',return_value=torch.arange(199,-1,-1)):
   ns['pseudo_quantize_model_random_weight_fp16'](random_model,3,100,features)
  torch.testing.assert_close(random_model[0].weight,salient[0].weight)
 def test_scaleup_matches_explicit_quantize_then_divide(self):
  torch.manual_seed(8);model=nn.Sequential(nn.Linear(200,2,bias=False));original=model[0].weight.detach().clone();features={'0':[torch.arange(200,dtype=torch.float)]}
  scaled=original.clone();scaled[:,198:]*=2;expected=ns['pseudo_quantize_tensor'](scaled,3,100);expected[:,198:]/=2
  ns['pseudo_quantize_model_weight_scaleup'](model,3,100,features,2)
  torch.testing.assert_close(model[0].weight,expected)
 def test_scaling_reparameterizations_preserve_outputs(self):
  torch.manual_seed(11);ln=nn.LayerNorm(4);fcs=[nn.Linear(4,3),nn.Linear(4,2)];x=torch.randn(5,4);before=[fc(ln(x)).detach() for fc in fcs];scales=torch.tensor([.5,1.,2.,4.])
  ns['scale_ln_fcs'](ln,fcs,scales)
  for fc,expected in zip(fcs,before):torch.testing.assert_close(fc(ln(x)),expected)
  first=nn.Linear(4,6);second=nn.Linear(6,3);expected=second(first(x)).detach()
  ns['scale_fc_fc'](first,second,torch.tensor([.5,1.,2.,3.,4.,5.]));torch.testing.assert_close(second(first(x)),expected)
 def test_auto_scale_search_restores_original_cpu_weights(self):
  tree=ast.parse(''.join(nb['cells'][88]['source']));outer=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='auto_scale_block');node=next(n for n in outer.body if isinstance(n,ast.FunctionDef))
  scope=dict(ns,w_bit=3,q_group_size=4);exec(compile(ast.Module(body=[node],type_ignores=[]),'lab4.ipynb:nested-scale-search','exec'),scope)
  torch.manual_seed(7);fc=nn.Linear(4,3);before=copy.deepcopy(fc.state_dict());x=torch.randn(2,5,4);x[:,:,0]=0
  # The nested helper inherits auto_scale_block's original @torch.no_grad context.
  with torch.no_grad():scales=scope['_search_module_scale'](fc,[fc],x)
  self.assertEqual(scales.shape,(4,));self.assertTrue(torch.isfinite(scales).all() and (scales>0).all())
  for key,value in fc.state_dict().items():torch.testing.assert_close(value,before[key],rtol=0,atol=0)
  sx=x.reshape(-1,4).abs().mean(0);losses=[];oracle=[]
  with torch.no_grad():
   reference=torch.nn.functional.linear(x,before['weight'],before['bias'])
   for i in range(20):
    scale=sx.pow(i/20).clamp(min=1e-4);scale=scale/(scale.max()*scale.min()).sqrt();weight=ns['pseudo_quantize_tensor'](before['weight']*scale,3,4)/scale
    losses.append((reference-torch.nn.functional.linear(x,weight,before['bias'])).float().square().mean().item());oracle.append(scale)
  torch.testing.assert_close(scales,oracle[min(range(20),key=losses.__getitem__)])
if __name__=='__main__':unittest.main(verbosity=2)
