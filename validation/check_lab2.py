import ast,json,unittest
from types import SimpleNamespace
import torch
from torch import nn
n=json.load(open('lab2.ipynb'));ns={'torch':torch}
for c in n['cells']:
 if c['cell_type']!='code':continue
 s=''.join(c['source'])
 if 'def fine_grained_prune(' in s or 'def get_magnitude_importance(' in s:
  tree=ast.parse(s);tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ['fine_grained_prune','get_magnitude_importance']]
  exec(compile(tree,'lab2.ipynb','exec'),ns)
class Checks(unittest.TestCase):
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
