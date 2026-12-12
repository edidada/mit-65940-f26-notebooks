"""Independent CPU structure/gradient checks; full CIFAR training is separate."""
import ast,json,unittest
from collections import OrderedDict,defaultdict
import torch
from torch import nn

notebook=json.load(open('lab0.ipynb'))
source=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and 'class VGG(nn.Module):' in ''.join(c['source']))
module=ast.parse(source);module.body=[n for n in module.body if isinstance(n,ast.ClassDef)]
ns={'torch':torch,'nn':nn,'OrderedDict':OrderedDict,'defaultdict':defaultdict}
exec(compile(module,'lab0.ipynb','exec'),ns);VGG=ns['VGG']

class Checks(unittest.TestCase):
 def test_original_architecture_and_shape(self):
  torch.manual_seed(0);model=VGG().eval()
  self.assertEqual(sum(isinstance(m,nn.Conv2d) for m in model.modules()),8)
  self.assertEqual(sum(isinstance(m,nn.MaxPool2d) for m in model.modules()),4)
  self.assertEqual(sum(p.numel() for p in model.parameters()),9228362)
  with torch.no_grad():
   for batch in [1,3]:
    x=torch.randn(batch,3,32,32);features=model.backbone(x)
    self.assertEqual(tuple(features.shape),(batch,512,2,2))
    expected=model.classifier(features.flatten(2).mean(-1))
    torch.testing.assert_close(model(x),expected)
    self.assertEqual(tuple(model(x).shape),(batch,10))
 def test_training_gradients(self):
  torch.manual_seed(1);model=VGG();x=torch.randn(2,3,32,32)
  loss=nn.functional.cross_entropy(model(x),torch.tensor([1,8]));loss.backward()
  for p in model.parameters():
   self.assertIsNotNone(p.grad)
   self.assertTrue(torch.isfinite(p.grad).all())
  self.assertGreater(model.backbone.conv0.weight.grad.abs().sum().item(),0)
  self.assertGreater(model.classifier.weight.grad.abs().sum().item(),0)

if __name__=='__main__':unittest.main()
