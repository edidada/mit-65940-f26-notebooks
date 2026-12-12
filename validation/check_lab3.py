"""Independent Lab3 checks using small fixtures, not VWW search acceptance."""
import ast,copy,json,os,random,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

class Progress:
    def __init__(self, iterable=None, total=None, **kwargs): self.iterable=iterable
    def __iter__(self): return iter(self.iterable)
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def update(self,*args): pass
    def set_postfix(self,*args): pass

notebook=json.loads(Path('lab3.ipynb').read_text())
ns=dict(torch=torch,nn=nn,np=np,os=os,copy=copy,random=random,tqdm=Progress)
names={'AnalyticalEfficiencyPredictor','AccuracyPredictor','RandomSearcher','EvolutionSearcher','search_and_measure_acc'}
for cell in notebook['cells']:
    if cell['cell_type']!='code':continue
    source=''.join(cell['source'])
    try:tree=ast.parse(source)
    except SyntaxError:continue
    for node in tree.body:
        if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),'lab3.ipynb:original-implementation','exec'),ns)
assert names<=ns.keys()

class Efficiency:
    def get_efficiency(self,s):return {'millionMACs':s.get('cost',1)}
    def satisfy_constraint(self,m,t):return all(m[k]<=v for k,v in t.items())

class Predictor:
    def predict_acc(self,samples):return torch.tensor([s['score'] for s in samples])

class Checks(unittest.TestCase):
    def test_efficiency_api_shape_units_and_constraints(self):
        class Supernet:
            def set_active_subnet(self,**spec):self.spec=spec
            def get_active_subnet(self):return 'actual-subnet-handle'
        calls=[]
        def macs(net,shape):calls.append(('macs',net,shape));return 60000000
        def peak(net,shape):calls.append(('memory',net,shape));return 250*1024
        with patch.dict(ns,count_net_flops=macs,count_peak_activation_size=peak):
            net=Supernet();p=ns['AnalyticalEfficiencyPredictor'](net)
            spec={'image_size':112,'ks':[3,5]};result=p.get_efficiency(spec)
            self.assertEqual(result,{'millionMACs':60,'KBPeakMemory':250})
            self.assertEqual(calls,[('macs','actual-subnet-handle',(1,3,112,112)),('memory','actual-subnet-handle',(1,3,112,112))])
            self.assertEqual(net.spec,spec)
            self.assertTrue(p.satisfy_constraint(result,{'millionMACs':60,'KBPeakMemory':250}))
            self.assertFalse(p.satisfy_constraint(result,{'KBPeakMemory':249}))
    def test_mlp_dimensions_forward_and_fixed_base_accuracy(self):
        encoder=SimpleNamespace(n_dim=2,arch2feature=lambda s:s['feature'])
        model=ns['AccuracyPredictor'](encoder,hidden_size=2,n_layers=3,device='cpu')
        linear=[m for m in model.layers if isinstance(m,nn.Linear)]
        self.assertEqual([(m.in_features,m.out_features) for m in linear],[(2,2),(2,2),(2,2),(2,1)])
        self.assertEqual(sum(isinstance(m,nn.ReLU) for m in model.layers),3)
        with torch.no_grad():
            for m in linear:
                m.weight.fill_(1)
                if m.bias is not None:m.bias.zero_()
            model.base_acc.fill_(.25)
        self.assertFalse(model.base_acc.requires_grad)
        torch.testing.assert_close(model.predict_acc([{'feature':[1,2]},{'feature':[-1,-2]}]),torch.tensor([24.25,.25]))
    def test_original_ten_epoch_training_and_no_grad_validation(self):
        torch.manual_seed(3)
        model=ns['AccuracyPredictor'](SimpleNamespace(n_dim=2),hidden_size=8,device='cpu')
        data=torch.linspace(-1,1,32).reshape(16,2);labels=torch.full((16,),.8)
        train=DataLoader(TensorDataset(data,labels),batch_size=4,shuffle=False)
        with torch.no_grad():model.base_acc.add_(.75);initial=(model(data)-labels).abs().mean().item();model.base_acc.zero_()
        grad_modes=[];handle=model.register_forward_pre_hook(lambda m,_:grad_modes.append((m.training,torch.is_grad_enabled())))
        with tempfile.TemporaryDirectory() as tmp:
            scope=dict(ns,acc_predictor=model,device='cpu',base_acc=.75,train_loader=train,valid_loader=train,acc_pred_checkpoint_path=str(Path(tmp)/'predictor.pth'))
            exec(compile(''.join(notebook['cells'][48]['source']),'lab3.ipynb:training-cell','exec'),scope)
            self.assertTrue(Path(scope['acc_pred_checkpoint_path']).exists())
        handle.remove()
        with torch.no_grad():final=(model(data)-labels).abs().mean().item()
        self.assertLess(final,initial)
        self.assertEqual(grad_modes.count((True,True)),40)
        self.assertEqual(grad_modes.count((False,False)),40)
        self.assertAlmostEqual(model.base_acc.item(),.75)
    def test_random_search_rejects_infeasible_and_selects_best(self):
        samples=iter([{'cost':9,'score':.99},{'cost':1,'score':.2},{'cost':2,'score':.8},{'cost':1,'score':.5}])
        predictor=Predictor();predictor.arch_encoder=SimpleNamespace(random_sample_arch=lambda:next(samples))
        acc,spec=ns['RandomSearcher'](Efficiency(),predictor).run_search({'millionMACs':2},n_subnets=3)
        self.assertAlmostEqual(acc.item(),.8,places=6);self.assertEqual(spec,{'cost':2,'score':.8})
    def test_crossover_uses_both_parents_without_mutating_them(self):
        search=ns['EvolutionSearcher'](Efficiency(),Predictor())
        a={'image_size':96,'ks':[3,5],'cost':1};b={'image_size':160,'ks':[7,3],'cost':2}
        before=copy.deepcopy((a,b));choices=iter([160,3,3,1])
        with patch.object(random,'choice',side_effect=lambda options:next(choices)):
            child,_=search.crossover_sample(a,b,{'millionMACs':2})
        self.assertEqual(child,{'image_size':160,'ks':[3,3],'cost':1});self.assertEqual((a,b),before)
        child['ks'][0]=9;self.assertEqual(a['ks'],[3,5])
    def test_evolution_keeps_best_parent_and_includes_final_children(self):
        initial=iter([.2,.8,.4,.6]);mutated=iter([.9,.7,1.0,.1]);crossed=iter([.3,.5,.4,.2]);seen=[]
        class Search(ns['EvolutionSearcher']):
            def random_valid_sample(self,constraint):return {'score':next(initial)},{}
            def mutate_sample(self,sample,constraint):seen.append(sample['score']);return {'score':next(mutated)},{}
            def crossover_sample(self,a,b,constraint):return {'score':next(crossed)},{}
        random.seed(0);np.random.seed(0)
        search=Search(Efficiency(),Predictor(),population_size=4,max_time_budget=2,parent_ratio=.5,mutation_ratio=.5)
        score,spec=search.run_search({})
        self.assertAlmostEqual(score,1.0);self.assertEqual(spec,{'score':1.0})
        self.assertTrue(all(abs(x-.8)<1e-6 or abs(x-.6)<1e-6 for x in seen[:2]))
        self.assertTrue(all(abs(x-.9)<1e-6 or abs(x-.8)<1e-6 for x in seen[2:]))
    def test_search_measure_forwards_constraints_and_calibrates_selected_subnet(self):
        events=[]
        class Agent:
            def run_search(self,constraint,**kwargs):events.append(('search',constraint,kwargs));return .95,{'image_size':96}
        class Subnet:
            def to(self,device):events.append(('device',device));return self
        subnet=Subnet()
        net=SimpleNamespace(set_active_subnet=lambda **s:events.append(('activate',s)),get_active_subnet=lambda:subnet)
        with patch.dict(ns,ofa_network=net,device='cpu',data_dir='original-vww',calib_bn=lambda *a:events.append(('calib',a)),build_val_data_loader=lambda *a:('loader',a),validate=lambda *a:92.5,visualize_subnet=lambda s:events.append(('visualize',s))):
            accuracy,result=ns['search_and_measure_acc'](Agent(),{'millionMACs':60},n_subnets=12)
        self.assertEqual(accuracy,92.5);self.assertIs(result,subnet)
        self.assertEqual(events[0],('search',{'millionMACs':60},{'n_subnets':12}))
        self.assertIn(('calib',(subnet,'original-vww',128,96)),events)

if __name__=='__main__':unittest.main(verbosity=2)
