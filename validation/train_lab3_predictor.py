"""Train the notebook predictor on the supplied accuracy dataset for all ten epochs."""
import ast,hashlib,json,os,random,subprocess,sys,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

repo=Path.cwd();out=(repo/'lab3-predictor-results').resolve();out.mkdir(exist_ok=True)
summary={'source_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'scope':'Original accuracy dataset and ten-epoch MLP training only; VWW inference and NAS accuracy targets not yet validated.','device':'cpu','device_adapter':'Only notebook cell23 device assignment changes from cuda:0 to cpu at runtime.','formal_submission':False}
try:
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(2)
    nb=json.loads((repo/'lab3.ipynb').read_text())
    roots=list((repo/'lab3-assets').rglob('mcunet/__init__.py'))
    assert len(roots)==1,roots
    assets=roots[0].parent.parent;sys.path.insert(0,str(assets));os.chdir(assets)
    from mcunet.tinynas.search.accuracy_predictor import AccuracyDataset,MCUNetArchEncoder
    from mcunet.tinynas.elastic_nn.networks.ofa_mcunets import OFAMCUNets
    ns=dict(torch=torch,nn=nn,np=np,os=os,tqdm=tqdm,OFAMCUNets=OFAMCUNets,MCUNetArchEncoder=MCUNetArchEncoder,AccuracyDataset=AccuracyDataset)
    tree=ast.parse(''.join(nb['cells'][23]['source']))
    assert isinstance(tree.body[0],ast.Assign) and tree.body[0].targets[0].id=='device'
    tree.body[0].value=ast.Constant('cpu');ast.fix_missing_locations(tree)
    exec(compile(tree,'lab3.ipynb:23-cpu-adapter','exec'),ns)
    exec(compile(''.join(nb['cells'][40]['source']),'lab3.ipynb:40','exec'),ns)
    exec(compile(''.join(nb['cells'][42]['source']),'lab3.ipynb:42','exec'),ns)
    exec(compile(''.join(nb['cells'][44]['source']),'lab3.ipynb:44','exec'),ns)
    dataset=AccuracyDataset('acc_datasets')
    train_loader,valid_loader,base_acc=dataset.build_acc_data_loader(arch_encoder=ns['arch_encoder'])
    ns.update(train_loader=train_loader,valid_loader=valid_loader,base_acc=base_acc)
    summary.update(seed=0,epochs=10,train_examples=len(train_loader.dataset),validation_examples=len(valid_loader.dataset),train_batch_size=train_loader.batch_size,base_acc=float(base_acc),encoding_dimensions=ns['arch_encoder'].n_dim)
    assert summary['train_examples']>0 and summary['validation_examples']>0
    exec(compile(''.join(nb['cells'][48]['source']),'lab3.ipynb:48-original-training-loop','exec'),ns)
    model=ns['acc_predictor'];model.eval();truth=[];predicted=[]
    with torch.inference_mode():
        for data,label in valid_loader:
            predicted.extend(model(data.to('cpu')).reshape(-1).tolist());truth.extend(label.reshape(-1).tolist())
    a=np.asarray(truth);b=np.asarray(predicted)
    assert a.shape==b.shape and np.isfinite(b).all()
    summary.update(status='predictor_training_completed',heldout_mae=float(np.abs(a-b).mean()),heldout_rmse=float(np.sqrt(np.square(a-b).mean())))
    # Export the model just trained, even if the course archive contains a pre-existing checkpoint.
    torch.save(model.state_dict(),out/'accuracy-predictor.pth')
    restored=ns['AccuracyPredictor'](ns['arch_encoder'],hidden_size=400,n_layers=3,device='cpu')
    restored.load_state_dict(torch.load(out/'accuracy-predictor.pth',map_location='cpu',weights_only=True))
    restored.eval()
    probe=next(iter(valid_loader))[0].to('cpu')
    with torch.inference_mode():torch.testing.assert_close(restored(probe),model(probe),rtol=0,atol=0)
    summary.update(checkpoint_roundtrip_pass=True,checkpoint_sha256=hashlib.sha256((out/'accuracy-predictor.pth').read_bytes()).hexdigest(),asset_zip_sha256=json.loads((out/'asset-inventory.json').read_text())['zip_sha256'])
    (out/'heldout-predictions.json').write_text(json.dumps({'true_accuracy':truth,'predicted_accuracy':predicted})+'\n')
    fig,ax=plt.subplots(figsize=(6,6));ax.scatter(a,b,s=6,alpha=.3);low=min(a.min(),b.min());high=max(a.max(),b.max());ax.plot([low,high],[low,high],color='black',linestyle='--');ax.set(xlabel='Supplied held-out subnet accuracy',ylabel='Predicted accuracy',title='Lab3 original ten-epoch predictor; CPU adapter');fig.tight_layout();fig.savefig(out/'heldout-predictor.png',dpi=150);plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)
except Exception as e:
    summary.update(status='failed',error_type=type(e).__name__,error=str(e));traceback.print_exc();raise
finally:
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
