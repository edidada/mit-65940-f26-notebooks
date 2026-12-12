"""Original Lab3 Q1 image-based resolution/width study, retaining full validation."""
import ast,copy,hashlib,json,os,random,subprocess,sys,traceback,urllib.request,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision import datasets,transforms
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

repo=Path.cwd();out=repo/'lab3-design-results';out.mkdir(exist_ok=True)
summary=dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             device='cpu',seed=0,results=[],formal_submission=False,
             scope='Original Q1 subnet evaluation: BN calibration and all original split=0 validation images; no accuracy predictor substitution.')
try:
    torch.set_num_threads(2)
    roots=list((repo/'lab3-assets').rglob('mcunet/__init__.py'));assert len(roots)==1
    assets=roots[0].parent.parent;sys.path.insert(0,str(assets));os.chdir(assets)
    from mcunet.tinynas.elastic_nn.networks.ofa_mcunets import OFAMCUNets
    from mcunet.utils.pytorch_utils import count_parameters,count_net_flops,count_peak_activation_size
    from mcunet.utils.mcunet_eval_helper import calib_bn,validate
    adapted=[]
    def cpu_tensor(value,*args,**kwargs):adapted.append('Tensor.cuda');return value.to('cpu')
    def cpu_module(value,*args,**kwargs):adapted.append('Module.cuda');return value.to('cpu')
    torch.Tensor.cuda=cpu_tensor;torch.nn.Module.cuda=cpu_module
    url='https://www.dropbox.com/s/169okcuuv64d4nn/data.zip?dl=1'
    archive=repo/'lab3-design-vww.zip'
    with urllib.request.urlopen(url,timeout=90) as response,archive.open('wb') as dest:
        while chunk:=response.read(1024*1024):dest.write(chunk)
    digest=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()
    assert digest=='623782584192360042be870381a4ab5a161c4b96a8005e1af8f75eae6507d5dc'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name in z.namelist():assert (assets/name).resolve().is_relative_to(assets.resolve())
        z.extractall(assets)
    summary.update(dataset_zip_sha256=digest,dataset_zip_crc_pass=True,dataset_zip_bytes=archive.stat().st_size)
    nb=json.loads((repo/'lab3.ipynb').read_text())
    ns=dict(torch=torch,nn=nn,np=np,os=os,datasets=datasets,transforms=transforms,OFAMCUNets=OFAMCUNets,
            count_parameters=count_parameters,count_net_flops=count_net_flops,count_peak_activation_size=count_peak_activation_size,
            calib_bn=calib_bn,validate=validate)
    tree=ast.parse(''.join(nb['cells'][23]['source']));tree.body[0].value=ast.Constant('cpu');ast.fix_missing_locations(tree)
    exec(compile(tree,'lab3.ipynb:23-cpu-adapter','exec'),ns)
    for i in [19,25]:exec(compile(''.join(nb['cells'][i]['source']),f'lab3.ipynb:{i}','exec'),ns)
    ns['data_dir']='data/vww-s256/val'
    net=ns['ofa_network']
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    base=net.sample_active_subnet(sample_function=random.choice,image_size=96)
    summary['controlled_base_architecture']=copy.deepcopy(base)
    cases=[]
    for resolution in [96,128,160]:
        for wid in range(len(net.width_mult_list)):
            cfg=copy.deepcopy(base);cfg.update(image_size=resolution,wid=wid)
            cases.append((f'controlled_r{resolution}_wid{wid}',cfg))
    for label,function in [('minimum_96',min),('maximum_96',max)]:
        cases.append((label,net.sample_active_subnet(sample_function=function,image_size=96)))
    for label,cfg in cases:
        random.seed(0);np.random.seed(0);torch.manual_seed(0)
        acc,peak,macs,parameters=ns['evaluate_sub_network'](net,cfg)
        loader=ns['build_val_data_loader'](ns['data_dir'],cfg['image_size'],128)
        assert len(loader.dataset)==4030
        row=dict(case=label,architecture=cfg,measured_accuracy_percent=float(acc),
                 peak_activation_KB=float(peak/1024),millionMACs=float(macs/1e6),
                 parameters=int(parameters),validation_examples=4030)
        summary['results'].append(row);(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print('ORIGINAL_Q1_VWW_RESULT',json.dumps(row),flush=True)
    fig,ax=plt.subplots(figsize=(7,4.5))
    for wid,width in enumerate(net.width_mult_list):
        rows=[r for r in summary['results'] if r['case'].startswith('controlled_') and r['architecture']['wid']==wid]
        ax.plot([r['architecture']['image_size'] for r in rows],[r['measured_accuracy_percent'] for r in rows],'o-',label=f'Width multiplier {width}')
    ax.set(xlabel='Input image resolution',ylabel='Measured VWW accuracy (%)',title='Original Q1 controlled architecture study | 4030 images')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'resolution-width-accuracy.png',dpi=170);plt.close(fig)
    summary.update(status='eleven_original_full_validation_cases_completed',helper_cuda_adapter_calls=len(adapted),
                   limitation='Single fixed base architecture and calibration seed; controlled width/resolution observations do not establish a universal dimension ranking.')
except Exception as error:
    summary.update(status='failed',error_type=type(error).__name__,error=str(error));traceback.print_exc();raise
finally:
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
