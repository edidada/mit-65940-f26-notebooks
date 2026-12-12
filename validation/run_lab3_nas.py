"""Real VWW constrained NAS; CPU adapter is explicit and no accuracy is fabricated."""
import ast,copy,hashlib,json,os,random,subprocess,sys,traceback,urllib.request,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision import datasets,transforms
from tqdm import tqdm
repo=Path.cwd();out=repo/'lab3-nas-results';out.mkdir(exist_ok=True)
summary={'source_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'device':'cpu','seed':1,'formal_submission':False,'results':[]}
try:
    random.seed(1);np.random.seed(1);torch.manual_seed(1);torch.set_num_threads(2)
    nb=json.loads((repo/'lab3.ipynb').read_text())
    roots=list((repo/'lab3-assets').rglob('mcunet/__init__.py'));assert len(roots)==1
    assets=roots[0].parent.parent;sys.path.insert(0,str(assets));os.chdir(assets)
    from mcunet.tinynas.search.accuracy_predictor import MCUNetArchEncoder
    from mcunet.tinynas.elastic_nn.networks.ofa_mcunets import OFAMCUNets
    from mcunet.utils.pytorch_utils import count_peak_activation_size,count_net_flops
    from mcunet.utils.mcunet_eval_helper import calib_bn,validate
    # Original helpers may call cuda() directly. Adapt those calls in memory, while
    # retaining their dataset, calibration, batch and evaluation logic unchanged.
    adapted_cuda_calls=[]
    def cpu_tensor(value,*args,**kwargs):
        adapted_cuda_calls.append('Tensor.cuda');return value.to('cpu')
    def cpu_module(value,*args,**kwargs):
        adapted_cuda_calls.append('Module.cuda');return value.to('cpu')
    torch.Tensor.cuda=cpu_tensor;torch.nn.Module.cuda=cpu_module
    summary['device_adapter']='Original notebook device=cpu; helper Tensor/Module.cuda calls mapped to .to(cpu) at runtime. No CUDA performance claim.'
    url='https://www.dropbox.com/s/169okcuuv64d4nn/data.zip?dl=1';archive=repo/'lab3-vww.zip'
    with urllib.request.urlopen(url,timeout=90) as response,archive.open('wb') as dest:
        while chunk:=response.read(1024*1024):dest.write(chunk)
    digest=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name in z.namelist():assert (assets/name).resolve().is_relative_to(assets.resolve())
        z.extractall(assets)
    summary.update(dataset_url=url,dataset_zip_bytes=archive.stat().st_size,dataset_zip_sha256=digest,dataset_zip_crc_pass=True)
    ns=dict(torch=torch,nn=nn,np=np,os=os,copy=copy,random=random,tqdm=tqdm,datasets=datasets,transforms=transforms,OFAMCUNets=OFAMCUNets,MCUNetArchEncoder=MCUNetArchEncoder,calib_bn=calib_bn,validate=validate,count_peak_activation_size=count_peak_activation_size,count_net_flops=count_net_flops)
    tree=ast.parse(''.join(nb['cells'][23]['source']));tree.body[0].value=ast.Constant('cpu');ast.fix_missing_locations(tree);exec(compile(tree,'lab3.ipynb:23-cpu-adapter','exec'),ns)
    for i in [19,35,40,42,54,56,60]:exec(compile(''.join(nb['cells'][i]['source']),f'lab3.ipynb:{i}','exec'),ns)
    ns['data_dir']='data/vww-s256/val'
    # Visualization is recorded as the complete architecture JSON; no graphical rendering.
    ns['visualize_subnet']=lambda spec:print('SELECTED_ARCHITECTURE',json.dumps(spec),flush=True)
    checkpoint=repo/'saved-predictor/lab3-predictor-results/accuracy-predictor.pth'
    checkpoint_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest();assert checkpoint_sha=='d26242ada162635410aeb9e4462f77849596dea7362d6c696aae03a6fb2a77fd'
    predictor=ns['AccuracyPredictor'](ns['arch_encoder'],hidden_size=400,n_layers=3,device='cpu');predictor.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));predictor.eval()
    efficiency=ns['AnalyticalEfficiencyPredictor'](ns['ofa_network'])
    params=dict(arch_mutate_prob=.1,resolution_mutate_prob=.5,population_size=100,max_time_budget=50,parent_ratio=.25,mutation_ratio=.5)
    constraint={'millionMACs':60,'KBPeakMemory':250}
    agents=[('random',ns['RandomSearcher'](efficiency,predictor),{'n_subnets':100}),('evolution',ns['EvolutionSearcher'](efficiency,predictor,**params),{})]
    for name,agent,kwargs in agents:
        random.seed(1);np.random.seed(1)
        with torch.inference_mode():best=agent.run_search(constraint,**kwargs)
        measured=efficiency.get_efficiency(best[1]);assert efficiency.satisfy_constraint(measured,constraint)
        ns['ofa_network'].set_active_subnet(**best[1]);subnet=ns['ofa_network'].get_active_subnet().to('cpu')
        calib_bn(subnet,ns['data_dir'],128,best[1]['image_size'])
        loader=ns['build_val_data_loader'](ns['data_dir'],best[1]['image_size'],128)
        accuracy=float(validate(subnet,loader))
        result={'method':name,'constraint':constraint,'architecture':best[1],'efficiency':measured,'predicted_accuracy':float(best[0]),'measured_vww_accuracy_percent':accuracy,'validation_examples':len(loader.dataset),'search_parameters':params if name=='evolution' else kwargs,'q9_92percent_met':accuracy>=92}
        summary['results'].append(result);(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('REAL_VWW_RESULT',json.dumps(result),flush=True)
        torch.save(subnet.state_dict(),out/(name+'-subnet.pth'))
    summary.update(status='nas_comparison_completed',helper_cuda_adapter_calls=len(adapted_cuda_calls))
except Exception as e:
    summary.update(status='failed',error_type=type(e).__name__,error=str(e));traceback.print_exc();raise
finally:
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
