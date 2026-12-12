"""Profile original minimum-gene subnet candidates for Lab3 Q10; no accuracy claim."""
import ast,copy,hashlib,inspect,json,os,subprocess,sys,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn

repo=Path.cwd();out=repo/'lab3-feasibility-results';out.mkdir(exist_ok=True)
summary=dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             device='cpu',results=[],formal_submission=False,
             scope='Original analytical efficiency APIs; no image classification, physical MCU memory or latency claim.')
try:
    torch.manual_seed(0);torch.set_num_threads(2)
    roots=list((repo/'lab3-assets').rglob('mcunet/__init__.py'));assert len(roots)==1
    assets=roots[0].parent.parent;sys.path.insert(0,str(assets));os.chdir(assets)
    from mcunet.tinynas.elastic_nn.networks.ofa_mcunets import OFAMCUNets
    from mcunet.tinynas.search.accuracy_predictor import MCUNetArchEncoder
    from mcunet.utils.pytorch_utils import count_net_flops,count_peak_activation_size
    source=inspect.getsource(count_peak_activation_size)
    (out/'original-count-peak-activation.py').write_text(source)
    summary['original_peak_counter_source_sha256']=hashlib.sha256(source.encode()).hexdigest()
    nb=json.loads((repo/'lab3.ipynb').read_text())
    ns=dict(torch=torch,nn=nn,np=np,copy=copy,OFAMCUNets=OFAMCUNets,MCUNetArchEncoder=MCUNetArchEncoder,
            count_net_flops=count_net_flops,count_peak_activation_size=count_peak_activation_size)
    tree=ast.parse(''.join(nb['cells'][23]['source']));tree.body[0].value=ast.Constant('cpu');ast.fix_missing_locations(tree)
    exec(compile(tree,'lab3.ipynb:23-cpu-adapter','exec'),ns)
    for i in [35,40]:exec(compile(''.join(nb['cells'][i]['source']),f'lab3.ipynb:{i}','exec'),ns)
    net=ns['ofa_network'];predictor=ns['AnalyticalEfficiencyPredictor'](net)
    for name in ['__init__','set_active_subnet','get_active_subnet','sample_active_subnet']:
        (out/('original-OFAMCUNets-'+name+'.py')).write_text(inspect.getsource(getattr(type(net),name)))
    summary['runtime_structure']={name:getattr(net,name) for name in ['block_group_info','runtime_depth'] if hasattr(net,name)}
    summary.update(image_size_list=ns['image_size_list'],width_mult_list=net.width_mult_list,
                   base_depth=net.base_depth,depth_list=net.depth_list,
                   kernel_size_list=net.ks_list,expand_ratio_list=net.expand_ratio_list)
    for resolution in ns['image_size_list']:
        minimum=net.sample_active_subnet(sample_function=min,image_size=resolution)
        for wid in range(len(net.width_mult_list)):
            spec=copy.deepcopy(minimum);spec['wid']=wid
            efficiency=predictor.get_efficiency(spec)
            row=dict(architecture=spec,efficiency=efficiency,
                     meets_A=predictor.satisfy_constraint(efficiency,dict(millionMACs=15,KBPeakMemory=256)),
                     meets_B=predictor.satisfy_constraint(efficiency,dict(KBPeakMemory=64)))
            summary['results'].append(row);print('ORIGINAL_Q10_CANDIDATE',json.dumps(row),flush=True)
    best=min(summary['results'],key=lambda r:r['efficiency']['KBPeakMemory'])
    net.set_active_subnet(**best['architecture']);subnet=net.get_active_subnet().cpu().eval()
    trace=[];handles=[]
    def record(name,module,inputs,output):
        x=inputs[0]
        trace.append(dict(name=name,input_shape=list(x.shape),output_shape=list(output.shape),
                          input_plus_output_elements=x.numel()+output.numel()))
    for name,module in subnet.named_modules():
        if isinstance(module,nn.Conv2d):
            handles.append(module.register_forward_hook(lambda m,x,y,name=name:record(name,m,x,y)))
    with torch.inference_mode():subnet(torch.zeros(1,3,best['architecture']['image_size'],best['architecture']['image_size']))
    for handle in handles:handle.remove()
    # Test every width/kernel/expansion choice at the minimum resolution and
    # depth. The first variable block's expansion convolution precedes its
    # stride-two depthwise convolution; kernel size cannot reduce its buffer.
    prefix_cases=[]
    for wid in range(len(net.width_mult_list)):
        for kernel in net.ks_list:
            for expansion in net.expand_ratio_list:
                spec=copy.deepcopy(best['architecture'])
                spec.update(image_size=min(ns['image_size_list']),wid=wid,
                            ks=[kernel]*len(spec['ks']),e=[expansion]*len(spec['e']))
                net.set_active_subnet(**spec);candidate=net.get_active_subnet().cpu().eval()
                assert len(candidate.blocks)>=2
                prefix=candidate.blocks[1].mobile_inverted_conv.inverted_bottleneck.conv
                assert prefix.kernel_size==(1,1) and prefix.stride==(1,1)
                buffers=[]
                def prefix_hook(module,inputs,output):
                    buffers.append(dict(input_shape=list(inputs[0].shape),output_shape=list(output.shape),
                                        input_plus_output_elements=inputs[0].numel()+output.numel()))
                handle=prefix.register_forward_hook(prefix_hook)
                with torch.inference_mode():candidate(torch.zeros(1,3,spec['image_size'],spec['image_size']))
                handle.remove();assert len(buffers)==1
                prefix_cases.append(dict(wid=wid,kernel=kernel,expansion=expansion,**buffers[0]))
    summary['first_variable_block_prefix_cases']=prefix_cases
    summary['minimum_prefix_input_plus_output_KB']=min(c['input_plus_output_elements'] for c in prefix_cases)/1024
    summary.update(status='original_minimum_gene_grid_completed',A_witness=next((r for r in summary['results'] if r['meets_A']),None),
                   B_witness=next((r for r in summary['results'] if r['meets_B']),None),
                   smallest_profiled_candidate=best,smallest_candidate_conv_trace=trace,
                   B_impossibility_proven=False,
                   B_note='A feasible candidate proves existence. Absence among this minimum-gene grid alone is not an exhaustive structural impossibility proof; the archived counter source and mandatory-layer trace support further analysis.')
except Exception as error:
    summary.update(status='failed',error_type=type(error).__name__,error=str(error));traceback.print_exc();raise
finally:
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
