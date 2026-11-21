"""Real CPU PyTorch math; ComfyUI interfaces are stubbed, no model weights."""
import copy,importlib.util,sys,types,unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
class Nested:
    is_nested=True
    def __init__(self,tensors):self.tensors=tensors
    def unbind(self):return self.tensors
    def to(self,*a,**kw):return Nested(tuple(x.to(*a,**kw) for x in self.tensors))
for name in ['comfy','comfy.ldm','comfy.ldm.minimax','comfy.ldm.minimax.model','comfy.nested_tensor','comfy.patcher_extension']:
    sys.modules[name]=types.ModuleType(name)
sys.modules['comfy.ldm.minimax.model'].FRAME_PER_TOKEN=(1,4,4,4,4)
sys.modules['comfy.nested_tensor'].NestedTensor=Nested
sys.modules['comfy.patcher_extension'].WrappersMP=types.SimpleNamespace(APPLY_MODEL='apply')
spec=importlib.util.spec_from_file_location('compact',ROOT/'__init__.py',submodule_search_locations=[str(ROOT)])
pkg=importlib.util.module_from_spec(spec);sys.modules['compact']=pkg;spec.loader.exec_module(pkg)
from compact.drift_control_av import _WRAPPER_KEY
class Model:
    def __init__(self):
        self.model=types.SimpleNamespace(model_type=types.SimpleNamespace(name='FLOW_AV'))
        self.model_options={};self.wrappers={}
    def clone(self):
        result=Model();result.model_options=copy.copy(self.model_options);result.wrappers=copy.copy(self.wrappers);return result
    def set_model_denoise_mask_function(self,fn):self.model_options['denoise_mask_function']=fn
    def add_wrapper_with_key(self,typ,key,fn):self.wrappers[key]=fn

def latent(h=2):
    video=torch.randn(1,24,37,h,h);audio=torch.randn(1,32,2,207)
    return {'samples':Nested((video,audio)),'noise_mask':Nested((torch.ones(1,1,37,1,1),torch.zeros(1,1,1,207)))}
class DriftTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4);self.model=Model();self.low=latent();self.high=latent(4)
        self.state={'index':1,'overlap':22,'low':self.low,'high':self.high}
        self.positive=[[torch.ones(1),{'minimax_keyframes':[{'existing':True}],'reference':'immutable'}]]
    def test_first_segment_passthrough(self):
        target=latent();p,l,m=pkg.H3CompactOverlap().apply(self.positive,target,{'index':0},'low',self.model,torch.tensor([1.,0.]))
        self.assertIs(l,target);self.assertIs(p,self.positive);self.assertIs(m,self.model)
    def test_stages_masks_and_immutability(self):
        for stage,h,schedule in [('low',2,[1.,.8,.4]),('high',4,[.4,.2,0.])]:
            target=latent(h);v,a=target['samples'].tensors;v0=v.clone();a0=a.clone();source=self.state[stage]['samples'].tensors[0];source0=source.clone()
            positive,out,patched=pkg.H3CompactOverlap().apply(self.positive,target,self.state,stage,self.model,torch.tensor(schedule))
            self.assertIs(positive,self.positive);self.assertEqual(len(positive[0][1]['minimax_keyframes']),1)
            self.assertTrue(torch.equal(out['samples'].tensors[0][:,:,:7],source[:,:,-7:]))
            self.assertTrue(torch.equal(out['samples'].tensors[0][:,:,7:],v0[:,:,7:]))
            self.assertTrue(torch.equal(out['samples'].tensors[1],a0));self.assertTrue(torch.equal(v,v0));self.assertTrue(torch.equal(source,source0))
            self.assertFalse(self.model.model_options);self.assertEqual(len(patched.wrappers),1)
            vm,am=out['noise_mask'].tensors
            packed=torch.cat([vm.expand_as(v).reshape(1,1,-1),am.expand_as(a).reshape(1,1,-1)],-1);before=packed.clone()
            values=[]
            for sigma in schedule:
                live=patched.model_options['denoise_mask_function'](torch.tensor([sigma]),packed)
                state=patched.model_options[_WRAPPER_KEY];nv=v.numel()
                self.assertTrue(torch.equal(live[...,nv:],before[...,nv:]))
                self.assertTrue(torch.equal(live[...,:nv].reshape_as(v)[:,:,7:],torch.ones_like(v[:,:,7:])))
                self.assertTrue(torch.equal(packed,before))
                received=state.apply_model_wrapper(lambda *args,**kw:kw,None,torch.tensor([sigma]))
                self.assertTrue(torch.equal(received['denoise_mask'],state.current_video_mask))
                self.assertTrue(torch.equal(received['audio_denoise_mask'],state.current_audio_mask))
                values.append(float(live[0,0,0]))
            self.assertGreater(values[0],0);self.assertEqual(values[-1],0)
    def test_no_accumulation_32_segments(self):
        for i in range(1,33):
            self.state['index']=i
            _,_,patched=pkg.H3CompactOverlap().apply(self.positive,latent(),self.state,'low',self.model,torch.tensor([1.,.5,0.]))
            self.assertEqual(len(patched.wrappers),1)
        self.assertFalse(self.model.model_options)
    def test_conflicting_patch_rejected(self):
        self.model.model_options['denoise_mask_function']=lambda *args:None
        with self.assertRaisesRegex(ValueError,'another dynamic'):
            pkg.H3CompactOverlap().apply(self.positive,latent(),self.state,'low',self.model,torch.tensor([1.,0.]))
    def test_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError,'dimensions differ'):
            pkg.H3CompactOverlap().apply(self.positive,latent(4),self.state,'low',self.model,torch.tensor([1.,0.]))
    def test_actual_schedule_changes_mask(self):
        _,a,ma=pkg.H3CompactOverlap().apply(self.positive,latent(),self.state,'low',self.model,torch.tensor([1.,.8,0.]))
        _,b,mb=pkg.H3CompactOverlap().apply(self.positive,latent(),self.state,'low',self.model,torch.tensor([1.,.2,0.]))
        shape=a['samples'].tensors[0].shape;audio=a['samples'].tensors[1]
        packed=torch.ones(1,1,a['samples'].tensors[0].numel()+audio.numel())
        va=ma.model_options['denoise_mask_function'](torch.tensor([1.]),packed)
        vb=mb.model_options['denoise_mask_function'](torch.tensor([1.]),packed)
        self.assertGreater(va[0,0,0],vb[0,0,0])
if __name__=='__main__':unittest.main()
