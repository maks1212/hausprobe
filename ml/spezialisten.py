# Fügt je Klasse das beste Modell (Spezialist) zu einer Datei zusammen, Gewichte mit halber Genauigkeit. Aufruf: python3 spezialisten.py <ordner mit m/<zeit>.onnx aus den Branches modell-flaechen-<zeit>> -> neu.onnx
import onnx,numpy as np,sys
from onnx import helper as h,numpy_helper as nh,compose,TensorProto as T
S=sys.argv[1]; ms={'r_':'20261206-2352','w_':'20261203-0949','d_':'20261203-0133'}
nodes=[];inits=[];ops=None
for p,f in ms.items():
    m=onnx.load(f'{S}/m/{f}.onnx'); m=compose.add_prefix(m,p); ir=m.ir_version; ops=m.opset_import
    nodes+= [h.make_node('Identity',['image_embeddings'],[p+'image_embeddings'])]
    for t in m.graph.initializer:
        a=nh.to_array(t)
        if a.dtype==np.float32 and a.size>64:
            inits.append(nh.from_array(a.astype(np.float16),t.name+'_h')); nodes.append(h.make_node('Cast',[t.name+'_h'],[t.name],to=T.FLOAT))
        else: inits.append(t)
    nodes+=list(m.graph.node)
    # Klassen einzeln
    nodes.append(h.make_node('Split',[p+'classes','split'],[p+f'k{k}' for k in range(5)],axis=1))
inits.append(nh.from_array(np.ones(5,np.int64),'split'))
nodes.append(h.make_node('Mean',['r_k0','w_k0','d_k0'],['bg']))
nodes.append(h.make_node('Concat',['bg','r_k1','w_k2','d_k3','d_k4'],['classes'],axis=1))
g=h.make_graph(nodes,'spezialisten',[h.make_tensor_value_info('image_embeddings',T.FLOAT,[1,256,64,64])],[h.make_tensor_value_info('classes',T.FLOAT,[1,5,128,128])],inits)
m=h.make_model(g,opset_imports=ops); m.ir_version=ir; onnx.checker.check_model(m); onnx.save(m,S+'/neu.onnx')
import onnxruntime as o
x=np.random.randn(1,256,64,64).astype(np.float32)*.1
R={p:o.InferenceSession(f'{S}/m/{f}.onnx').run(None,{'image_embeddings':x})[0] for p,f in ms.items()}
y=o.InferenceSession(S+'/neu.onnx').run(None,{'image_embeddings':x})[0]
ref=np.concatenate([(R['r_'][:,:1]+R['w_'][:,:1]+R['d_'][:,:1])/3,R['r_'][:,1:2],R['w_'][:,2:3],R['d_'][:,3:5]],1); print('max Abweichung',abs(y-ref).max())
