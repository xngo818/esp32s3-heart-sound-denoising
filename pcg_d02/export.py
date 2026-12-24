"""Export the joint mask and event estimator. FFT/OLA are separate DSP steps."""
import os,json
os.environ.update(TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTRAOP_THREADS='4',TF_NUM_INTEROP_THREADS='1')
from pcg import *
import tensorflow as tf
model=tf.keras.models.load_model(OUT/'mask.keras',compile=False)
params=[tf.constant(x) for x in model.get_weights()]
@tf.function(input_signature=[tf.TensorSpec((1,DIM),tf.float32,name='features')])
def forward(x):
 for i in range(0,len(params),2):
  x=tf.matmul(x,params[i])+params[i+1]
  x=tf.nn.sigmoid(x) if i==len(params)-2 else tf.nn.relu(x)
 return x
samples=np.load(OUT/'calibration.npy')
summary={'seed':SEED,'parameters':model.count_params(),'fs':SR,'n_fft':N,'hop':H,'event_delay_hops':DELAY,'dataset_lock':LOCK_DIGEST,'epoch':list(csv.DictReader((OUT/'history.csv').open()))[-1]['best_epoch']}
for quantized in (False,True):
 name='int8' if quantized else 'fp32'
 converter=tf.lite.TFLiteConverter.from_concrete_functions([forward.get_concrete_function()])
 if quantized:
  converter.optimizations=[tf.lite.Optimize.DEFAULT]
  converter.representative_dataset=lambda:([row[None]] for row in samples)
  converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
  converter.inference_input_type=converter.inference_output_type=tf.int8
 model_bytes=converter.convert()
 (OUT/f'mask_{name}.tflite').write_bytes(model_bytes)
 interp=tf.lite.Interpreter(model_content=model_bytes,num_threads=1,experimental_preserve_all_tensors=True)
 interp.allocate_tensors()
 info=interp.get_input_details()[0];out=interp.get_output_details()[0]
 ops=[item['op_name'] for item in interp._get_ops_details() if item['op_name']!='DELEGATE']
 dtype_set={np.dtype(z['dtype']).name for z in interp.get_tensor_details()}
 if quantized:
  assert dtype_set <= {'int8','int32'} and info['dtype']==out['dtype']==np.int8
  assert tuple(info['shape'])==(1,DIM) and tuple(out['shape'])==(1,K+1)
  sc,zero=info['quantization']
  vec=np.clip(np.rint(samples[0]/sc)+zero,-128,127).astype('int8')
  interp.set_tensor(info['index'],vec[None])
  interp.invoke()
  target=interp.get_tensor(out['index'])[0]
  (OUT/'golden.h').write_text('#pragma once\n#include <stdint.h>\n'+''.join('static const int8_t '+key+'[] = {'+','.join(map(str,val))+'};\n' for key,val in [('kInput',vec),('kExpected',target)]))
  rows=[','.join(map(str,model_bytes[i:i+20])) for i in range(0,len(model_bytes),20)]
  (OUT/'mask_int8.h').write_text('#pragma once\n// Include in a single C++ translation unit.\nalignas(16) static const unsigned char kPcgMask[] = {\n'+',\n'.join(rows)+'\n};\nstatic const unsigned int kPcgMaskLen = sizeof(kPcgMask);\n')
 else:
  for row in samples[:16]:
   interp.set_tensor(info['index'],row[None]);interp.invoke()
   np.testing.assert_allclose(interp.get_tensor(out['index']),model(row[None]).numpy(),atol=1e-5)
 summary[name]=dict(bytes=len(model_bytes),ops=ops,dtypes=sorted(dtype_set),input_shape=info['shape'].tolist(),output_shape=out['shape'].tolist(),input_quant=info['quantization'],output_quant=out['quantization'],sha256=hashlib.sha256(model_bytes).hexdigest())
 print(name,summary[name],flush=True)
(OUT/'model_info.json').write_text(json.dumps(summary,indent=2))
