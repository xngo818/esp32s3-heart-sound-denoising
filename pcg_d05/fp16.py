"""Supplementary storage-only ablation. Same D02 checkpoint, float activations."""
from engine import *
model=tf.keras.models.load_model(pcg.OUT/'mask.keras',compile=False)
params=[tf.constant(x) for x in model.get_weights()]
@tf.function(input_signature=[tf.TensorSpec((1,pcg.DIM),tf.float32,name='features')])
def forward(x):
    for i in range(0,len(params),2):
        x=tf.matmul(x,params[i])+params[i+1]
        x=tf.nn.sigmoid(x) if i==len(params)-2 else tf.nn.relu(x)
    return x
converter=tf.lite.TFLiteConverter.from_concrete_functions([forward.get_concrete_function()])
converter.optimizations=[tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types=[tf.float16]
data=converter.convert()
interp=tf.lite.Interpreter(model_content=data,num_threads=1)
interp.allocate_tensors()
types={np.dtype(t['dtype']).name for t in interp.get_tensor_details()}
assert 'float16' in types and interp.get_input_details()[0]['dtype']==np.float32
assert interp.get_output_details()[0]['dtype']==np.float32
fp=FloatModel()
for x in np.load(pcg.OUT/'calibration.npy')[:20]:
    np.testing.assert_allclose(fp(x[None]),model(x[None]).numpy(),atol=1e-5)
(OUT/'mask_fp16w.tflite').write_bytes(data)
print(len(data),types,sha(data))
