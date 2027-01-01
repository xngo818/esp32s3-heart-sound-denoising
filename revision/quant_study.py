"""Exploratory host-only sensitivity study. No tuning on evaluation records."""
import os, sys, time, csv, json
from pathlib import Path
root=Path(os.environ.get('X',str(Path(__file__).resolve().parents[1])))
sys.path.insert(0,str(root/'pcg_d05'))
from engine import *
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.keras.utils.set_random_seed(31402)
tf.config.experimental.enable_op_determinism()
out=Path('data');out.mkdir(exist_ok=True)
train=np.load(os.environ.get('TRAIN',str(pcg.CACHE/'train.npy')),mmap_mode='r')
assert train.shape==(1550378,557)
rng=np.random.default_rng(pcg.SEED)
base=rng.choice(len(train),768,replace=False)
if (pcg.OUT/'calibration.npy').is_file():
    assert np.array_equal(train[base,:297],np.load(pcg.OUT/'calibration.npy'))
idx=np.r_[base,rng.choice(np.setdiff1d(np.arange(len(train)),base),50000-768,replace=False)]
values=train[idx,:297].copy()
model=tf.keras.models.load_model(pcg.OUT/'mask.keras',compile=False)
assert model.count_params()==50530
def convert(count,name):
    params=[tf.constant(x) for x in model.get_weights()]
    @tf.function(input_signature=[tf.TensorSpec((1,297),tf.float32,name='features')])
    def predict(x):
        for j in range(0,6,2):
            x=tf.matmul(x,params[j])+params[j+1]
            x=tf.nn.sigmoid(x) if j==4 else tf.nn.relu(x)
        return x
    c=tf.lite.TFLiteConverter.from_concrete_functions([predict.get_concrete_function()])
    c.optimizations=[tf.lite.Optimize.DEFAULT]
    c.representative_dataset=lambda:([v[None]] for v in values[:count])
    c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type=c.inference_output_type=tf.int8
    path=out/(name+'.tflite')
    path.write_bytes(c.convert())
    q=Lite(path)
    print(name,path.stat().st_size,q.s,q.b)
    return q
if __name__=='__main__':
    orig=quant()
    for c in [768,10000,50000]:
        q=convert(c,'ptq'+str(c))
        if c==768:assert np.array_equal(q(values),orig(values))
    # A fixed, one-epoch exploratory fine-tune. Keep architecture, training data,
    # targets and validation-free epoch rule identical across runs. No test access.
    net=orig.net
    layers=[n['outputs'][0] for n in net._get_ops_details() if n['op_name']=='FULLY_CONNECTED']
    ranges=[net.get_tensor_details()[j]['quantization'] for j in layers]
    print('ranges',layers,ranges)
    assert len(ranges)==3
    fq=tf.quantization.fake_quant_with_min_max_vars
    def activation(x,s,b):
        return fq(x,float((-128-b)*s),float((127-b)*s))
    def forward(x):
        x=activation(x,orig.s,orig.b)
        for j,l in enumerate(model.layers):
            ext=tf.stop_gradient(tf.maximum(tf.reduce_max(tf.abs(l.kernel),axis=0),1e-7))
            w=tf.quantization.fake_quant_with_min_max_vars_per_channel(l.kernel,-ext,ext,narrow_range=True)
            x=tf.matmul(x,w)+l.bias
            if j!=2:x=tf.nn.relu(x)
            x=activation(x,*ranges[j])
        return activation(tf.nn.sigmoid(x),orig.so,orig.bo)
    opt=tf.keras.optimizers.Adam(1.e-5,clipnorm=1.)
    @tf.function(input_signature=[tf.TensorSpec((None,557),tf.float32)])
    def step(batch):
        with tf.GradientTape() as tape:
            x,y,w=tf.split(batch,[297,130,130],axis=1)
            err=tf.square(forward(x)-y)*w
            loss=tf.reduce_mean(err[:,:129])+.22*tf.reduce_sum(err[:,129])/tf.maximum(tf.reduce_sum(w[:,129]),1.)
        grad=tape.gradient(loss,model.trainable_variables)
        opt.apply_gradients(zip(grad,model.trainable_variables))
        return loss
    order=np.random.default_rng(31403).permutation(len(train))
    start=time.monotonic()
    losses=[]
    for j in range(0,len(train),2048):
        losses.append(float(step(train[order[j:j+2048]])))
    print('QAT',time.monotonic()-start,np.mean(losses))
    assert np.isfinite(losses).all()
    convert(768,'qat768')
