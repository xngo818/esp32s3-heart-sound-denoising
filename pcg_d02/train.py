"""Train a compact shared mask/event estimator from scratch."""
import os
os.environ.update(TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTRAOP_THREADS='4',TF_NUM_INTEROP_THREADS='1')
import time
from pcg import *
import tensorflow as tf

assert (CACHE/'ready').read_text()==sha((OUT/'fit_manifest.csv').read_bytes())
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()
rng = np.random.default_rng(SEED)
train = np.load(CACHE/'train.npy',mmap_mode='r')
val = np.load(CACHE/'validation.npy',mmap_mode='r')
assert len(train)==1550378 and len(val)==177173
model = tf.keras.Sequential([tf.keras.Input((DIM,),name='history_and_power'),
    tf.keras.layers.Dense(96,activation='relu'),tf.keras.layers.Dense(96,activation='relu'),
    tf.keras.layers.Dense(K+1,activation='sigmoid',name='mask_and_event')])
opt = tf.keras.optimizers.Adam(.002,clipnorm=1.)
print('parameters',model.count_params(),train.shape,val.shape,flush=True)

def objective(batch):
    x,y,w = tf.split(batch,[DIM,K+1,K+1],axis=1)
    err = tf.square(model(x)-y)*w
    spectral = tf.reduce_mean(err[:,:K])
    event = tf.reduce_sum(err[:,K])/tf.maximum(tf.reduce_sum(w[:,K]),1.)
    return tf.stack([spectral+.22*event,spectral,event])

@tf.function(input_signature=[tf.TensorSpec((None,DIM+2*(K+1)),tf.float32)])
def step(batch):
    with tf.GradientTape() as tape:
        terms = objective(batch)
        loss = terms[0]
    g = tape.gradient(loss,model.trainable_variables)
    opt.apply_gradients(zip(g,model.trainable_variables))
    return terms

hist = []
best = float('inf')
batch = 2048
np.save(OUT/'calibration.npy', train[rng.choice(len(train),768,replace=False),:DIM])
for epoch in range(1,17):
    t = time.monotonic()
    if epoch in (9,13):
        opt.learning_rate.assign(opt.learning_rate*.4)
    # Shuffle contiguous shards, then shuffle all frames within each pool.
    # Random single-frame reads across a 3.5 GB mmap cause excessive paging.
    stride = 8192
    order = rng.permutation(np.arange(0,len(train),stride))
    tot = np.zeros(3)
    seen = 0
    for j in range(0,len(order),10):
        pool = np.concatenate([train[i:i+stride] for i in order[j:j+10]])
        ids = rng.permutation(len(pool))
        for i in range(0,len(pool),batch):
            chunk = pool[ids[i:i+batch]]
            tot += step(chunk).numpy()*len(chunk)
            seen += len(chunk)
        del pool
    assert seen==len(train)
    tot /= len(train)
    # Aggregate validation event loss over labeled frames only.
    loss,weight = np.zeros(2),np.zeros(2)
    for i in range(0,len(val),4096):
        v = val[i:i+4096]
        terms = objective(v).numpy()
        n = np.array([len(v),v[:,-1].sum()])
        loss += terms[1:]*n
        weight += n
    mask,event = loss/weight
    score = mask+.22*event
    assert np.isfinite(score)
    if score<best:
        best=score
        chosen=epoch
        model.save(OUT/'mask.keras')
    hist.append(dict(epoch=epoch,train=tot[0],train_mask=tot[1],train_event=tot[2],
                     validation=score,val_mask=mask,val_event=event,best_epoch=chosen))
    save_csv('history.csv',hist)
    print(epoch,'train %.6f val %.6f mask %.6f event %.6f best %d %.1fs' %
          (tot[0],score,mask,event,chosen,time.monotonic()-t),flush=True)
    if epoch-chosen>=4:
        break
