"""Gradient check and held-out nonlinear classification in NumPy. Install numpy scikit-learn."""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X,y = make_moons(600,noise=.15,random_state=42)
a,b,c,d = train_test_split(X,y[:,None],random_state=42)
rng = np.random.default_rng(42)
W = rng.normal(size=(3,16))
V = rng.normal(size=(17,1))

def bias(x):
    return np.c_[x,np.ones(len(x))]

def forward(x):
    h = bias(np.tanh(bias(x)@W))
    return h,h@V

def loss():
    z = forward(a)[1]
    return (np.logaddexp(0,z)-c*z).mean()

def gradients():
    h,z = forward(a)
    delta = (np.exp(-np.logaddexp(0., -z))-c)/len(a)
    hidden = (delta@V[:-1].T)*(1-h[:,:-1]**2)
    return bias(a).T@hidden,h.T@delta

def check_gradients(eps=1e-5):
    # Check every weight including both bias rows before training.
    for name, param, grad in zip(('W','V'), (W,V), gradients()):
        numerical = np.empty_like(param)
        for idx in np.ndindex(param.shape):
            original = param[idx]
            try:
                param[idx] = original + eps
                plus = loss()
                param[idx] = original - eps
                numerical[idx] = (plus - loss()) / (2*eps)
            finally:
                param[idx] = original
        np.testing.assert_allclose(grad, numerical, atol=1e-7, rtol=1e-5)
        print(name, 'maximum gradient error', np.max(np.abs(grad - numerical)))


check_gradients()
for epoch in range(1500):
    dw,dv = gradients()
    W -= .2*dw
    V -= .2*dv
print('Train loss',loss(),'test accuracy',((forward(b)[1]>0)==d).mean())
