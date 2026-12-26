# XOR neural network with NumPy
# Install: pip install numpy
import numpy as np
rng = np.random.default_rng(42)
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])
W = rng.normal(size=(2,8)); b = np.zeros(8)
V = rng.normal(size=(8,1)); c = np.zeros(1)
for _ in range(5000):
    h = np.tanh(X@W+b)
    p = 1/(1+np.exp(-(h@V+c)))
    d = (p-y)/len(X)
    e = (d@V.T)*(1-h*h)
    V -= .3*h.T@d; c -= .3*d.sum(0)
    W -= .3*X.T@e; b -= .3*e.sum(0)
p = 1/(1+np.exp(-(np.tanh(X@W+b)@V+c)))
print(p)
assert np.array_equal(p>.5,y.astype(bool))
