"""Gaussian HMM benchmark. Baum-Welch uses independent site sequences.

Only the seven supplied history days are filtered at prediction time. No state
cache, hidden labels, future observations, or file reads enter prediction.
"""
import itertools
import numpy as np
from scipy.special import ndtr
from sklearn.cluster import KMeans


def emission(x, means, covs):
    delta = x[..., None, :] - means
    inv = np.linalg.inv(covs)
    return -.5 * (2*np.log(2*np.pi) + np.linalg.slogdet(covs)[1]
                  + np.einsum('...ki,kij,...kj->...k', delta, inv, delta))


def forward_backward(x, start, trans, means, covs, backward=True):
    logb = emission(x, means, covs)
    offset = logb.max(axis=-1, keepdims=True)
    b = np.exp(logb-offset)
    n, t, k = b.shape
    alpha, scale = np.empty_like(b), np.empty((n,t))
    alpha[:,0] = start*b[:,0]
    scale[:,0] = alpha[:,0].sum(-1)
    alpha[:,0] /= scale[:,0,None]
    for d in range(1,t):
        alpha[:,d] = (alpha[:,d-1]@trans)*b[:,d]
        scale[:,d] = alpha[:,d].sum(-1)
        alpha[:,d] /= scale[:,d,None]
    loglik = float((np.log(scale)+offset[...,0]).sum())
    if not backward:
        return loglik, alpha
    beta = np.ones_like(b)
    for d in range(t-2,-1,-1):
        beta[:,d] = (b[:,d+1]*beta[:,d+1])@trans.T / scale[:,d+1,None]
    gamma = alpha*beta
    gamma /= gamma.sum(-1,keepdims=True)
    xi = np.zeros((k,k))
    for d in range(t-1):
        xi += (alpha[:,d,:,None]*trans[None,:,:]
               *(b[:,d+1]*beta[:,d+1])[:,None,:]
               /scale[:,d+1,None,None]).sum(0)
    return loglik, gamma, xi


def stationary(trans):
    k = len(trans)
    pi = np.linalg.lstsq(np.vstack((trans.T-np.eye(k),np.ones(k))),
                         np.r_[np.zeros(k),1.],rcond=None)[0].clip(0)
    return pi/pi.sum()


def fit_one(x, k, seed, max_iter=300, tol=1e-5):
    flat = x.reshape(-1,2)
    km = KMeans(n_clusters=k,random_state=seed,n_init=1).fit(flat)
    means = km.cluster_centers_.copy()
    covs = np.array([np.cov(flat[km.labels_==j].T)+np.eye(2)*1e-5 for j in range(k)])
    start = np.ones(k)/k
    trans = np.ones((k,k))*.2/k + np.eye(k)*.8
    trace=[]
    for it in range(max_iter):
        ll,gamma,xi = forward_backward(x,start,trans,means,covs)
        trace.append(ll)
        if it and abs(trace[-1]-trace[-2]) < tol:
            break
        weights = gamma.sum((0,1))
        start = (gamma[:,0].sum(0)+1e-8)/(len(x)+k*1e-8)
        trans = xi+1e-8
        trans /= trans.sum(1,keepdims=True)
        means = np.einsum('ntk,nti->ki',gamma,x)/weights[:,None]
        delta = x[:,:,None,:]-means
        covs = np.einsum('ntk,ntki,ntkj->kij',gamma,delta,delta)/weights[:,None,None]
        # Eigenvalue floor avoids singular Gaussian likelihoods.
        v,u=np.linalg.eigh(covs)
        covs=np.einsum('kij,kj,klj->kil',u,v.clip(1e-5),u)
    final_ll=forward_backward(x,start,trans,means,covs,False)[0]
    if final_ll!=trace[-1]: trace.append(final_ll)
    order=means[:,0].argsort()
    trans=trans[np.ix_(order,order)]
    result=dict(k=k,seed=seed,start=start[order],trans=trans,
                means=means[order],covs=covs[order],stationary=stationary(trans),
                loglik=final_ll,trace=trace,iterations=it+1,
                converged=it<max_iter-1)
    result['bic']=-2*final_ll+(k*k+5*k-1)*np.log(flat.shape[0])
    return result


def fit(x):
    candidates=[]
    for k in (2,3,4):
        for seed in (11,29,47):
            m=fit_one(x,k,seed)
            candidates.append(m)
    best=min(candidates,key=lambda m:m['bic'])
    return best,candidates


def conditional_median(model, history, z):
    # A fresh stationary prior starts each seven-day filter.
    _,alpha=forward_backward(history[None,:,:],model['stationary'],model['trans'],
                              model['means'],model['covs'],False)
    prior=alpha[0,-1]@model['trans']
    mu,cov=model['means'],model['covs']
    varz=cov[:,1,1]
    logw=np.log(prior.clip(1e-300))-.5*(np.log(2*np.pi*varz)+(z-mu[:,1])**2/varz)
    weights=np.exp(logw-logw.max()); weights/=weights.sum()
    cond_mean=mu[:,0]+cov[:,0,1]/varz*(z-mu[:,1])
    sd=np.sqrt((cov[:,0,0]-cov[:,0,1]**2/varz).clip(1e-10))
    lo=float(np.min(cond_mean-10*sd)); hi=float(np.max(cond_mean+10*sd))
    for _ in range(60):
        mid=(lo+hi)/2
        if weights@ndtr((mid-cond_mean)/sd)<.5: lo=mid
        else: hi=mid
    return max(0.,(lo+hi)/2)


def selfcheck():
    # Exact path enumeration tests the scaled forward likelihood independently.
    x=np.array([[[.1,.4],[.7,.8],[.3,.5]]])
    pi=np.array([.6,.4]); a=np.array([[.8,.2],[.3,.7]])
    mu=np.array([[.2,.3],[.8,.7]]); cov=np.array([np.eye(2)*.1,np.eye(2)*.2])
    logb=emission(x,mu,cov)[0]
    total=0.
    for path in itertools.product(range(2),repeat=3):
        p=pi[path[0]]*np.exp(logb[0,path[0]])
        for t in (1,2): p*=a[path[t-1],path[t]]*np.exp(logb[t,path[t]])
        total+=p
    ll,gamma,xi=forward_backward(x,pi,a,mu,cov)
    np.testing.assert_allclose(ll,np.log(total),atol=1e-12)
    np.testing.assert_allclose(gamma.sum(-1),1,atol=1e-12)
    np.testing.assert_allclose(xi.sum(),2,atol=1e-12)
    np.testing.assert_allclose(stationary(a)@a,stationary(a),atol=1e-12)
    one=dict(stationary=np.ones(1),trans=np.ones((1,1)),means=np.array([[.5,.4]]),
             covs=np.array([[[.04,.01],[.01,.09]]]))
    expected=.5+.01/.09*(.7-.4)
    np.testing.assert_allclose(conditional_median(one,x[0],.7),expected,atol=1e-12)
    return dict(forward_enumeration=True,posterior_normalization=True,
                stationary_equation=True,conditional_gaussian_median=True)
