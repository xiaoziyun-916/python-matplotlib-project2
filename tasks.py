"""Matplotlib views of fitted Iris classifiers."""
import numpy as np
from matplotlib.colors import ListedColormap, Normalize

NAMES = ['setosa', 'versicolor', 'virginica']
COLORS = ['#3978b5', '#e69f00', '#009e73']
LABELS = ['Sepal width (cm)', 'Petal length (cm)', 'Petal width (cm)']

def plot_regions(ax, xx, yy, region, X, y):
    ax.contourf(xx, yy, region, levels=np.arange(4)-.5, cmap=ListedColormap(COLORS), alpha=.22)
    ax.contour(xx, yy, region, levels=[.5,1.5], colors='gray', linewidths=.7)
    for k, name in enumerate(NAMES):
        ax.scatter(*X[y==k].T, color=COLORS[k], edgecolors='black', linewidths=.4, s=24, label=name)
    ax.set(xlabel=LABELS[1], ylabel=LABELS[2], xlim=(xx.min(),xx.max()), ylim=(yy.min(),yy.max()), title='Predicted regions and observed flowers')
    ax.legend()

def plot_probabilities(axes, xx, yy, probabilities, class_names):
    for i, (ax,name) in enumerate(zip(axes,class_names)):
        m=ax.contourf(xx,yy,probabilities[:,:,i],levels=np.linspace(0,1,21),cmap='viridis',norm=Normalize(0,1))
        ax.set(title=f'P({name})',xlabel=LABELS[1],ylabel=LABELS[2])
    axes[0].figure.colorbar(m,ax=list(axes),ticks=np.linspace(0,1,6),label='Probability')

def setup(ax,X):
    ax.set(xlabel=LABELS[0],ylabel=LABELS[1],zlabel=LABELS[2],xlim=(X[:,0].min(),X[:,0].max()),ylim=(X[:,1].min(),X[:,1].max()),zlim=(X[:,2].min(),X[:,2].max()))
    ax.view_init(elev=24,azim=-58)

def plane(ax,model,X):
    w=model.coef_[0]; b=model.intercept_[0]
    # Solve along the strongest coefficient to avoid division by a small value.
    k=int(np.argmax(abs(w))); other=[i for i in range(3) if i!=k]
    a,c=np.meshgrid(*[np.linspace(X[:,i].min(),X[:,i].max(),60) for i in other]); coords=[None]*3
    coords[other[0]]=a; coords[other[1]]=c
    z=-(b+w[other[0]]*a+w[other[1]]*c)/w[k]
    coords[k]=np.where((z>=X[:,k].min())&(z<=X[:,k].max()),z,np.nan)
    ax.plot_surface(*coords,color='gray',alpha=.35,linewidth=0)

def observed(ax,X,y,outline=False):
    for k in (1,2):
        ax.scatter(*X[y==k].T,s=25,facecolors='none' if outline else COLORS[k],edgecolors=COLORS[k] if outline else 'black',marker='o' if k==1 else '^',label=NAMES[k],depthshade=False)
    ax.legend(loc='upper left')

def plot_boundary_3d(ax,model,X,y):
    setup(ax,X); plane(ax,model,X); observed(ax,X,y); ax.set_title('Decision plane: P(virginica) = 0.5')

def plot_probability_3d(ax,model,X,y):
    setup(ax,X)
    probes=np.stack(np.meshgrid(*[np.linspace(X[:,i].min(),X[:,i].max(),n) for i,n in enumerate([11,15,11])]),axis=-1).reshape(-1,3)
    q=model.predict_proba(probes)[:,list(model.classes_).index(2)]
    m=ax.scatter(*probes.T,c=q,cmap='viridis',norm=Normalize(0,1),s=9,alpha=.45,depthshade=False)
    observed(ax,X,y,True); ax.figure.colorbar(m,ax=ax,shrink=.65,pad=.12,label='P(virginica)'); ax.set_title('Probability across 3D feature space')

def plot_extension(ax,model,X,y):
    """Overlay the probability volume and the decision plane."""
    plot_probability_3d(ax,model,X,y); plane(ax,model,X); ax.set_title('Probability probes and 0.5 decision plane')
