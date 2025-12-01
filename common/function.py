import numpy as np

def sigmod(x):
    return 1/(1 + np.exp(-x))


def softmax(x):
    x_shift = x - np.max(x)
    exp_x = np.exp(x_shift)
    return exp_x/np.sum(exp_x) 

def cross_entropy_error(y,t):
    '''
        处理单条数据/批量数据
    '''
    if y.ndim == 1: #将单条数据转换为二维的形式，与批量数据的格式统一
        t = t.reshape(1, t.size)    
        y = y.reshape(1, t.size)
    
    if t.size == y.size: #形状一致，说明是one-hot编码
        t = t.argmax(axis = 1) #直接对每一行取1的下标位置
    
    batch_size = y.shape[0]

    return - np.sum(np.log(y[np.arange(batch_size),t] + 1e-7))  #注意这里，y[np.arange(batch_size),t] 从y中取出了对应真实标签对应的概率组成向量,然后利用np.log()计算

def numerical_gradient(f,x):
    '''
        数值微分,传入损失函数f，权重x
    '''
    h = 1e-4
    grad = np.zeros_like(x)

    it = np.nditer(x,flags=['multi_index'],op_flags=['readwrite']) #迭代器，遍历元素
    while not it.finished:
        idx = it.multi_index #包含行列的坐标
        tmp = x[idx]
        x[idx] = tmp + h
        fxh1 = f(x) #微小变化后，计算所有数据的loss

        x[idx] = tmp - h
        fxh2 = f(x)
        grad[idx] = (fxh1 - fxh2)/(2*h)

        it.iternext()

    return grad



