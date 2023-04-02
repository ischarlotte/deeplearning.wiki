## 2.6 概率
### 投骰子实验
#### 1.导入库：
[关于d2l](https://github.com/ischarlotte/deeplearning/wiki/about-d2l-and-metaplot)
```
import torch
from torch.distributions import multinomial
from d2l import torch as d2l
```
#### 2.模拟抽样
multinomial.Multinomial(1, fair_probs)创建了一个多项式分布对象，它表示进行**一次实验**，试图从 *给定的概率分布* 中抽取一个样本。其中参数1表示只抽取一个样本，fair_probs表示抽样的概率分布。

最后，.sample() 方法执行一次随机抽样操作，并返回一个张量，它包含了一个元素值为 1，其余为 0 的向量。这个向量的长度为 6，每个位置表示一个骰子面，抽中的位置对应的值为 1，其余位置对应的值为 0。
```
#创建一个长度为6的张量，每个元素的值为1/6
fair_probs = torch.ones([6])/6
#抽样一次
multinomial.Multinomial(1, fair_probs).sample()
```
#### 运行结果：
`tensor([0.,1.,0.,0.,0.]) `
#### 3.抽样10次：
sample会返回一个张量，元素是在进行10次抽样时每个位置抽到的次数
```
multinomial.Multinomial(10, fair_probs).sample()
```
#### 运行结果：
`
tensor([0., 3., 3., 1., 0., 3.])
`
#### 4.抽样1000次，并用一个变量获取返回的张量，再用这个张量去除以抽样次数，即可得到每个位置出现的概率（即骰子的每个面出现的概率）
```
counts = multinomial.Multinomial(1000, fair_probs).sample()
counts / 1000
```
#### 运行结果：
`
tensor([0.1710, 0.1590, 0.1460, 0.1770, 0.1720, 0.1750])
`
可以发现跟真实概率相差不大
#### 5.接下来进行500组实验，并观察概率变化：
```
#进行 500 组实验，每次实验抽样 10 次，返回一个大小为 500X6的张量
counts = multinomial.Multinomial(10, fair_probs).sample((500,))
#对列进行累加
cum_counts = counts.cumsum(dim=0)
#每一行的每个元素处于该行的总数目，即可得到该行每个元素出现的概率， dim=1表示行求和， keepdims=True表示仅在行内进行求和，将6维变成1维
estimates = cum_counts / cum_counts.sum(dim=1, keepdims=True)
```
#### 可视化：
```
#设置图像大小
d2l.set_figsize((6,4.5))
for i in range(6):
    d2l.plt.plot()
```
![result](../deeplearning/2_6概率论图1.png)
