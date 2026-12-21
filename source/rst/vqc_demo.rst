使用自动微分模拟的量子机器学习示例
######################################

下面的例子使用 ``pyvqnet.qnn.vqc`` 下的变分量子线路接口实现了一些量子机器学习算法和示例。 ``pyvqnet.qnn.vqc`` 下的变分量子线路接口使用态矢(statevectors) 来表示量子态在量子逻辑门下的演化,基于自动微分计算变分量子线路中的梯度。

请注意以下例子中 ``pyvqnet.qnn.vqc.QMachine`` 的使用,该类存放了量子态矢的数据,当计算批量数据时候或者每次进行测量之后,必须进行 ``pyvqnet.qnn.vqc.QMachine.reset_states`` 重新初始化态矢数据到输入数据的batch_size大小。
``pyvqnet.qnn.vqc`` 还提供了 MeasureAll,Probability,Samples 等测量接口。

此外, ``pyvqnet.qnn.vqc.QModule`` 为用户定义的计算自动微分量子线路模型需要继承的类,需要像经典神经网络模型一样,定义 `__init__` 以及 `forward` 函数。
当模型最后的 ``QTensor`` 运行 `backward` 后,就能使用自动微分模拟计算出 ``QModule`` 中变分量子线路的参数梯度,并可以通过梯度下降法相关的优化器进行更新。



Circuit-centric quantum classifiers算法示例
=========================================================

这个例子使用 ``pyvqnet.qnn.vqc`` 实现了论文 `Circuit-centric quantum classifiers <https://arxiv.org/pdf/1804.00633.pdf>`_ 中可变量子线路进行二分类任务。
该例子用来判断一个二进制数是奇数还是偶数。通过将二进制数编码到量子比特上,通过优化线路中的可变参数,使得该线路z方向测量值可以指示该输入为奇数还是偶数。
变分量子线路通常定义一个子线路,这是一种基本的电路架构,可以通过重复层构建复杂变分电路。
我们的电路层由多个旋转逻辑门以及将每个量子位与其相邻的量子位纠缠在一起的 ``CNOT`` 逻辑门组成。
我们还需要一个线路将经典数据编码到量子态上,使得线路测量的输出与输入有关联。
本例中,我们把二进制输入编码到对应顺序的量子比特上。例如输入数据1101被编码到4个量子比特。

.. code-block::

    import sys
    sys.path.insert(0, "../")
    import random
    import numpy as np

    from pyvqnet.optim import sgd
    from pyvqnet.tensor.tensor import QTensor
    from pyvqnet.dtype import kfloat32,kint64
    from pyvqnet.qnn.vqc import QMachine, RX, RY, CNOT, PauliX, qmatrix, PauliZ,qmeasure,qcircuit,VQC_RotCircuit
    from pyvqnet.tensor import QTensor, tensor
    import pyvqnet
    from pyvqnet.nn import Parameter

    random.seed(1234)


    class QModel(pyvqnet.nn.Module):
        def __init__(self, num_wires, dtype):
            super(QModel, self).__init__()

            self._num_wires = num_wires
            self._dtype = dtype
            self.qm = QMachine(num_wires, dtype=dtype)

            self.w = Parameter((2,4,3),initializer=pyvqnet.utils.initializer.quantum_uniform)
            self.cnot = CNOT(wires=[0, 1])

        def forward(self, x, *args, **kwargs):
            self.qm.reset_states(x.shape[0])

            def get_cnot(nqubits,qm):
                for i in range(len(nqubits) - 1):
                    CNOT(wires = [nqubits[i], nqubits[i + 1]])(q_machine = qm)
                CNOT(wires = [nqubits[len(nqubits) - 1], nqubits[0]])(q_machine = qm)


            def build_circuit(weights, xx, nqubits,qm):
                def Rot(weights_j, nqubits,qm):
                    VQC_RotCircuit(qm,nqubits,weights_j)

                def basisstate(qm,xx, nqubits):
                    for i in nqubits:
                        qcircuit.rz(q_machine=qm, wires=i, params=xx[:,i])
                        qcircuit.ry(q_machine=qm, wires=i, params=xx[:,i])
                        qcircuit.rz(q_machine=qm, wires=i, params=xx[:,i])

                basisstate(qm,xx,nqubits)

                for i in range(weights.shape[0]):

                    weights_i = weights[i, :, :]
                    for j in range(len(nqubits)):
                        weights_j = weights_i[j]
                        Rot(weights_j, nqubits[j],qm)
                    get_cnot(nqubits,qm)

            build_circuit(self.w, x,range(4),self.qm)

            return qmeasure.MeasureAll(obs={'Z0': 1})(self.qm)
        

数据载入,模型训练流程的代码:

.. code-block::


    qvc_train_data = [
        0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1,
        1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1,
        1, 1, 1, 0, 1, 1, 1, 1, 1, 0
    ]
    qvc_test_data = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0]
    batch_size = 5
    
    def dataloader(data, label, batch_size, shuffle=True) -> np:
        if shuffle:
            for _ in range(len(data) // batch_size):
                random_index = np.random.randint(0, len(data), (batch_size, 1))
                yield data[random_index].reshape(batch_size,
                                                -1), label[random_index].reshape(
                                                    batch_size, -1)
        else:
            for i in range(0, len(data) - batch_size + 1, batch_size):
                yield data[i:i + batch_size], label[i:i + batch_size]


    def get_accuracy(result, label):
        result, label = np.array(result.data), np.array(label.data)
        score = np.sum(np.argmax(result, axis=1) == np.argmax(label, 1))
        return score


    def vqc_get_data(dataset_str):
        """
        Tranform data to valid form
        """
        if dataset_str == "train":
            datasets = np.array(qvc_train_data)

        else:
            datasets = np.array(qvc_test_data)

        datasets = datasets.reshape([-1, 5])
        data = datasets[:, :-1]
        label = datasets[:, -1].astype(int)
        label = label.reshape(-1, 1)
        return data, label


    def vqc_square_loss(labels, predictions):
        loss = 0
        
        loss = (labels - predictions) ** 2

        loss = tensor.mean(loss, dim=0)
        return loss
    def run2():
        """
        Main run function
        """
        model = QModel(4,pyvqnet.kcomplex64)

        optimizer = sgd.SGD(model.parameters(), lr=0.5)

        epoch = 25

        print("start training..............")
        model.train()

        datas, labels = vqc_get_data("train")

        for i in range(epoch):
            sum_loss = 0
            count  =0
            accuary = 0
            for data, label in dataloader(datas, labels, batch_size, False):
                optimizer.zero_grad()
                data, label = QTensor(data,dtype=kfloat32), QTensor(label,dtype=kint64)

                result = model(data)

                loss_b = vqc_square_loss(label, result)
                loss_b.backward()
                optimizer._step()
                sum_loss += loss_b.item()
                count += batch_size
                accuary += get_accuracy(result, label)
            print(
                f"epoch:{i}, #### loss:{sum_loss/count} #####accuracy:{accuary/count}"
            )

    run2()
    """
    epoch:0, #### loss:0.07805998176336289 #####accuracy:1.0
    epoch:1, #### loss:0.07268960326910019 #####accuracy:1.0
    epoch:2, #### loss:0.06934810429811478 #####accuracy:1.0
    epoch:3, #### loss:0.06652230024337769 #####accuracy:1.0
    epoch:4, #### loss:0.06363258957862854 #####accuracy:1.0
    epoch:5, #### loss:0.0604777917265892 #####accuracy:1.0
    epoch:6, #### loss:0.05711844265460968 #####accuracy:1.0
    epoch:7, #### loss:0.053814482688903806 #####accuracy:1.0
    epoch:8, #### loss:0.05088095813989639 #####accuracy:1.0
    epoch:9, #### loss:0.04851257503032684 #####accuracy:1.0
    epoch:10, #### loss:0.04672074168920517 #####accuracy:1.0
    epoch:11, #### loss:0.04540069997310638 #####accuracy:1.0
    epoch:12, #### loss:0.04442296177148819 #####accuracy:1.0
    epoch:13, #### loss:0.04368099868297577 #####accuracy:1.0
    epoch:14, #### loss:0.04310029000043869 #####accuracy:1.0
    epoch:15, #### loss:0.04263183027505875 #####accuracy:1.0
    epoch:16, #### loss:0.04224379360675812 #####accuracy:1.0
    epoch:17, #### loss:0.041915199160575865 #####accuracy:1.0
    epoch:18, #### loss:0.04163179695606232 #####accuracy:1.0
    epoch:19, #### loss:0.041383542120456696 #####accuracy:1.0
    epoch:20, #### loss:0.0411631852388382 #####accuracy:1.0
    epoch:21, #### loss:0.04096531867980957 #####accuracy:1.0
    epoch:22, #### loss:0.04078584611415863 #####accuracy:1.0
    epoch:23, #### loss:0.0406215637922287 #####accuracy:1.0
    epoch:24, #### loss:0.040470016002655027 #####accuracy:1.0
    """


量子自然梯度接口示例
===================================
量子机器学习模型一般使用梯度下降法对可变量子逻辑线路中参数进行优化。经典梯度下降法公式如下:

.. math:: \theta_{t+1} = \theta_t -\eta \nabla \mathcal{L}(\theta),

本质上,每次迭代时候,我们将计算参数空间下,梯度下降最陡的方向作为参数变化的方向。
在空间中任何一个方向,在局部范围内下降的速度都不如负梯度方向快。
不同空间上,最速下降方向的推导是依赖于参数微分的范数——距离度量。距离度量在这里起着核心作用,
不同的度量会得到不同的最速下降方向。对于经典优化问题中参数所处的欧几里得空间,最速下降方向就是负梯度方向。
即使如此,在参数优化的每一步,由于损失函数随着参数的变化,其参数空间发生变换。使得找到另一个更优的距离范数成为可能。

`量子自然梯度法 <https://arxiv.org/abs/1909.02108>`_ 借鉴经典自然梯度法的概念 `Amari (1998) <https://www.mitpressjournals.org/doi/abs/10.1162/089976698300017746>`__ ,
我们改为将优化问题视为给定输入的可能输出值的概率分布(即,最大似然估计),则更好的方法是在分布
空间中执行梯度下降,它相对于参数化是无量纲和不变的. 因此,无论参数化如何,每个优化步骤总是会为每个参数选择最佳步长。
在量子机器学习任务中,量子态空间拥有一个独特的不变度量张量,称为 Fubini-Study 度量张量 :math:`g_{ij}`。
该张量将量子线路参数空间中的最速下降转换为分布空间中的最速下降。
量子自然梯度的公式如下:

.. math:: \theta_{t+1} = \theta_t - \eta g^{+}(\theta_t)\nabla \mathcal{L}(\theta),

其中 :math:`g^{+}` 是伪逆。

以下我们基于VQNet实现对一个量子变分线路参数进行量子自然梯度优化的例子,其中 ``wrapper_calculate_qng`` 是需要加到待计算量子自然梯度的模型的forward函数的装饰器。
通过 ``pyvqnet.qnn.vqc.QNG`` 的 量子自然梯度优化器,可对模型注册的 `Parameter` 类型的参数优化。

我们的目标是使如下的量子变分线路的期望最小,可见其中含有两层共3个量子含参逻辑门,第一层由0和1比特上的 RZ, RY 逻辑门构成,第二层由2比特上的RX 逻辑门构成。

.. image:: ./images/qng_all_cir.png
   :width: 600 px
   :align: center

|

.. code-block::


    import sys
    sys.path.insert(0, "../")
    import numpy as np
    import pyvqnet
    from pyvqnet.qnn import vqc
    from pyvqnet.qnn.vqc import wrapper_calculate_qng
    from pyvqnet.tensor import QTensor
    import matplotlib.pyplot as plt



    class Hmodel(vqc.Module):
        def __init__(self, num_wires, dtype,init_t):
            super(Hmodel, self).__init__()
            self._num_wires = num_wires
            self._dtype = dtype
            self.qm = vqc.QMachine(num_wires, dtype=dtype)

            self.p = pyvqnet.nn.Parameter([4], dtype=pyvqnet.kfloat64)
            self.p.init_from_tensor(init_t)
            self.ma = vqc.MeasureAll(obs={"Y0":1})

        @wrapper_calculate_qng
        def forward(self, x, *args, **kwargs):
            self.qm.reset_states(1)
            vqc.ry(q_machine=self.qm, wires=0, params=np.pi / 4)
            vqc.ry(q_machine=self.qm, wires=1, params=np.pi / 3)
            vqc.ry(q_machine=self.qm, wires=2, params=np.pi / 7)

            # V0(theta0, theta1): Parametrized layer 0
            vqc.rz(q_machine=self.qm, wires=0, params=self.p[0])
            vqc.rz(q_machine=self.qm, wires=1, params=self.p[1])

            # W1: non-parametrized gates
            vqc.cnot(q_machine=self.qm, wires=[0, 1])
            vqc.cnot(q_machine=self.qm, wires=[1, 2])

            # V_1(theta2, theta3): Parametrized layer 1
            vqc.ry(q_machine=self.qm, params=self.p[2], wires=1)
            vqc.rx(q_machine=self.qm, params=self.p[3], wires=2)

            # W2: non-parametrized gates
            vqc.cnot(q_machine=self.qm, wires=[0, 1])
            vqc.cnot(q_machine=self.qm, wires=[1, 2])

            return self.ma(q_machine=self.qm)



    class Hmodel2(vqc.Module):
        def __init__(self, num_wires, dtype,init_t):
            super(Hmodel2, self).__init__()
            self._num_wires = num_wires
            self._dtype = dtype
            self.qm = vqc.QMachine(num_wires, dtype=dtype)

            self.p = pyvqnet.nn.Parameter([4], dtype=pyvqnet.kfloat64)
            self.p.init_from_tensor(init_t)
            self.ma = vqc.MeasureAll(obs={"Y0":1})

        def forward(self, x, *args, **kwargs):
            self.qm.reset_states(1)
            vqc.ry(q_machine=self.qm, wires=0, params=np.pi / 4)
            vqc.ry(q_machine=self.qm, wires=1, params=np.pi / 3)
            vqc.ry(q_machine=self.qm, wires=2, params=np.pi / 7)

            # V0(theta0, theta1): Parametrized layer 0
            vqc.rz(q_machine=self.qm, wires=0, params=self.p[0])
            vqc.rz(q_machine=self.qm, wires=1, params=self.p[1])

            # W1: non-parametrized gates
            vqc.cnot(q_machine=self.qm, wires=[0, 1])
            vqc.cnot(q_machine=self.qm, wires=[1, 2])

            # V_1(theta2, theta3): Parametrized layer 1
            vqc.ry(q_machine=self.qm, params=self.p[2], wires=1)
            vqc.rx(q_machine=self.qm, params=self.p[3], wires=2)

            # W2: non-parametrized gates
            vqc.cnot(q_machine=self.qm, wires=[0, 1])
            vqc.cnot(q_machine=self.qm, wires=[1, 2])

            return self.ma(q_machine=self.qm)


使用SGD经典梯度下降法作为基线比较量子自然梯度，带动量的量子自然梯度在相同迭代次数下的损失值变化情况,可见使用量子自然梯度,该损失函数下降更快。

.. code-block::

    steps = range(200)

    x = QTensor([0.432, -0.123, 0.543, 0.233],
                dtype=pyvqnet.kfloat64)
    qng_model = Hmodel(3, pyvqnet.kcomplex128,x)
    qng = pyvqnet.qnn.vqc.QNG(qng_model, 0.01)
    qng_cost = []
    for s in steps:
        qng.zero_grad()
        qng.step(None)
        yy = qng_model(None).to_numpy().reshape([1])
        qng_cost.append(yy)


    x = QTensor([0.432, -0.123, 0.543, 0.233],
                dtype=pyvqnet.kfloat64)
    qng_model = Hmodel(3, pyvqnet.kcomplex128,x)
    qng = pyvqnet.qnn.vqc.QNG(qng_model, 0.01,0.1)
    qng_m_cost = []
    for s in steps:
        qng.zero_grad()
        qng.step(None)
        yy = qng_model(None).to_numpy().reshape([1])
        qng_m_cost.append(yy)

    x = QTensor([0.432, -0.123, 0.543, 0.233],
                requires_grad=True,
                dtype=pyvqnet.kfloat64)
    qng_model = Hmodel2(3, pyvqnet.kcomplex128,x)
    sgd = pyvqnet.optim.SGD(qng_model.parameters(), lr=0.01)
    sgd_cost = []
    for s in steps:
        
        sgd.zero_grad()
        y = qng_model(None)
        y.backward()
        sgd.step()

        sgd_cost.append(y.to_numpy().reshape([1]))

    plt.plot(qng_m_cost, "r", label="Quantum natural gradient descent with Momentum")
    plt.plot(qng_cost, "b", label="Quantum natural gradient descent")
    plt.plot(sgd_cost, "g", label="Vanilla gradient descent")

    plt.ylabel("Cost function value")
    plt.xlabel("Optimization steps")
    plt.legend()
    plt.savefig('qng_new_compare.png')




.. image:: ./images/qng_vs_sgd.png
   :width: 600 px
   :align: center

|


用于手写数字识别的量子核函数模型
=============================================

下面的例子使用 ``pyvqnet.qnn.vqc`` 下的变分量子线路接口实现了论文 `Quantum Advantage Seeker with Kernels (QuASK): a software framework to speed up the research in quantum machine learning <https://link.springer.com/article/10.1007/s42484-023-00107-2>`_ 中的量子核函数,基于手写数字数据集来对量子核的性能进行评估。


本次实验基于crz、ZZFeatureMap逻辑门实现了量子核矩阵以及量子核映射中两种线路的设计。
算法输入数据为维度8*8的手写数字数据集, 通过PCA降维, 将输入的数据降维到相应的比特数的维度如2、4、8, 之后对数据进行标准化处理后, 获取训练数据集以及测试数据用于训练, 本次实现可分为两个, 分别为量子核矩阵以及核映射。
量子核矩阵由量子线路计算每一对数据的相似度,随后组成矩阵后输出；
量子核映射则分别计算两组数据映射后计算两组数据的相似度矩阵。

具体代码实现如下,需要额外安装 `sklearn`, `scipy` 等:

.. code-block::


    import numpy as np
    from sklearn.svm import SVC
    from sklearn import datasets
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    from scipy.linalg import sqrtm
    import matplotlib.pyplot as plt
    from scipy.linalg import expm
    import numpy.linalg as la


    import sys
    sys.path.insert(0, "../")
    import pyvqnet

    from pyvqnet.dtype import *

    from pyvqnet.tensor.tensor import QTensor
    from pyvqnet.qnn.vqc import PauliZ, VQC_ZZFeatureMap,PauliX,PauliY,hadamard,crz,rz
    from pyvqnet.qnn.vqc import QMachine
    from pyvqnet.qnn.vqc import MeasureAll
    from pyvqnet import tensor
    import functools as ft

    np.random.seed(42)
    # data load
    digits = datasets.load_digits(n_class=2)
    # create lists to save the results
    gaussian_accuracy = []
    quantum_accuracy = []
    projected_accuracy = []
    quantum_gaussian = []
    projected_gaussian = []

    # reduce dimensionality

    def custom_data_map_func(x):
        """
        custom data map function
        """
        coeff = x[0] if x.shape[0] == 1 else ft.reduce(lambda m, n: m * n, x)
        return coeff.reshape([1])

    def vqnet_quantum_kernel(X_1, X_2=None):

        if X_2 is None:
            X_2 = X_1  # Training Gram matrix
        assert (
            X_1.shape[1] == X_2.shape[1]
        ), "The training and testing data must have the same dimensionality"
        N = X_1.shape[1]

        # create projector (measures probability of having all "00...0")
        projector = np.zeros((2**N, 2**N))
        projector[0, 0] = 1
        projector = QTensor(projector,dtype=kcomplex128)
        # define the circuit for the quantum kernel ("overlap test" circuit)

        def kernel(x1, x2):
            qm = QMachine(N, dtype=kcomplex128)

            for i in range(N):
                hadamard(q_machine=qm, wires=i)
                rz(q_machine=qm,params=QTensor(2 * x1[i],dtype=kfloat64), wires=i)
            for i in range(N):
                for j in range(i + 1, N):
                    crz(q_machine=qm,params=QTensor(2 * (np.pi - x1[i]) * (np.pi - x1[j]),dtype=kfloat64), wires=[i, j])

            for i in range(N):
                for j in range(i + 1, N):
                    crz(q_machine=qm,params=QTensor(2 * (np.pi - x2[i]) * (np.pi - x2[j]),dtype=kfloat64), wires=[i, j],use_dagger=True)
            for i in range(N):
                rz(q_machine=qm,params=QTensor(2 * x2[i],dtype=kfloat64), wires=i,use_dagger=True)
                hadamard(q_machine=qm, wires=i,use_dagger=True)

            states_1 = qm.states.reshape((1,-1))
            states_1 = tensor.conj(states_1)

            states_2 = qm.states.reshape((-1,1))

            result = tensor.matmul(tensor.conj(states_1), projector)
            result = tensor.matmul(result, states_2)
            return result.to_numpy()[0][0].real

        gram = np.zeros(shape=(X_1.shape[0], X_2.shape[0]))
        for i in range(len(X_1)):
            for j in range(len(X_2)):
                gram[i][j] = kernel(X_1[i], X_2[j])

        return gram


    def vqnet_projected_quantum_kernel(X_1, X_2=None, params=QTensor([1.0])):

        if X_2 is None:
            X_2 = X_1  # Training Gram matrix
        assert (
            X_1.shape[1] == X_2.shape[1]
        ), "The training and testing data must have the same dimensionality"


        def projected_xyz_embedding(X):
            
            N = X.shape[1]

            def proj_feature_map(x):
                qm = QMachine(N, dtype=kcomplex128)
                VQC_ZZFeatureMap(x, qm, data_map_func=custom_data_map_func, entanglement="linear")

                return (
                    [MeasureAll(obs={f"X{i}":1})(qm) for i in range(N)]
                    + [MeasureAll(obs={f"Y{i}":1})(qm) for i in range(N)]
                    + [MeasureAll(obs={f"Z{i}":1})(qm) for i in range(N)]
                )

            # build the gram matrix
            X_proj = [proj_feature_map(x) for x in X]

            return X_proj
        X_1_proj = projected_xyz_embedding(QTensor(X_1))
        X_2_proj = projected_xyz_embedding(QTensor(X_2))


        # build the gram matrix

        gamma = params[0]
        gram = tensor.zeros(shape=[X_1.shape[0], X_2.shape[0]],dtype=kfloat64)

        for i in range(len(X_1_proj)):
            for j in range(len(X_2_proj)):
                result = [a - b for a,b in zip(X_1_proj[i], X_2_proj[j])]
                result = [a**2 for a in result]
                value = tensor.exp(-gamma * sum(result).squeeze(0))
                gram[i,j] = value
        return gram


    def calculate_generalization_accuracy(
        training_gram, training_labels, testing_gram, testing_labels
    ):

        svm = SVC(kernel="precomputed")
        svm.fit(training_gram, training_labels)

        y_predict = svm.predict(testing_gram)
        correct = np.sum(testing_labels == y_predict)
        accuracy = correct / len(testing_labels)
        return accuracy

    import time
    qubits = [2, 4, 8]

    for n in qubits:
        n_qubits = n
        x_tr, x_te , y_tr , y_te = train_test_split(digits.data, digits.target, test_size=0.3, random_state=22)

        pca = PCA(n_components=n_qubits).fit(x_tr)
        x_tr_reduced = pca.transform(x_tr)
        x_te_reduced = pca.transform(x_te)

        # normalize and scale

        std = StandardScaler().fit(x_tr_reduced)
        x_tr_norm = std.transform(x_tr_reduced)
        x_te_norm = std.transform(x_te_reduced)

        samples = np.append(x_tr_norm, x_te_norm, axis=0)
        minmax = MinMaxScaler((-1,1)).fit(samples)
        x_tr_norm = minmax.transform(x_tr_norm)
        x_te_norm = minmax.transform(x_te_norm)

        # select only 100 training and 20 test data

        tr_size = 100
        x_tr = x_tr_norm[:tr_size]
        y_tr = y_tr[:tr_size]

        te_size = 20
        x_te = x_te_norm[:te_size]
        y_te = y_te[:te_size]

        quantum_kernel_tr = vqnet_quantum_kernel(X_1=x_tr)

        projected_kernel_tr = vqnet_projected_quantum_kernel(X_1=x_tr)

        quantum_kernel_te = vqnet_quantum_kernel(X_1=x_te, X_2=x_tr)

        projected_kernel_te = vqnet_projected_quantum_kernel(X_1=x_te, X_2=x_tr)

        quantum_accuracy.append(calculate_generalization_accuracy(quantum_kernel_tr, y_tr, quantum_kernel_te, y_te))
        print(f"qubits {n}, quantum_accuracy {quantum_accuracy[-1]}")
        projected_accuracy.append(calculate_generalization_accuracy(projected_kernel_tr.to_numpy(), y_tr, projected_kernel_te.to_numpy(), y_te))
        print(f"qubits {n}, projected_accuracy {projected_accuracy[-1]}")

    # train_size 100 test_size 20
    #
    # qubits 2, quantum_accuracy 1.0
    # qubits 2, projected_accuracy 1.0
    # qubits 4, quantum_accuracy 1.0
    # qubits 4, projected_accuracy 1.0
    # qubits 8, quantum_accuracy 0.45
    # qubits 8, projected_accuracy 1.0

    # train_size 100 test_size 100
    #
    # qubits 2, quantum_accuracy 1.0
    # qubits 2, projected_accuracy 0.99
    # qubits 4, quantum_accuracy 0.99
    # qubits 4, projected_accuracy 0.98
    # qubits 8, quantum_accuracy 0.51
    # qubits 8, projected_accuracy 0.99


基于小样本的量子卷积神经网络模型
=============================================

下面的例子使用2.0.8新加入的 ``pyvqnet.qnn.vqc`` 下的变分线路接口,实现了论文 `Generalization in quantum machine learning from few training data <https://www.nature.com/articles/s41467-022-32550-3>`_ 中的用于小样本的量子卷积神经网络模型。用于探讨量子机器学习模型中的泛化功能。

为了在量子电路中构建卷积层和池化层,我们将遵循论文中提出的 QCNN 结构。前一层将提取局部相关性,而后者允许降低特征向量的维度。在量子电路中,卷积层由沿着整个图像扫描的内核组成,是一个与相邻量子位相关的两个量子位酉。
至于池化层,我们将使用取决于相邻量子位测量的条件单量子位酉。最后,我们使用一个密集层,使用全对全单一门来纠缠最终状态的所有量子位,如下图所示:

.. image:: ./images/qcnn_structrue.png
   :width: 500 px
   :align: center

|

参考这种量子卷积层的设计方式,我们基于IsingXX、IsingYY、IsingZZ三个量子逻辑门对量子线路进行了构建,如下图所示:

.. image:: ./images/Qcnn_circuit.png
   :width: 600 px
   :align: center

|

其中输入数据为维度8*8的手写数字数据集,通过数据编码层,经过第一层卷积,由IsingXX、IsingYY、IsingZZ、U3构成,,随后经过一层池化层,在0、2、5位量子比特上再经过一层卷积和一层池化,最后再经过一层Random Unitary,其中由15个随机酉矩阵构成,对应经典的Dense Layer,测量结果为对手写数据为0和1的预测概率,具体代码实现如下:

以下代码运行需要额外安装 `pandas`, `sklearn`, `seaborn`。
考虑到耗时情况下面相关运行配置常数设置较小，用户可自行设置较大值。

.. code-block::

    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn import datasets
    import seaborn as sns

    from pyvqnet.qnn.vqc import isingxx,isingyy,isingzz,u3,cnot,VQC_AmplitudeEmbedding,rxx,ryy,rzz,rzx
    from pyvqnet.qnn.vqc import QMachine
    from pyvqnet.qnn.vqc.common import probs
    from pyvqnet.nn import Module, Parameter
    from pyvqnet.tensor import tensor
    from pyvqnet.tensor import QTensor
    from pyvqnet.dtype import *
    from pyvqnet.optim import Adam

    sns.set()

    seed = 0
    rng = np.random.default_rng(seed=seed)
    n_reps = 10
    n_test = 10
    n_epochs = 10

    def convolutional_layer(qm, weights, wires, skip_first_layer=True):

        n_wires = len(wires)
        assert n_wires >= 3, "this circuit is too small!"
        for p in [0, 1]:
            for indx, w in enumerate(wires):
                if indx % 2 == p and indx < n_wires - 1:
                    if indx % 2 == 0 and not skip_first_layer:

                        u3(q_machine=qm, wires=w, params=weights[:3])
                        u3(q_machine=qm, wires=wires[indx + 1], params=weights[3:6])

                    isingxx(q_machine=qm,  wires=[w, wires[indx + 1]], params=weights[6])
                    isingyy(q_machine=qm,  wires=[w, wires[indx + 1]], params=weights[7])
                    isingzz(q_machine=qm,  wires=[w, wires[indx + 1]], params=weights[8])
                    u3(q_machine=qm, wires=w, params=weights[9:12])
                    u3(q_machine=qm, wires=wires[indx + 1], params=weights[12:])

        return qm

    def pooling_layer(qm, weights, wires):
        """Adds a pooling layer to a circuit."""
        n_wires = len(wires)
        assert len(wires) >= 2, "this circuit is too small!"
        for indx, w in enumerate(wires):
            if indx % 2 == 1 and indx < n_wires:
                cnot(q_machine=qm, wires=[w, wires[indx - 1]])
                u3(q_machine=qm, params=weights, wires=wires[indx - 1])

    def conv_and_pooling(qm, kernel_weights, n_wires, skip_first_layer=True):
        """Apply both the convolutional and pooling layer."""

        convolutional_layer(qm, kernel_weights[:15], n_wires, skip_first_layer=skip_first_layer)
        pooling_layer(qm, kernel_weights[15:], n_wires)
        return qm

    def dense_layer(qm, weights, wires):
        """Apply an arbitrary unitary gate to a specified set of wires."""
        
        rzz(q_machine=qm,params=weights[0], wires=wires)
        rxx(q_machine=qm,params=weights[1], wires=wires)
        ryy(q_machine=qm,params=weights[2], wires=wires)
        rzx(q_machine=qm,params=weights[3], wires=wires)
        rxx(q_machine=qm,params=weights[5], wires=wires)
        rzx(q_machine=qm,params=weights[6], wires=wires)
        rzz(q_machine=qm,params=weights[7], wires=wires)
        ryy(q_machine=qm,params=weights[8], wires=wires)
        rzz(q_machine=qm,params=weights[9], wires=wires)
        rxx(q_machine=qm,params=weights[10], wires=wires)
        rzx(q_machine=qm,params=weights[11], wires=wires)
        rzx(q_machine=qm,params=weights[12], wires=wires)
        rzz(q_machine=qm,params=weights[13], wires=wires)
        ryy(q_machine=qm,params=weights[14], wires=wires)
        return qm


    num_wires = 6

    def conv_net(qm, weights, last_layer_weights, features):

        layers = weights.shape[1]
        wires = list(range(num_wires))

        VQC_AmplitudeEmbedding(input_feature = features, q_machine=qm)

        # adds convolutional and pooling layers
        for j in range(layers):
            conv_and_pooling(qm, weights[:, j], wires, skip_first_layer=(not j == 0))
            wires = wires[::2]

        assert last_layer_weights.size == 4 ** (len(wires)) - 1, (
            "The size of the last layer weights vector is incorrect!"
            f" \n Expected {4 ** (len(wires)) - 1}, Given {last_layer_weights.size}"
        )
        dense_layer(qm, last_layer_weights, wires)

        return probs(q_state=qm.states, num_wires=qm.num_wires, wires=[0])


    def load_digits_data(num_train, num_test, rng):
        """Return training and testing data of digits dataset."""
        digits = datasets.load_digits()
        features, labels = digits.data, digits.target

        # only use first two classes
        features = features[np.where((labels == 0) | (labels == 1))]
        labels = labels[np.where((labels == 0) | (labels == 1))]

        # normalize data
        features = features / np.linalg.norm(features, axis=1).reshape((-1, 1))

        # subsample train and test split
        train_indices = rng.choice(len(labels), num_train, replace=False)
        test_indices = rng.choice(
            np.setdiff1d(range(len(labels)), train_indices), num_test, replace=False
        )

        x_train, y_train = features[train_indices], labels[train_indices]
        x_test, y_test = features[test_indices], labels[test_indices]

        return x_train, y_train,x_test, y_test


    class Qcnn_ising(Module):

        def __init__(self):
            super(Qcnn_ising, self).__init__()
            self.conv = conv_net
            self.qm = QMachine(num_wires,dtype=kcomplex128)
            self.weights = Parameter((18, 2), dtype=kfloat64)
            self.weights_last = Parameter((4 ** 2 -1,1), dtype=kfloat64)

        def forward(self, input):
            self.qm.reset_states(input.shape[0])
            return self.conv(self.qm, self.weights, self.weights_last, input)


    from tqdm import tqdm


    def train_qcnn(n_train, n_test, n_epochs):

        # load data
        x_train, y_train, x_test, y_test = load_digits_data(n_train, n_test, rng)

        # init weights and optimizer
        model = Qcnn_ising()

        opti = Adam(model.parameters(), lr=0.01)

        # data containers
        train_cost_epochs, test_cost_epochs, train_acc_epochs, test_acc_epochs = [], [], [], []

        for step in range(n_epochs):
            model.train()
            opti.zero_grad()

            result = model(QTensor(x_train))

            train_cost = 1.0 - tensor.sums(result[tensor.arange(0, len(y_train)), y_train]) / len(y_train)

            train_cost.backward()
            opti.step()

            train_cost_epochs.append(train_cost.to_numpy())
            # compute accuracy on training data

            train_acc = tensor.sums(result[tensor.arange(0, len(y_train)), y_train] > 0.5) / result.shape[0]

            train_acc_epochs.append(train_acc.to_numpy())

            # compute accuracy and cost on testing data
            test_out = model(QTensor(x_test))
            test_acc = tensor.sums(test_out[tensor.arange(0, len(y_test)), y_test] > 0.5) / test_out.shape[0]
            test_acc_epochs.append(test_acc.to_numpy())
            test_cost = 1.0 - tensor.sums(test_out[tensor.arange(0, len(y_test)), y_test]) / len(y_test)
            test_cost_epochs.append(test_cost.to_numpy())



        return dict(
            n_train=[n_train] * n_epochs,
            step=np.arange(1, n_epochs + 1, dtype=int),
            train_cost=train_cost_epochs,
            train_acc=train_acc_epochs,
            test_cost=test_cost_epochs,
            test_acc=test_acc_epochs,
        )



    def run_iterations(n_train):
        results_df = pd.DataFrame(
            columns=["train_acc", "train_cost", "test_acc", "test_cost", "step", "n_train"]
        )

        for _ in tqdm(range(n_reps)):
            results = train_qcnn(n_train=n_train, n_test=n_test, n_epochs=n_epochs)

            results_df = pd.concat(
                [results_df, pd.DataFrame.from_dict(results)], axis=0, ignore_index=True
            )

        return results_df

    # run training for multiple sizes
    train_sizes = [2, 5, 10, 20, 40, 80]
    results_df = run_iterations(n_train=2)


    for n_train in train_sizes[1:]:
        results_df = pd.concat([results_df, run_iterations(n_train=n_train)])

    save = 0 # 保存数据
    draw = 0 # 绘图

    if save:
        results_df.to_csv('test_qcnn.csv', index=False)
    import pickle

    if draw:
        # aggregate dataframe
        results_df = pd.read_csv('test_qcnn.csv')
        df_agg = results_df.groupby(["n_train", "step"]).agg(["mean", "std"])
        df_agg = df_agg.reset_index()

        sns.set_style('whitegrid')
        colors = sns.color_palette()
        fig, axes = plt.subplots(ncols=3, figsize=(16.5, 5))

        generalization_errors = []

        # plot losses and accuracies
        for i, n_train in enumerate(train_sizes):
            df = df_agg[df_agg.n_train == n_train]

            dfs = [df.train_cost["mean"], df.test_cost["mean"], df.train_acc["mean"], df.test_acc["mean"]]
            lines = ["o-", "x--", "o-", "x--"]
            labels = [fr"$N={n_train}$", None, fr"$N={n_train}$", None]
            axs = [0, 0, 2, 2]

            for k in range(4):
                ax = axes[axs[k]]
                ax.plot(df.step, dfs[k], lines[k], label=labels[k], markevery=10, color=colors[i], alpha=0.8)

            # plot final loss difference
            dif = df[df.step == 100].test_cost["mean"] - df[df.step == 100].train_cost["mean"]
            generalization_errors.append(dif)

        # format loss plot
        ax = axes[0]
        ax.set_title('Train and Test Losses', fontsize=14)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')

        # format generalization error plot
        ax = axes[1]
        ax.plot(train_sizes, generalization_errors, "o-", label=r"$gen(\alpha)$")
        ax.set_xscale('log')
        ax.set_xticks(train_sizes)
        ax.set_xticklabels(train_sizes)
        ax.set_title(r'Generalization Error $gen(\alpha) = R(\alpha) - \hat{R}_N(\alpha)$', fontsize=14)
        ax.set_xlabel('Training Set Size')

        # format loss plot
        ax = axes[2]
        ax.set_title('Train and Test Accuracies', fontsize=14)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.set_ylim(0.5, 1.05)

        legend_elements = [
                                mpl.lines.Line2D([0], [0], label=f'N={n}', color=colors[i]) for i, n in enumerate(train_sizes)
                            ] + [
                                mpl.lines.Line2D([0], [0], marker='o', ls='-', label='Train', color='Black'),
                                mpl.lines.Line2D([0], [0], marker='x', ls='--', label='Test', color='Black')
                            ]

        axes[0].legend(handles=legend_elements, ncol=3)
        axes[2].legend(handles=legend_elements, ncol=3)

        axes[1].set_yscale('log', base=2)
        plt.show()



使用 `n_reps = 100, n_test = 100, n_epochs = 100` 配置运行后的实验结果如下图所示:

.. image:: ./images/result_qcnn_small.png
   :width: 1000 px
   :align: center

|


混合量子经典神经网络的HQCNN示例
==========================================

使用 ``pyvqnet.qnn.vqc`` 实现了HQCNN示例,使用量子经典混合网络进行Mnist数据集上图像分类。量子部分,这里定义了一个1量子比特的简单量子线路,该线路将经典神经网络层的输出作为输入,通过 ``H``, ``RY`` 逻辑门进行量子数据编码,并计算z方向的哈密顿期望值作为输出。

.. image:: ./images/hqcnn_quantum_cir.png
   :width: 600 px
   :align: center

|

由于量子线路可以和经典神经网络一起进行自动微分的计算,因此我们可以使用VQNet的2维卷积层 ``Conv2D`` ,池化层 ``MaxPool2D`` ,全连接层 ``Linear`` 以及刚才构建的量子线路构建模型。
通过以下代码中继承于VQNet自动微分模块 ``Module`` 的 Net 以及 Hybrid 类的定义,以及模型前传函数 ``forward()`` 中对数据前向计算的定义,我们构建了一个可以自动微分的模型
将本例中MNIST的数据进行卷积,降维,量子编码,测量,获取分类任务所需的最终特征。


以下首先为神经网络相关代码:

.. code-block::

    import sys
    sys.path.insert(0,"../")
    import time
    import os
    import struct
    import gzip
    from pyvqnet.nn import Module
    from pyvqnet.nn import Linear
    from pyvqnet.nn import Conv2D

    from pyvqnet.nn.native import activation as F
    from pyvqnet.nn import MaxPool2D
    from pyvqnet.nn import CategoricalCrossEntropy
    from pyvqnet.optim.adam import Adam
    from pyvqnet.data.data import data_generator
    from pyvqnet.tensor import tensor


    from pyvqnet.qnn.vqc import QMachine,QModule,hadamard,ry,MeasureAll
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib
    try:
        matplotlib.use("TkAgg")
    except:  
        print("Can not use matplot TkAgg")
        pass

    try:
        import urllib.request
    except ImportError:
        raise ImportError("You should use Python 3.x")

    class Hybird(QModule):


        def __init__(self):
            #this super(Hybird, self).__init__() is need
            super(Hybird, self).__init__()
            self.measure = MeasureAll(obs={"Z0":1})
            #use only one qubit to create a qmachine
            self.qm = QMachine(1)
        def forward(self,x):
            #this reset_states must be done to get real batch size.
            self.qm.reset_states(x.shape[0])
            hadamard(self.qm,[0])
            ry(self.qm,[0],x)
            return self.measure(q_machine=self.qm)
    class Net(Module):
        """
        Hybird Quantum Classci Neural Network Module
        """
        def __init__(self):
            super(Net, self).__init__()
            self.conv1 = Conv2D(input_channels=1,
                                output_channels=6,
                                kernel_size=(5, 5),
                                stride=(1, 1),
                                padding="valid")
            self.maxpool1 = MaxPool2D([2, 2], [2, 2], padding="valid")
            self.conv2 = Conv2D(input_channels=6,
                                output_channels=16,
                                kernel_size=(5, 5),
                                stride=(1, 1),
                                padding="valid")
            self.maxpool2 = MaxPool2D([2, 2], [2, 2], padding="valid")

            self.fc1 = Linear(input_channels=256, output_channels=64)
            self.fc2 = Linear(input_channels=64, output_channels=1)

            self.hybird = Hybird()

            self.fc3 = Linear(input_channels=1, output_channels=2)

        def forward(self, x):

            start_time_forward = time.time()
            x = F.ReLu()(self.conv1(x))
            x = self.maxpool1(x)
            x = F.ReLu()(self.conv2(x))
            x = self.maxpool2(x)
            x = tensor.flatten(x, 1)
            x = F.ReLu()(self.fc1(x))
            x = self.fc2(x)
            x = self.hybird(x)
            x = self.fc3(x)

            return x


以下为数据载入,训练代码等:

.. code-block::


    import os
    import numpy as np

    url_base = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
    key_file = {
        "train_img": "train-images-idx3-ubyte.gz",
        "train_label": "train-labels-idx1-ubyte.gz",
        "test_img": "t10k-images-idx3-ubyte.gz",
        "test_label": "t10k-labels-idx1-ubyte.gz"
    }


    def _download(dataset_dir, file_name):
        """
        Download mnist data if needed.
        """
        file_path = dataset_dir + "/" + file_name

        if os.path.exists(file_path):
            with gzip.GzipFile(file_path) as file:
                file_path_ungz = file_path[:-3].replace("\\", "/")
                if not os.path.exists(file_path_ungz):
                    open(file_path_ungz, "wb").write(file.read())
            return

        print("Downloading " + file_name + " ... ")
        urllib.request.urlretrieve(url_base + file_name, file_path)
        if os.path.exists(file_path):
            with gzip.GzipFile(file_path) as file:
                file_path_ungz = file_path[:-3].replace("\\", "/")
                file_path_ungz = file_path_ungz.replace("-idx", ".idx")
                if not os.path.exists(file_path_ungz):
                    open(file_path_ungz, "wb").write(file.read())
        print("Done")


    def download_mnist(dataset_dir):
        for v in key_file.values():
            _download(dataset_dir, v)


    def load_mnist(dataset="training_data", digits=np.arange(2), path="./examples"):
        """
        load mnist data
        """
        from array import array as pyarray
        download_mnist(path)
        if dataset == "training_data":
            fname_image = os.path.join(path, "train-images.idx3-ubyte").replace(
                "\\", "/")
            fname_label = os.path.join(path, "train-labels.idx1-ubyte").replace(
                "\\", "/")
        elif dataset == "testing_data":
            fname_image = os.path.join(path, "t10k-images.idx3-ubyte").replace(
                "\\", "/")
            fname_label = os.path.join(path, "t10k-labels.idx1-ubyte").replace(
                "\\", "/")
        else:
            raise ValueError("dataset must be 'training_data' or 'testing_data'")

        flbl = open(fname_label, "rb")
        _, size = struct.unpack(">II", flbl.read(8))
        lbl = pyarray("b", flbl.read())
        flbl.close()

        fimg = open(fname_image, "rb")
        _, size, rows, cols = struct.unpack(">IIII", fimg.read(16))
        img = pyarray("B", fimg.read())
        fimg.close()

        ind = [k for k in range(size) if lbl[k] in digits]
        num = len(ind)
        images = np.zeros((num, rows, cols))
        labels = np.zeros((num, 1), dtype=int)
        for i in range(len(ind)):
            images[i] = np.array(img[ind[i] * rows * cols:(ind[i] + 1) * rows *
                                    cols]).reshape((rows, cols))
            labels[i] = lbl[ind[i]]

        return images, labels


    def data_select(train_num, test_num):
        """
        Select data from mnist dataset.
        """
        x_train, y_train = load_mnist("training_data")  # 下载训练数据
        x_test, y_test = load_mnist("testing_data")
        idx_train = np.append(
            np.where(y_train == 0)[0][:train_num],
            np.where(y_train == 1)[0][:train_num])

        x_train = x_train[idx_train]
        y_train = y_train[idx_train]
        x_train = x_train / 255
        y_train = np.eye(2)[y_train].reshape(-1, 2)

        # Test Leaving only labels 0 and 1
        idx_test = np.append(
            np.where(y_test == 0)[0][:test_num],
            np.where(y_test == 1)[0][:test_num])

        x_test = x_test[idx_test]
        y_test = y_test[idx_test]
        x_test = x_test / 255
        y_test = np.eye(2)[y_test].reshape(-1, 2)
        return x_train, y_train, x_test, y_test


    def run():
        """
        Run mnist train function
        """
        x_train, y_train, x_test, y_test = data_select(100, 50)

        model = Net()
        optimizer = Adam(model.parameters(), lr=0.005)
        loss_func = CategoricalCrossEntropy()

        epochs = 10
        train_loss_list = []
        val_loss_list = []
        train_acc_list = []
        val_acc_list = []
        model.train()

        for epoch in range(1, epochs):
            total_loss = []
            model.train()
            batch_size = 3
            correct = 0
            n_train = 0
            for x, y in data_generator(x_train,
                                    y_train,
                                    batch_size=batch_size,
                                    shuffle=True):

                x = x.reshape(-1, 1, 28, 28)

                optimizer.zero_grad()
                output = model(x)
                loss = loss_func(y, output)
                loss_np = np.array(loss.data)

                np_output = np.array(output.data, copy=False)
                mask = (np_output.argmax(1) == y.argmax(1))
                correct += np.sum(np.array(mask))
                n_train += batch_size

                loss.backward()
                optimizer._step()

                total_loss.append(loss_np)

            train_loss_list.append(np.sum(total_loss) / len(total_loss))
            train_acc_list.append(np.sum(correct) / n_train)
            print("{:.0f} loss is : {:.10f}".format(epoch, train_loss_list[-1]))

            model.eval()
            correct = 0
            n_eval = 0

            for x, y in data_generator(x_test, y_test, batch_size=1, shuffle=True):
                x = x.reshape(-1, 1, 28, 28)
                output = model(x)
                loss = loss_func(y, output)
                loss_np = np.array(loss.data)
                np_output = np.array(output.data, copy=False)
                mask = (np_output.argmax(1) == y.argmax(1))
                correct += np.sum(np.array(mask))
                n_eval += 1

                total_loss.append(loss_np)
            print(f"Eval Accuracy: {correct / n_eval}")
            val_loss_list.append(np.sum(total_loss) / len(total_loss))
            val_acc_list.append(np.sum(correct) / n_eval)

    if __name__ == "__main__":
        run()

    """
    1 loss is : 0.6849292357
    Eval Accuracy: 0.5
    2 loss is : 0.4714432901
    Eval Accuracy: 1.0
    3 loss is : 0.2898814073
    Eval Accuracy: 1.0
    4 loss is : 0.1938255936
    Eval Accuracy: 1.0
    5 loss is : 0.1351640474
    Eval Accuracy: 1.0
    6 loss is : 0.0998594583
    Eval Accuracy: 1.0
    7 loss is : 0.0778947517
    Eval Accuracy: 1.0
    8 loss is : 0.0627411657
    Eval Accuracy: 1.0
    9 loss is : 0.0519049061
    Eval Accuracy: 1.0
    """



量子重载入算法示例
==========================================

以下使用 ``pyvqnet.qnn.vqc`` 下的接口构建quantum data re-uploading算法示例。
在神经网络中,每一个神经元都接受来自上层所有神经元的信息(图a)。与之相对的,单比特量子分类器接受上一个的信息处理单元和输入(图b)。
通俗地来说,对于传统的量子线路来说,当数据上传完成,可以直接通过若干幺正变换 :math:`U(\theta_1,\theta_2,\theta_3)` 直接得到结果。
但是在量子数据重上传(Quantum Data Re-upLoading,QDRL)任务中,数据在幺正变换之前需要进行重新上传操作。

                                            .. centered:: QDRL与经典神经网络原理图对比

.. image:: ./images/qdrl.png
   :width: 600 px
   :align: center

|

导入库以及定义量子神经网络模型:

.. code-block::


    import sys
    sys.path.insert(0, "../")
    import numpy as np
    from pyvqnet.nn import Linear
    from pyvqnet.qnn.vqc import QMachine,QModule,rz,ry,Probability
    from pyvqnet.nn import Parameter
    from pyvqnet.optim import sgd
    from pyvqnet.nn import CategoricalCrossEntropy
    from pyvqnet.tensor.tensor import QTensor
    from pyvqnet.nn import Module
    import matplotlib.pyplot as plt
    import matplotlib
    from pyvqnet.data import data_generator as get_minibatch_data
    try:
        matplotlib.use("TkAgg")
    except:  
        print("Can not use matplot TkAgg")
        pass

    np.random.seed(42)



    class vmodel(QModule):
        def __init__(self,nq):
    
            super(vmodel,self).__init__()
            self.qm = QMachine(1)
            self.nq = nq
            self.w = Parameter((9,))
            self.ma = Probability(wires=range(nq))


        def forward(self,x):
            self.qm.reset_states(x.shape[0])
            qm = self.qm
            w = self.w

            rz(qm,0, x[:,[0]])
            ry(qm,0, x[:,[1]])
            rz(qm,0, x[:,[2]])

            rz(qm,0, w[0])
            ry(qm,0, w[1])
            rz(qm,0, w[2])

            rz(qm,0, x[:,[0]])
            ry(qm,0, x[:,[1]])
            rz(qm,0, x[:,[2]])

            rz(qm,0, w[3])
            ry(qm,0, w[4])
            rz(qm,0, w[5])

            rz(qm,0, x[:,[0]])
            ry(qm,0, x[:,[1]])
            rz(qm,0, x[:,[2]])

            rz(qm,0, w[6])
            ry(qm,0, w[7])
            rz(qm,0, w[8])
            return self.ma(qm)


    class Model(Module):
        def __init__(self):

            super(Model, self).__init__()
            self.pqc = vmodel(1)
            self.fc2 = Linear(2, 2)

        def forward(self, x):
            x = self.pqc(x)
            return x



定义数据载入,模型训练的相关代码:

.. code-block::

    def circle(samples: int, reps=np.sqrt(1 / 2)):
        data_x, data_y = [], []
        for _ in range(samples):
            x = np.random.rand(2)
            y = [0, 1]
            if np.linalg.norm(x) < reps:
                y = [1, 0]
            data_x.append(x)
            data_y.append(y)
        return np.array(data_x), np.array(data_y)


    def plot_data(x, y, fig=None, ax=None):

        if fig is None:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        reds = y == 0
        blues = y == 1
        ax.scatter(x[reds, 0], x[reds, 1], c="red", s=20, edgecolor="k")
        ax.scatter(x[blues, 0], x[blues, 1], c="blue", s=20, edgecolor="k")
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")


    def get_score(pred, label):
        pred, label = np.array(pred.data), np.array(label.data)
        score = np.sum(np.argmax(pred, axis=1) == np.argmax(label, 1))
        return score


    model = Model()
    optimizer = sgd.SGD(model.parameters(), lr=1)


    def train():
        """
        Main function for train qdrl model
        """
        batch_size = 5
        model.train()
        x_train, y_train = circle(500)
        x_train = np.hstack((x_train, np.ones((x_train.shape[0], 1))))  # 500*3

        epoch = 10
        print("start training...........")
        for i in range(epoch):
            accuracy = 0
            count = 0
            loss = 0
            for data, label in get_minibatch_data(x_train, y_train, batch_size):
                optimizer.zero_grad()

                data, label = QTensor(data), QTensor(label)

                output = model(data)

                loss_fun = CategoricalCrossEntropy()
                losss = loss_fun(label, output)

                losss.backward()

                optimizer._step()
                accuracy += get_score(output, label)

                loss += losss.item()
                count += batch_size

            print(f"epoch:{i}, train_accuracy_for_each_batch:{accuracy/count}")
            print(f"epoch:{i}, train_loss_for_each_batch:{loss/count}")


    def test():
        batch_size = 5
        model.eval()
        print("start eval...................")
        x_test, y_test = circle(500)
        test_accuracy = 0
        count = 0
        x_test = np.hstack((x_test, np.ones((x_test.shape[0], 1))))

        for test_data, test_label in get_minibatch_data(x_test, y_test,
                                                        batch_size):

            test_data, test_label = QTensor(test_data), QTensor(test_label)
            output = model(test_data)
            test_accuracy += get_score(output, test_label)
            count += batch_size
        print(f"test_accuracy:{test_accuracy/count}")


    if __name__ == "__main__":
        train()
        test()

    """
    start training...........
    epoch:0, train_accuracy_for_each_batch:0.828
    epoch:0, train_loss_for_each_batch:0.10570884662866592
    epoch:1, train_accuracy_for_each_batch:0.866
    epoch:1, train_loss_for_each_batch:0.09770179575681687
    epoch:2, train_accuracy_for_each_batch:0.878
    epoch:2, train_loss_for_each_batch:0.09732778465747834
    epoch:3, train_accuracy_for_each_batch:0.86
    epoch:3, train_loss_for_each_batch:0.09763735890388489
    epoch:4, train_accuracy_for_each_batch:0.864
    epoch:4, train_loss_for_each_batch:0.09772944855690002
    epoch:5, train_accuracy_for_each_batch:0.848
    epoch:5, train_loss_for_each_batch:0.098575089097023
    epoch:6, train_accuracy_for_each_batch:0.878
    epoch:6, train_loss_for_each_batch:0.09734477716684341
    epoch:7, train_accuracy_for_each_batch:0.878
    epoch:7, train_loss_for_each_batch:0.09644640237092972
    epoch:8, train_accuracy_for_each_batch:0.864
    epoch:8, train_loss_for_each_batch:0.09722568172216416
    epoch:9, train_accuracy_for_each_batch:0.862
    epoch:9, train_loss_for_each_batch:0.09842782151699066
    start eval...................
    test_accuracy:0.934
    """




量子经典迁移学习的示例
=============================


可以将称为迁移学习的机器学习方法应用于基于混合经典量子网络的图像分类器。基于VQNet的 ``pyvqnet.qnn.vqc`` 接口,我们实现以下代码示例。
迁移学习是一种成熟的人工神经网络训练技术,它基于一般直觉,即如果预训练的网络擅长解决给定的问题,那么,只需一些额外的训练,它也可以用来解决一个不同但相关的问题。
下面首先使用经典神经网络CNN训练一个分类模型,然后将部分层参数冻结,加入一个变分量子线路构成量子经典混合神经网络进行迁移学习模型训练。

.. code-block::

    import os
    import os.path
    import gzip
    import struct
    import numpy as np
    import sys
    sys.path.insert(0,"../")
    from pyvqnet.nn import Module
    from pyvqnet.nn import Linear
    from pyvqnet.nn import Conv2D
    from pyvqnet.utils.storage import load_parameters, save_parameters
    from pyvqnet.nn.native import activation as F
    from pyvqnet.nn import MaxPool2D

    from pyvqnet.nn import SoftmaxCrossEntropy
    from pyvqnet.optim.sgd import SGD
    from pyvqnet.optim.adam import Adam
    from pyvqnet.data.data import data_generator
    from pyvqnet.tensor import tensor
    from pyvqnet.tensor.tensor import QTensor
    from pyvqnet.qnn.vqc import hadamard,QMachine,QModule,ry,cnot,MeasureAll
    from pyvqnet.nn import Parameter

    import matplotlib.pyplot as plt
    import matplotlib
    try:
        matplotlib.use("TkAgg")
    except:  
        print("Can not use matplot TkAgg")
        pass

    try:
        import urllib.request
    except ImportError:
        raise ImportError("You should use Python 3.x")

    train_size = 50
    eval_size = 2
    EPOCHES = 3
    n_qubits = 4  # Number of qubits
    q_depth = 6  # Depth of the quantum circuit (number of variational layers)




    def q_h_vqc(qm, qubits):
        nq = len(qubits)
        for idx in range(nq):
            hadamard(qm,qubits[idx])# to get shape of (batch,1) for ry



    def q_ry_embed_vqc(qm,param,qubits):
        nq = len(qubits)
        for idx in range(nq):
            ry(qm,idx,param[:,[idx]])

    def q_ry_param_vqc(qm,param,qubits):
        nq = len(qubits)
        for idx in range(nq):
            ry(qm,idx,param[idx])

    def q_entangling_vqc(qm,qubits):
        nqubits = len(qubits)
        for i in range(0, nqubits - 1,2):  # Loop over even indices: i=0,2,...N-2
            cnot(qm,[qubits[i], qubits[i + 1]])
        for i in range(1, nqubits - 1,
                        2):  # Loop over odd indices:  i=1,3,...N-3
            cnot(qm,[qubits[i], qubits[i + 1]])


    def vqc_quantum_net(qm,q_input_features, q_weights_flat, qubits):
        q_weights = q_weights_flat.reshape([q_depth, n_qubits])
        q_h_vqc(qm,qubits)
        q_ry_embed_vqc(qm,q_input_features,qubits)
        for k in range(q_depth):
            q_entangling_vqc(qm,qubits)
            q_ry_param_vqc(qm, q_weights[k],qubits)


    class QNet(QModule):
        def __init__(self,nq):
            super(QNet,self).__init__()
            self.qm = QMachine(nq)
            self.nq =nq
            self.w = Parameter((q_depth * n_qubits,))
            pauli_str_list =[]
            for position in range(nq):
                pauli_str = {"Z" + str(position): 1.0}
                pauli_str_list.append(pauli_str)
            self.ma = MeasureAll(obs=pauli_str_list)

        def forward(self,x):
            self.qm.reset_states(x.shape[0])#you have to expand states to input batchsize!
            vqc_quantum_net(self.qm, x, self.w, range(self.nq))
            return self.ma(self.qm)


数据载入:

.. code-block::

    import os
    import numpy as np

    url_base = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
    key_file = {
        "train_img": "train-images-idx3-ubyte.gz",
        "train_label": "train-labels-idx1-ubyte.gz",
        "test_img": "t10k-images-idx3-ubyte.gz",
        "test_label": "t10k-labels-idx1-ubyte.gz"
    }


    def _download(dataset_dir, file_name):
        """
        Download dataset
        """
        file_path = dataset_dir + "/" + file_name

        if os.path.exists(file_path):
            with gzip.GzipFile(file_path) as file:
                file_path_ungz = file_path[:-3].replace("\\", "/")
                if not os.path.exists(file_path_ungz):
                    open(file_path_ungz, "wb").write(file.read())
            return

        print("Downloading " + file_name + " ... ")
        urllib.request.urlretrieve(url_base + file_name, file_path)
        if os.path.exists(file_path):
            with gzip.GzipFile(file_path) as file:
                file_path_ungz = file_path[:-3].replace("\\", "/")
                file_path_ungz = file_path_ungz.replace("-idx", ".idx")
                if not os.path.exists(file_path_ungz):
                    open(file_path_ungz, "wb").write(file.read())
        print("Done")


    def download_mnist(dataset_dir):
        for v in key_file.values():
            _download(dataset_dir, v)

    if not os.path.exists("./result"):
        os.makedirs("./result")
    else:
        pass


    def load_mnist(dataset="training_data",
                digits=np.arange(2),
                path="examples"):
        """
        Load mnist data
        """
        from array import array as pyarray
        download_mnist(path)
        if dataset == "training_data":
            fname_image = os.path.join(path, "train-images.idx3-ubyte").replace(
                "\\", "/")
            fname_label = os.path.join(path, "train-labels.idx1-ubyte").replace(
                "\\", "/")
        elif dataset == "testing_data":
            fname_image = os.path.join(path, "t10k-images.idx3-ubyte").replace(
                "\\", "/")
            fname_label = os.path.join(path, "t10k-labels.idx1-ubyte").replace(
                "\\", "/")
        else:
            raise ValueError("dataset must be 'training_data' or 'testing_data'")

        flbl = open(fname_label, "rb")
        _, size = struct.unpack(">II", flbl.read(8))
        lbl = pyarray("b", flbl.read())
        flbl.close()

        fimg = open(fname_image, "rb")
        _, size, rows, cols = struct.unpack(">IIII", fimg.read(16))
        img = pyarray("B", fimg.read())
        fimg.close()

        ind = [k for k in range(size) if lbl[k] in digits]
        num = len(ind)
        images = np.zeros((num, rows, cols))
        labels = np.zeros((num, 1), dtype=int)
        for i in range(len(ind)):
            images[i] = np.array(img[ind[i] * rows * cols:(ind[i] + 1) * rows *
                                    cols]).reshape((rows, cols))
            labels[i] = lbl[ind[i]]

        return images, labels


经典神经网络训练,使用 ``SGD`` 对全部神经网络参数进行训练30个批次,:

.. code-block::

    class CNN(Module):
        """
        Classical CNN
        """
        def __init__(self):
            super(CNN, self).__init__()

            self.conv1 = Conv2D(input_channels=1,
                                output_channels=16,
                                kernel_size=(3, 3),
                                stride=(1, 1),
                                padding="valid")
            self.relu1 = F.ReLu()

            self.conv2 = Conv2D(input_channels=16,
                                output_channels=32,
                                kernel_size=(3, 3),
                                stride=(1, 1),
                                padding="valid")
            self.relu2 = F.ReLu()
            self.maxpool2 = MaxPool2D([2, 2], [2, 2], padding="valid")

            self.conv3 = Conv2D(input_channels=32,
                                output_channels=64,
                                kernel_size=(3, 3),
                                stride=(1, 1),
                                padding="valid")
            self.relu3 = F.ReLu()

            self.conv4 = Conv2D(input_channels=64,
                                output_channels=128,
                                kernel_size=(3, 3),
                                stride=(1, 1),
                                padding="valid")

            self.relu4 = F.ReLu()
            self.maxpool4 = MaxPool2D([2, 2], [2, 2], padding="valid")

            self.fc1 = Linear(input_channels=128 * 4 * 4, output_channels=1024)
            self.fc2 = Linear(input_channels=1024, output_channels=128)
            self.fc3 = Linear(input_channels=128, output_channels=10)

        def forward(self, x):

            x = self.relu1(self.conv1(x))

            x = self.maxpool2(self.relu2(self.conv2(x)))

            x = self.relu3(self.conv3(x))

            x = self.maxpool4(self.relu4(self.conv4(x)))

            x = tensor.flatten(x, 1)
            x = F.ReLu()(self.fc1(x))

            x = F.ReLu()(self.fc2(x))

            x = self.fc3(x)

            return x


    def classcal_cnn_model_training():
        """
        load train data
        """

        x_train, y_train = load_mnist("training_data", digits=np.arange(10))
        x_test, y_test = load_mnist("testing_data", digits=np.arange(10))

        x_train = x_train[:train_size]
        y_train = y_train[:train_size]
        x_test = x_test[:eval_size]
        y_test = y_test[:eval_size]

        x_train = x_train / 255
        x_test = x_test / 255
        y_train = np.eye(10)[y_train].reshape(-1, 10)
        y_test = np.eye(10)[y_test].reshape(-1, 10)

        model = CNN()

        optimizer = SGD(model.parameters(), lr=0.01)
        loss_func = SoftmaxCrossEntropy()

        epochs = EPOCHES
        loss_list = []
        model.train()

        save_flag = True
        temp_loss = 0
        for epoch in range(1, epochs):
            total_loss = []
            for x, y in data_generator(x_train,
                                    y_train,
                                    batch_size=4,
                                    shuffle=True):

                x = x.reshape(-1, 1, 28, 28)
                optimizer.zero_grad()
                # Forward pass
                output = model(x)
                # Calculating loss
                loss = loss_func(y, output)  # target output
                loss_np = np.array(loss.data)
                # Backward pass
                loss.backward()
                # Optimize the weights
                optimizer._step()
                total_loss.append(loss_np)

            loss_list.append(np.sum(total_loss) / len(total_loss))
            print("{:.0f} loss is : {:.10f}".format(epoch, loss_list[-1]))

            if save_flag:
                temp_loss = loss_list[-1]
                save_parameters(model.state_dict(), "./result/QCNN_TL_1.model")
                save_flag = False
            else:
                if temp_loss > loss_list[-1]:
                    temp_loss = loss_list[-1]
                    save_parameters(model.state_dict(), "./result/QCNN_TL_1.model")

        model.eval()
        correct = 0
        n_eval = 0

        for x, y in data_generator(x_test, y_test, batch_size=4, shuffle=True):
            x = x.reshape(-1, 1, 28, 28)
            output = model(x)
            loss = loss_func(y, output)
            np_output = np.array(output.data, copy=False)
            mask = (np_output.argmax(1) == y.argmax(1))
            correct += np.sum(np.array(mask))
            n_eval += 1
        print(f"Eval Accuracy: {correct / n_eval}")



量子迁移学习模型训练,将模型的 `fc3` 替换为 量子神经网络模块,使用 ``Adam`` 以0.005学习率微调:

.. code-block::


    import numpy as np

    def quantum_cnn_transferlearning():

        class Q_DressedQuantumNet(Module):

            def __init__(self):
                """
                Definition of the *dressed* layout.
                """

                super().__init__()
                self.pre_net = Linear(128, n_qubits)
                self.post_net = Linear(n_qubits, 10)
                self.qlayer = QNet(n_qubits)

            def forward(self, input_features):

                # obtain the input features for the quantum circuit
                # by reducing the feature dimension from 512 to 4
                pre_out = self.pre_net(input_features)
                q_in = tensor.tanh(pre_out) * np.pi / 2.0
                q_out_elem = self.qlayer(q_in)

                result = q_out_elem
                # return the two-dimensional prediction from the postprocessing layer
                return self.post_net(result)

        x_train, y_train = load_mnist("training_data",
                                    digits=np.arange(10))
        x_test, y_test = load_mnist("testing_data", digits=np.arange(10))
        x_train = x_train[:train_size]
        y_train = y_train[:train_size]
        x_test = x_test[:eval_size]
        y_test = y_test[:eval_size]

        x_train = x_train / 255
        x_test = x_test / 255
        y_train = np.eye(10)[y_train].reshape(-1, 10)
        y_test = np.eye(10)[y_test].reshape(-1, 10)

        model = CNN()
        model_param = load_parameters("./result/QCNN_TL_1.model")
        model.load_state_dict(model_param)

        loss_func = SoftmaxCrossEntropy()

        epochs = EPOCHES
        loss_list = []

        eval_losses = []

        model_hybrid = model


        for param in model_hybrid.parameters():
            param.requires_grad = False

        model_hybrid.fc3 = Q_DressedQuantumNet()

        optimizer_hybrid = Adam(model_hybrid.fc3.parameters(), lr=0.001)
        model_hybrid.train()

        save_flag = True
        temp_loss = 0
        for epoch in range(1, epochs):
            total_loss = []
            for x, y in data_generator(x_train,
                                    y_train,
                                    batch_size=4,
                                    shuffle=True):
                x = x.reshape(-1, 1, 28, 28)
                optimizer_hybrid.zero_grad()
                # Forward pass
                output = model_hybrid(x)

                loss = loss_func(y, output)  # target output
                loss_np = np.array(loss.data)
                # Backward pass
                loss.backward()
                # Optimize the weights
                optimizer_hybrid._step()
                total_loss.append(loss_np)

            loss_list.append(np.sum(total_loss) / len(total_loss))
            print("{:.0f} loss is : {:.10f}".format(epoch, loss_list[-1]))
            if save_flag:
                temp_loss = loss_list[-1]
                save_parameters(model_hybrid.fc3.state_dict(),
                                "./result/QCNN_TL_FC3.model")
                save_parameters(model_hybrid.state_dict(),
                                "./result/QCNN_TL_ALL.model")
                save_flag = False
            else:
                if temp_loss > loss_list[-1]:
                    temp_loss = loss_list[-1]
                    save_parameters(model_hybrid.fc3.state_dict(),
                                    "./result/QCNN_TL_FC3.model")
                    save_parameters(model_hybrid.state_dict(),
                                    "./result/QCNN_TL_ALL.model")

            correct = 0
            n_eval = 0
            loss_temp = []
            for x1, y1 in data_generator(x_test,
                                        y_test,
                                        batch_size=4,
                                        shuffle=True):
                x1 = x1.reshape(-1, 1, 28, 28)
                output = model_hybrid(x1)
                loss = loss_func(y1, output)
                np_loss = np.array(loss.data)
                np_output = np.array(output.data, copy=False)
                mask = (np_output.argmax(1) == y1.argmax(1))
                correct += np.sum(np.array(mask))
                n_eval += 1
                loss_temp.append(np_loss)
            eval_losses.append(np.sum(loss_temp) / n_eval)
            print("{:.0f} eval loss is : {:.10f}".format(epoch, eval_losses[-1]))


    if __name__ == "__main__":

        if not os.path.exists("./result/QCNN_TL_1.model"):
            classcal_cnn_model_training()

        #train quantum circuits.
        quantum_cnn_transferlearning()
    """
    CNN 1 loss is : 2.3365595341
    CNN 2 loss is : 2.3346040249
    CNN 3 loss is : 2.3327281475
    CNN 4 loss is : 2.3309340477
    CNN 5 loss is : 2.3292131424
    CNN 6 loss is : 2.3275604248
    CNN 7 loss is : 2.3259737492
    CNN 8 loss is : 2.3244516850
    CNN 9 loss is : 2.3229918480
    CNN Eval Accuracy: 0.56
    QCNN 1 loss is : 2.3138980865
    QCNN 1 eval loss is : 2.3130946350
    QCNN 2 loss is : 2.3082799911
    QCNN 2 eval loss is : 2.3063821411
    QCNN 3 loss is : 2.3051402569
    QCNN 3 eval loss is : 2.3004246521
    QCNN 4 loss is : 2.3029096127
    QCNN 4 eval loss is : 2.2958245850
    QCNN 5 loss is : 2.3011913300
    QCNN 5 eval loss is : 2.2928590393
    QCNN 6 loss is : 2.2995581627
    QCNN 6 eval loss is : 2.2891053772
    QCNN 7 loss is : 2.2987136841
    QCNN 7 eval loss is : 2.2853169250
    QCNN 8 loss is : 2.2977037430
    QCNN 8 eval loss is : 2.2839303589
    QCNN 9 loss is : 2.2968051434
    QCNN 9 eval loss is : 2.2818415833
    """


Variational Shadow Quantum Learning for Classification模型示例
==================================================================

使用 ``pyvqnet.qnn.vqc`` 的可变量子线路接口构建2分类模型,在与相似参数精度的神经网络对比分类精度,两者精度相近。而量子线路的参数量远小于经典神经网络。
算法基于论文:`Variational Shadow Quantum Learning for Classification Model <https://arxiv.org/abs/2012.08288>`_  复现。

VSQL量子整体模型如下:

.. image:: ./images/vsql_model.PNG
   :width: 600 px
   :align: center

|


定义变分量子线路模型:

.. code-block::


    import sys
    sys.path.insert(0,"../")
    import os
    import os.path
    import struct
    import gzip
    from pyvqnet.nn import Module
    from pyvqnet.nn import CategoricalCrossEntropy
    from pyvqnet.optim.adam import Adam
    from pyvqnet.data.data import data_generator
    from pyvqnet.tensor import tensor
    from pyvqnet.qnn import expval
    from pyvqnet.qnn import AmplitudeEmbeddingCircuit
    from pyvqnet.nn import Linear
    import numpy as np

    import matplotlib.pyplot as plt
    import matplotlib
    from pyvqnet.qnn.vqc import rx,ry,cnot,vqc_amplitude_embedding,QMachine,QModule,MeasureAll
    from pyvqnet.nn import Parameter

    try:
        matplotlib.use("TkAgg")
    except:  
        print("Can not use matplot TkAgg")
        pass

    try:
        import urllib.request
    except ImportError:
        raise ImportError("You should use Python 3.x")



    class VQC_VSQL(QModule):
        def __init__(self,nq):
            super(VQC_VSQL,self).__init__()
            self.qm = QMachine(nq)
            self.nq =nq
            self.w = Parameter(( (depth + 1) * 3 * n_qsc,))
            pauli_str_list =[]


        def forward(self,x):
            def get_pauli_str(n_start, n_qsc):
                pauli_str =""
                for position in range(n_start, n_start + n_qsc):
                    pauli_str += "X" + str(position)+" "
                D = {pauli_str:1}
                return D
            #this reset states to shape of batchsize
            self.qm.reset_states(x.shape[0])
            weights = self.w.reshape([depth + 1, 3, n_qsc])
            
            def subcir(qm, weights, qlist, depth, n_qsc, n_start):

                for i in range(n_qsc):
                    rx(qm,qlist[n_start + i], weights[0,0,i])
                    ry(qm,qlist[n_start + i], weights[0,1,i])
                    rx(qm,qlist[n_start + i], weights[0,2,i])

                for repeat in range(1, depth + 1):
                    for i in range(n_qsc - 1):
                        cnot(qm,[qlist[n_start + i], qlist[n_start + i + 1]])

                    not(qm,[qlist[n_start + n_qsc - 1], qlist[n_start]])

                    for i in range(n_qsc):
                        ry(qm,qlist[n_start + i], weights[repeat,1,i])


            qm = self.qm
            vqc_amplitude_embedding(x,q_machine=qm)
            f_i = []
            for st in range(n - n_qsc + 1):
                psd = get_pauli_str(st, n_qsc)
                subcir(qm, weights, range(self.nq), depth, n_qsc, st)
                
                ma =MeasureAll(obs=psd)
                f_ij = ma(qm)
                f_i.append(f_ij)

            return tensor.cat(f_i,1)#->(Batch,n - n_qsc + 1)


    class QModel(Module):
        """
        Model of VSQL
        """
        def __init__(self):
            super().__init__()
            self.vq = VQC_VSQL(n)
            self.fc = Linear(n - n_qsc + 1, 2)

        def forward(self, x):
            x = self.vq(x)
            x = self.fc(x)

            return x


定义数据载入以及训练流程代码:

.. code-block::

    import os
    import numpy as np

    url_base = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
    key_file = {
        "train_img": "train-images-idx3-ubyte.gz",
        "train_label": "train-labels-idx1-ubyte.gz",
        "test_img": "t10k-images-idx3-ubyte.gz",
        "test_label": "t10k-labels-idx1-ubyte.gz"
    }

    
    #GLOBAL VAR
    n = 10
    n_qsc = 2
    depth = 1


    def _download(dataset_dir, file_name):
        """
        Download function for mnist dataset file
        """
        file_path = dataset_dir + "/" + file_name

        if os.path.exists(file_path):
            with gzip.GzipFile(file_path) as file:
                file_path_ungz = file_path[:-3].replace("\\", "/")
                if not os.path.exists(file_path_ungz):
                    open(file_path_ungz, "wb").write(file.read())
            return

        print("Downloading " + file_name + " ... ")
        urllib.request.urlretrieve(url_base + file_name, file_path)
        if os.path.exists(file_path):
            with gzip.GzipFile(file_path) as file:
                file_path_ungz = file_path[:-3].replace("\\", "/")
                file_path_ungz = file_path_ungz.replace("-idx", ".idx")
                if not os.path.exists(file_path_ungz):
                    open(file_path_ungz, "wb").write(file.read())
        print("Done")


    def download_mnist(dataset_dir):
        for v in key_file.values():
            _download(dataset_dir, v)


    if not os.path.exists("./result"):
        os.makedirs("./result")
    else:
        pass


    def load_mnist(dataset="training_data",
                digits=np.arange(2),
                path="examples"):
        """
        load mnist data
        """
        from array import array as pyarray
        download_mnist(path)
        if dataset == "training_data":
            fname_image = os.path.join(path, "train-images.idx3-ubyte").replace(
                "\\", "/")
            fname_label = os.path.join(path, "train-labels.idx1-ubyte").replace(
                "\\", "/")
        elif dataset == "testing_data":
            fname_image = os.path.join(path, "t10k-images.idx3-ubyte").replace(
                "\\", "/")
            fname_label = os.path.join(path, "t10k-labels.idx1-ubyte").replace(
                "\\", "/")
        else:
            raise ValueError("dataset must be 'training_data' or 'testing_data'")

        flbl = open(fname_label, "rb")
        _, size = struct.unpack(">II", flbl.read(8))

        lbl = pyarray("b", flbl.read())
        flbl.close()

        fimg = open(fname_image, "rb")
        _, size, rows, cols = struct.unpack(">IIII", fimg.read(16))
        img = pyarray("B", fimg.read())
        fimg.close()

        ind = [k for k in range(size) if lbl[k] in digits]
        num = len(ind)
        images = np.zeros((num, rows, cols),dtype=np.float32)

        labels = np.zeros((num, 1), dtype=int)
        for i in range(len(ind)):
            images[i] = np.array(img[ind[i] * rows * cols:(ind[i] + 1) * rows *
                                    cols]).reshape((rows, cols))
            labels[i] = lbl[ind[i]]

        return images, labels


    def show_image():
        image, _ = load_mnist()
        for img in range(len(image)):
            plt.imshow(image[img])
            plt.show()

    def run_vsql():
        """
        VQSL MODEL
        """
        digits = [0, 1]
        x_train, y_train = load_mnist("training_data", digits)
        x_train = x_train / 255
        y_train = y_train.reshape(-1, 1)
        y_train = np.eye(len(digits))[y_train].reshape(-1, len(digits)).astype(np.int64)
        x_test, y_test = load_mnist("testing_data", digits)
        x_test = x_test / 255
        y_test = y_test.reshape(-1, 1)
        y_test = np.eye(len(digits))[y_test].reshape(-1, len(digits)).astype(np.int64)

        x_train_list = []
        x_test_list = []
        for i in range(x_train.shape[0]):
            x_train_list.append(
                np.pad(x_train[i, :, :].flatten(), (0, 240),
                    constant_values=(0, 0)))
        x_train = np.array(x_train_list)


        for i in range(x_test.shape[0]):
            x_test_list.append(
                np.pad(x_test[i, :, :].flatten(), (0, 240),
                    constant_values=(0, 0)))

        x_test = np.array(x_test_list)

        x_train = x_train[:500]
        y_train = y_train[:500]

        x_test = x_test[:100]
        y_test = y_test[:100]
        print("model start")
        model = QModel()

        optimizer = Adam(model.parameters(), lr=0.1)

        model.train()
        result_file = open("./result/vqslrlt.txt", "w")
        for epoch in range(1, 3):

            model.train()
            full_loss = 0
            n_loss = 0
            n_eval = 0
            batch_size = 5
            correct = 0
            for x, y in data_generator(x_train,
                                    y_train,
                                    batch_size=batch_size,
                                    shuffle=True):
                optimizer.zero_grad()
                try:
                    x = x.reshape(batch_size, 1024)
                except:  
                    x = x.reshape(-1, 1024)

                output = model(x)
                cceloss = CategoricalCrossEntropy()
                loss = cceloss(y, output)
                loss.backward()
                optimizer._step()

                full_loss += loss.item()
                n_loss += batch_size
                np_output = np.array(output.data, copy=False)
                mask = np_output.argmax(1) == y.argmax(1)
                correct += sum(mask)
                print(f" n_loss {n_loss} Train Accuracy: {correct/n_loss} ")
            print(f"Train Accuracy: {correct/n_loss} ")
            print(f"Epoch: {epoch}, Loss: {full_loss / n_loss}")
            result_file.write(f"{epoch}\t{full_loss / n_loss}\t{correct/n_loss}\t")

            # Evaluation
            model.eval()
            print("eval")
            correct = 0
            full_loss = 0
            n_loss = 0
            n_eval = 0
            batch_size = 1
            for x, y in data_generator(x_test,
                                    y_test,
                                    batch_size=batch_size,
                                    shuffle=True):
                x = x.reshape(1, 1024)
                output = model(x)

                cceloss = CategoricalCrossEntropy()
                loss = cceloss(y, output)
                full_loss += loss.item()

                np_output = np.array(output.data, copy=False)
                mask = np_output.argmax(1) == y.argmax(1)
                correct += sum(mask)
                n_eval += 1
                n_loss += 1

            print(f"Eval Accuracy: {correct/n_eval}")
            result_file.write(f"{full_loss / n_loss}\t{correct/n_eval}\n")

        result_file.close()
        del model
        print("\ndone vqsl\n")


    if __name__ == "__main__":

        run_vsql()

    """
    model start
    n_loss 5 Train Accuracy: 0.4 
    n_loss 10 Train Accuracy: 0.4 
    n_loss 15 Train Accuracy: 0.4 
    n_loss 20 Train Accuracy: 0.35 
    n_loss 25 Train Accuracy: 0.44 
    n_loss 30 Train Accuracy: 0.43333333333333335 
    n_loss 35 Train Accuracy: 0.4857142857142857 
    n_loss 40 Train Accuracy: 0.525 
    n_loss 45 Train Accuracy: 0.5777777777777777 
    n_loss 50 Train Accuracy: 0.58 
    n_loss 55 Train Accuracy: 0.5818181818181818 
    n_loss 60 Train Accuracy: 0.5833333333333334 
    n_loss 65 Train Accuracy: 0.5692307692307692 
    n_loss 70 Train Accuracy: 0.5714285714285714 
    n_loss 75 Train Accuracy: 0.5733333333333334 
    n_loss 80 Train Accuracy: 0.6 
    n_loss 85 Train Accuracy: 0.611764705882353 
    n_loss 90 Train Accuracy: 0.6111111111111112 
    n_loss 95 Train Accuracy: 0.631578947368421 
    n_loss 100 Train Accuracy: 0.63 
    n_loss 105 Train Accuracy: 0.638095238095238 
    n_loss 110 Train Accuracy: 0.6545454545454545 
    n_loss 115 Train Accuracy: 0.6434782608695652 
    n_loss 120 Train Accuracy: 0.65 
    n_loss 125 Train Accuracy: 0.664 
    n_loss 130 Train Accuracy: 0.6692307692307692 
    n_loss 135 Train Accuracy: 0.674074074074074 
    n_loss 140 Train Accuracy: 0.6857142857142857 
    n_loss 145 Train Accuracy: 0.6827586206896552 
    n_loss 150 Train Accuracy: 0.6933333333333334 
    n_loss 155 Train Accuracy: 0.6967741935483871 
    n_loss 160 Train Accuracy: 0.7 
    n_loss 165 Train Accuracy: 0.696969696969697 
    n_loss 170 Train Accuracy: 0.7058823529411765 
    n_loss 175 Train Accuracy: 0.7142857142857143 
    n_loss 180 Train Accuracy: 0.7222222222222222 
    n_loss 185 Train Accuracy: 0.7297297297297297 
    n_loss 190 Train Accuracy: 0.7368421052631579 
    n_loss 195 Train Accuracy: 0.7435897435897436 
    n_loss 200 Train Accuracy: 0.74 
    n_loss 205 Train Accuracy: 0.7463414634146341 
    n_loss 210 Train Accuracy: 0.7476190476190476 
    n_loss 215 Train Accuracy: 0.7488372093023256 
    n_loss 220 Train Accuracy: 0.7545454545454545 
    n_loss 225 Train Accuracy: 0.76 
    n_loss 230 Train Accuracy: 0.7565217391304347 
    n_loss 235 Train Accuracy: 0.7617021276595745 
    n_loss 240 Train Accuracy: 0.7666666666666667 
    n_loss 245 Train Accuracy: 0.7714285714285715 
    n_loss 250 Train Accuracy: 0.776 
    n_loss 255 Train Accuracy: 0.7803921568627451 
    n_loss 260 Train Accuracy: 0.7846153846153846 
    n_loss 265 Train Accuracy: 0.7849056603773585 
    n_loss 270 Train Accuracy: 0.7888888888888889 
    n_loss 275 Train Accuracy: 0.7927272727272727 
    n_loss 280 Train Accuracy: 0.7892857142857143 
    n_loss 285 Train Accuracy: 0.7929824561403509 
    n_loss 290 Train Accuracy: 0.7965517241379311 
    n_loss 295 Train Accuracy: 0.8 
    n_loss 300 Train Accuracy: 0.8 
    n_loss 305 Train Accuracy: 0.8032786885245902 
    n_loss 310 Train Accuracy: 0.8064516129032258 
    n_loss 315 Train Accuracy: 0.8095238095238095 
    n_loss 320 Train Accuracy: 0.8125 
    n_loss 325 Train Accuracy: 0.8153846153846154 
    n_loss 330 Train Accuracy: 0.8181818181818182 
    n_loss 335 Train Accuracy: 0.8208955223880597 
    n_loss 340 Train Accuracy: 0.8235294117647058 
    n_loss 345 Train Accuracy: 0.8260869565217391 
    n_loss 350 Train Accuracy: 0.8285714285714286 
    n_loss 355 Train Accuracy: 0.8309859154929577 
    n_loss 360 Train Accuracy: 0.8277777777777777 
    n_loss 365 Train Accuracy: 0.8301369863013699 
    n_loss 370 Train Accuracy: 0.8324324324324325 
    n_loss 375 Train Accuracy: 0.8346666666666667 
    n_loss 380 Train Accuracy: 0.8368421052631579 
    n_loss 385 Train Accuracy: 0.8389610389610389 
    n_loss 390 Train Accuracy: 0.841025641025641 
    n_loss 395 Train Accuracy: 0.8430379746835444 
    n_loss 400 Train Accuracy: 0.845 
    n_loss 405 Train Accuracy: 0.8469135802469135 
    n_loss 410 Train Accuracy: 0.848780487804878 
    n_loss 415 Train Accuracy: 0.8506024096385543 
    n_loss 420 Train Accuracy: 0.8523809523809524 
    n_loss 425 Train Accuracy: 0.8541176470588235 
    n_loss 430 Train Accuracy: 0.8558139534883721 
    n_loss 435 Train Accuracy: 0.8574712643678161 
    n_loss 440 Train Accuracy: 0.8590909090909091 
    n_loss 445 Train Accuracy: 0.8606741573033708 
    n_loss 450 Train Accuracy: 0.8622222222222222 
    n_loss 455 Train Accuracy: 0.8637362637362638 
    n_loss 460 Train Accuracy: 0.8652173913043478 
    n_loss 465 Train Accuracy: 0.864516129032258 
    n_loss 470 Train Accuracy: 0.8659574468085106 
    n_loss 475 Train Accuracy: 0.8673684210526316 
    n_loss 480 Train Accuracy: 0.8666666666666667 
    n_loss 485 Train Accuracy: 0.8680412371134021 
    n_loss 490 Train Accuracy: 0.8673469387755102 
    n_loss 495 Train Accuracy: 0.8686868686868687 
    n_loss 500 Train Accuracy: 0.87 
    Train Accuracy: 0.87 
    Epoch: 1, Loss: 0.0713323565647006
    eval
    Eval Accuracy: 0.95
    n_loss 5 Train Accuracy: 1.0 
    n_loss 10 Train Accuracy: 1.0 
    n_loss 15 Train Accuracy: 1.0 
    n_loss 20 Train Accuracy: 1.0 
    n_loss 25 Train Accuracy: 1.0 
    n_loss 30 Train Accuracy: 0.9333333333333333 
    n_loss 35 Train Accuracy: 0.9428571428571428 
    n_loss 40 Train Accuracy: 0.925 
    n_loss 45 Train Accuracy: 0.9333333333333333 
    n_loss 50 Train Accuracy: 0.92 
    n_loss 55 Train Accuracy: 0.9272727272727272 
    n_loss 60 Train Accuracy: 0.9333333333333333 
    n_loss 65 Train Accuracy: 0.9230769230769231 
    n_loss 70 Train Accuracy: 0.9285714285714286 
    n_loss 75 Train Accuracy: 0.9066666666666666 
    n_loss 80 Train Accuracy: 0.9 
    n_loss 85 Train Accuracy: 0.9058823529411765 
    n_loss 90 Train Accuracy: 0.9111111111111111 
    n_loss 95 Train Accuracy: 0.9157894736842105 
    n_loss 100 Train Accuracy: 0.92 
    n_loss 105 Train Accuracy: 0.9238095238095239 
    n_loss 110 Train Accuracy: 0.9272727272727272 
    n_loss 115 Train Accuracy: 0.9304347826086956 
    n_loss 120 Train Accuracy: 0.9333333333333333 
    n_loss 125 Train Accuracy: 0.936 
    n_loss 130 Train Accuracy: 0.9307692307692308 
    n_loss 135 Train Accuracy: 0.9333333333333333 
    n_loss 140 Train Accuracy: 0.9285714285714286 
    n_loss 145 Train Accuracy: 0.9310344827586207 
    n_loss 150 Train Accuracy: 0.9333333333333333 
    n_loss 155 Train Accuracy: 0.9354838709677419 
    n_loss 160 Train Accuracy: 0.9375 
    n_loss 165 Train Accuracy: 0.9333333333333333 
    n_loss 170 Train Accuracy: 0.9352941176470588 
    n_loss 175 Train Accuracy: 0.9371428571428572 
    n_loss 180 Train Accuracy: 0.9388888888888889 
    n_loss 185 Train Accuracy: 0.9405405405405406 
    n_loss 190 Train Accuracy: 0.9421052631578948 
    n_loss 195 Train Accuracy: 0.9435897435897436 
    n_loss 200 Train Accuracy: 0.935 
    n_loss 205 Train Accuracy: 0.9317073170731708 
    n_loss 210 Train Accuracy: 0.9333333333333333 
    n_loss 215 Train Accuracy: 0.9348837209302325 
    n_loss 220 Train Accuracy: 0.9272727272727272 
    n_loss 225 Train Accuracy: 0.9244444444444444 
    n_loss 230 Train Accuracy: 0.9217391304347826 
    n_loss 235 Train Accuracy: 0.9234042553191489 
    n_loss 240 Train Accuracy: 0.925 
    n_loss 245 Train Accuracy: 0.926530612244898 
    n_loss 250 Train Accuracy: 0.928 
    n_loss 255 Train Accuracy: 0.9294117647058824 
    n_loss 260 Train Accuracy: 0.926923076923077 
    n_loss 265 Train Accuracy: 0.9283018867924528 
    n_loss 270 Train Accuracy: 0.9222222222222223 
    n_loss 275 Train Accuracy: 0.9236363636363636 
    n_loss 280 Train Accuracy: 0.925 
    n_loss 285 Train Accuracy: 0.9263157894736842 
    n_loss 290 Train Accuracy: 0.9206896551724137 
    n_loss 295 Train Accuracy: 0.9220338983050848 
    n_loss 300 Train Accuracy: 0.9233333333333333 
    n_loss 305 Train Accuracy: 0.9245901639344263 
    n_loss 310 Train Accuracy: 0.9258064516129032 
    n_loss 315 Train Accuracy: 0.926984126984127 
    n_loss 320 Train Accuracy: 0.928125 
    n_loss 325 Train Accuracy: 0.9292307692307692 
    n_loss 330 Train Accuracy: 0.9303030303030303 
    n_loss 335 Train Accuracy: 0.9313432835820895 
    n_loss 340 Train Accuracy: 0.9323529411764706 
    n_loss 345 Train Accuracy: 0.9333333333333333 
    n_loss 350 Train Accuracy: 0.9342857142857143 
    n_loss 355 Train Accuracy: 0.9352112676056338 
    n_loss 360 Train Accuracy: 0.9333333333333333 
    n_loss 365 Train Accuracy: 0.9315068493150684 
    n_loss 370 Train Accuracy: 0.9324324324324325 
    n_loss 375 Train Accuracy: 0.9333333333333333 
    n_loss 380 Train Accuracy: 0.9315789473684211 
    n_loss 385 Train Accuracy: 0.9324675324675324 
    n_loss 390 Train Accuracy: 0.9333333333333333 
    n_loss 395 Train Accuracy: 0.9316455696202531 
    n_loss 400 Train Accuracy: 0.9325 
    n_loss 405 Train Accuracy: 0.9333333333333333 
    n_loss 410 Train Accuracy: 0.9317073170731708 
    n_loss 415 Train Accuracy: 0.9325301204819277 
    n_loss 420 Train Accuracy: 0.9333333333333333 
    n_loss 425 Train Accuracy: 0.9341176470588235 
    n_loss 430 Train Accuracy: 0.9348837209302325 
    n_loss 435 Train Accuracy: 0.9356321839080459 
    n_loss 440 Train Accuracy: 0.9363636363636364 
    n_loss 445 Train Accuracy: 0.9348314606741573 
    n_loss 450 Train Accuracy: 0.9355555555555556 
    n_loss 455 Train Accuracy: 0.9362637362637363 
    n_loss 460 Train Accuracy: 0.9369565217391305 
    n_loss 465 Train Accuracy: 0.9376344086021505 
    n_loss 470 Train Accuracy: 0.9382978723404255 
    n_loss 475 Train Accuracy: 0.9368421052631579 
    n_loss 480 Train Accuracy: 0.9375 
    n_loss 485 Train Accuracy: 0.9381443298969072 
    n_loss 490 Train Accuracy: 0.936734693877551 
    n_loss 495 Train Accuracy: 0.9373737373737374 
    n_loss 500 Train Accuracy: 0.938 
    Train Accuracy: 0.938 
    Epoch: 2, Loss: 0.036427834063768386
    eval
    Eval Accuracy: 0.95

    done vqsl
    """

QMLP模型示例
===================


以下代码实现了一种量子多层感知器 (QMLP) 架构,其特点是具有容错输入嵌入、丰富的非线性和带有参数化双量子比特纠缠门的增强变分电路模拟。`QMLP: An Error-Tolerant Nonlinear Quantum MLP Architecture using Parameterized Two-Qubit Gates <https://arxiv.org/pdf/2206.01345.pdf>`_ 。示例使用 16 个量子比特,输入为 MNIST 图像 7×7 平均池化后的 16 维特征,在前 1000 张训练图像上训练 30 轮,并在训练中打印训练集准确率。


以下代码实现变分量子线路:

.. code-block::

    import os
    import gzip
    import struct
    import numpy as np

    from pyvqnet.nn import Module
    from pyvqnet.nn import MeanSquaredError, CrossEntropyLoss
    from pyvqnet.optim.adam import Adam
    from pyvqnet.qnn import expval
    from pyvqnet.nn import AvgPool2D
    from pyvqnet.nn import Linear
    from pyvqnet.data.data import data_generator

    from pyvqnet.qnn.vqc import QMachine,QModule,rot, crx,rx,MeasureAll
    from pyvqnet.nn import Parameter
    from pyvqnet.utils import set_random_seed

    try:
        import urllib.request
    except ImportError:
        raise ImportError("You should use Python 3.x")



    def vqc_rot_cir(qm,weights,qubits):
        for i in range(len(qubits)):
            rot(q_machine=qm,wires=qubits[i], params= weights[3*i:3*i+3])


    def vqc_crot_cir(qm,weights,qubits):
        for i in range(len(qubits)):
            crx(q_machine=qm,wires=[qubits[i],qubits[(i+1)%len(qubits)]], params= weights[i])


    class build_qmlp_vqc(QModule):
        def __init__(self,nq):
            super(build_qmlp_vqc,self).__init__()
            self.qm = QMachine(nq)
            self.nq =nq
            self.w =Parameter((nq*8,))
            pauli_str_list =[]
            for position in range(nq):
                pauli_str = {"Z" + str(position): 1.0}
                pauli_str_list.append(pauli_str)
            self.ma = MeasureAll(obs=pauli_str_list)
        def forward(self,x):
            self.qm.reset_states(x.shape[0])
            num_qubits = self.nq
            for i in range(num_qubits):
                rx(self.qm,i,x[:,[i]])# use[:,i] will get shape of (batch),which is not valid for rx gates.
            vqc_rot_cir(self.qm,self.w[0:num_qubits*3],range(self.nq))
            vqc_crot_cir(self.qm,self.w[num_qubits*3:num_qubits*4],range(self.nq))
            for i in range(num_qubits):
                rx(self.qm,i,x[:,[i]])
            vqc_rot_cir(self.qm,self.w[num_qubits*4:num_qubits*7],range(self.nq))
            vqc_crot_cir(self.qm,self.w[num_qubits*7:num_qubits*8],range(self.nq))
            return self.ma(self.qm)

    class QMLPModel(Module):
        def __init__(self):
            super(QMLPModel, self).__init__()
            self.ave_pool2d = AvgPool2D([7, 7], [7, 7], "valid")
            self.quantum_circuit = build_qmlp_vqc(16)

            self.linear = Linear(16, 10)

        def forward(self, x):
            bsz = x.shape[0]
            x = self.ave_pool2d(x)
            input_data = x.reshape([bsz, 16])
            quanutum_result = self.quantum_circuit(input_data)
            result = self.linear(quanutum_result)
            return result


以下代码为训练数据载入以及训练流程代码:

.. code-block::


    import os
    import numpy as np

    url_base = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
    key_file = {
        "train_img": "train-images-idx3-ubyte.gz",
        "train_label": "train-labels-idx1-ubyte.gz",
        "test_img": "t10k-images-idx3-ubyte.gz",
        "test_label": "t10k-labels-idx1-ubyte.gz"
    }


    def _download(dataset_dir, file_name):
        """
        Download mnist data if needed.
        """
        file_path = dataset_dir + "/" + file_name

        if os.path.exists(file_path):
            with gzip.GzipFile(file_path) as file:
                file_path_ungz = file_path[:-3].replace("\\", "/")
                file_path_ungz = file_path_ungz.replace("-idx", ".idx")
                if not os.path.exists(file_path_ungz):
                    open(file_path_ungz, "wb").write(file.read())
            return

        print("Downloading " + file_name + " ... ")
        urllib.request.urlretrieve(url_base + file_name, file_path)
        if os.path.exists(file_path):
            with gzip.GzipFile(file_path) as file:
                file_path_ungz = file_path[:-3].replace("\\", "/")
                file_path_ungz = file_path_ungz.replace("-idx", ".idx")
                if not os.path.exists(file_path_ungz):
                    open(file_path_ungz, "wb").write(file.read())
        print("Done")

    def download_mnist(dataset_dir):
        for v in key_file.values():
            _download(dataset_dir, v)

    def load_mnist(dataset="training_data", digits=np.arange(2), path="examples"):
        """
        load mnist data
        """
        from array import array as pyarray
        download_mnist(path)
        if dataset == "training_data":
            fname_image = os.path.join(path, "train-images.idx3-ubyte").replace(
                "\\", "/")
            fname_label = os.path.join(path, "train-labels.idx1-ubyte").replace(
                "\\", "/")
        elif dataset == "testing_data":
            fname_image = os.path.join(path, "t10k-images.idx3-ubyte").replace(
                "\\", "/")
            fname_label = os.path.join(path, "t10k-labels.idx1-ubyte").replace(
                "\\", "/")
        else:
            raise ValueError("dataset must be 'training_data' or 'testing_data'")

        flbl = open(fname_label, "rb")
        _, size = struct.unpack(">II", flbl.read(8))
        lbl = pyarray("b", flbl.read())
        flbl.close()

        fimg = open(fname_image, "rb")
        _, size, rows, cols = struct.unpack(">IIII", fimg.read(16))
        img = pyarray("B", fimg.read())
        fimg.close()

        ind = [k for k in range(size) if lbl[k] in digits]
        num = len(ind)
        images = np.zeros((num, rows, cols))
        labels = np.zeros((num, 1), dtype=int)
        for i in range(len(ind)):
            images[i] = np.array(img[ind[i] * rows * cols:(ind[i] + 1) * rows *
                                    cols]).reshape((rows, cols))
            labels[i] = lbl[ind[i]]

        return images, labels

    def vqnet_test_QMLPModel():

        set_random_seed(13)
        train_size = 1000
        eval_size = 100
        x_train, y_train = load_mnist("training_data", digits=np.arange(10))
        x_test, y_test = load_mnist("testing_data", digits=np.arange(10))

        x_train = x_train[:train_size]
        y_train = y_train[:train_size]
        x_test = x_test[:eval_size]
        y_test = y_test[:eval_size]

        x_train = x_train / 255
        x_test = x_test / 255
        y_train = y_train.reshape(-1)
        y_test = y_test.reshape(-1)

        model = QMLPModel()
        optimizer = Adam(model.parameters(), lr=0.005)
        loss_func = CrossEntropyLoss()
        loss_list = []
        epochs = 30
        for epoch in range(epochs):
            total_loss = []

            correct = 0
            n_train = 0
            for x, y in data_generator(x_train,
                                    y_train,
                                    batch_size=16,
                                    shuffle=True):

                x = x.reshape(-1, 1, 28, 28)
                optimizer.zero_grad()
                # Forward pass
                output = model(x)
                # Calculating loss
                loss = loss_func(y, output)
                loss_np = np.array(loss.data)
                print("loss: ", loss_np)
                np_output = np.array(output.data, copy=False)

                temp_out = np_output.argmax(axis=1)
                correct += np.sum(temp_out == y)
                n_train += x.shape[0]

                # Backward pass
                loss.backward()
                # Optimize the weights
                optimizer.step()
                total_loss.append(loss_np)
            print("##########################")
            print(f"Train Accuracy: {correct / n_train}")
            loss_list.append(np.sum(total_loss) / len(total_loss))
            # train_acc_list.append(correct / n_train)
            print("epoch: ", epoch)

            print("{:.0f} loss is : {:.10f}".format(epoch, loss_list[-1]))

    if __name__ == "__main__":

        vqnet_test_QMLPModel()
    """
    ##########################
    Train Accuracy: 0.13
    epoch:  0
    0 loss is : 2.3097424507
    ##########################
    Train Accuracy: 0.196
    epoch:  1
    1 loss is : 2.2372839451
    ##########################
    Train Accuracy: 0.299
    epoch:  2
    2 loss is : 2.1705083847
    ##########################
    Train Accuracy: 0.338
    epoch:  3
    3 loss is : 2.0804388523
    ##########################
    Train Accuracy: 0.398
    epoch:  4
    4 loss is : 1.9668583870
    ##########################
    Train Accuracy: 0.47
    epoch:  5
    5 loss is : 1.8570606709
    ##########################
    Train Accuracy: 0.499
    epoch:  6
    6 loss is : 1.7455687523
    ##########################
    Train Accuracy: 0.518
    epoch:  7
    7 loss is : 1.6425012350
    ##########################
    Train Accuracy: 0.552
    epoch:  8
    8 loss is : 1.5528001785
    ##########################
    Train Accuracy: 0.566
    epoch:  9
    9 loss is : 1.4875853062
    ##########################
    Train Accuracy: 0.562
    epoch:  10
    10 loss is : 1.4381464720
    ##########################
    Train Accuracy: 0.587
    epoch:  11
    11 loss is : 1.3969725370
    ##########################
    Train Accuracy: 0.586
    epoch:  12
    12 loss is : 1.3615024090
    ##########################
    Train Accuracy: 0.592
    epoch:  13
    13 loss is : 1.3310869932
    ##########################
    Train Accuracy: 0.603
    epoch:  14
    14 loss is : 1.3022944927
    ##########################
    Train Accuracy: 0.603
    epoch:  15
    15 loss is : 1.2841361761
    ##########################
    Train Accuracy: 0.612
    epoch:  16
    16 loss is : 1.2604978085
    ##########################
    Train Accuracy: 0.605
    epoch:  17
    17 loss is : 1.2456811666
    ##########################
    Train Accuracy: 0.623
    epoch:  18
    18 loss is : 1.2263169289
    ##########################
    Train Accuracy: 0.617
    epoch:  19
    19 loss is : 1.2142786980
    ##########################
    Train Accuracy: 0.616
    epoch:  20
    20 loss is : 1.2073490620
    ##########################
    Train Accuracy: 0.629
    epoch:  21
    21 loss is : 1.1868232489
    ##########################
    Train Accuracy: 0.629
    epoch:  22
    22 loss is : 1.1768198013
    ##########################
    Train Accuracy: 0.622
    epoch:  23
    23 loss is : 1.1648869514
    ##########################
    Train Accuracy: 0.637
    epoch:  24
    24 loss is : 1.1644978523
    ##########################
    Train Accuracy: 0.634
    epoch:  25
    25 loss is : 1.1503349543
    ##########################
    Train Accuracy: 0.65
    epoch:  26
    26 loss is : 1.1404699087
    ##########################
    Train Accuracy: 0.645
    epoch:  27
    27 loss is : 1.1358531713
    ##########################
    Train Accuracy: 0.652
    epoch:  28
    28 loss is : 1.1202015877
    ##########################
    Train Accuracy: 0.637
    epoch:  29
    29 loss is : 1.1271606684
    """


Iris多分类变分量子分类器示例
================================================================

下面的例子使用 ``pyvqnet.qnn.vqc`` 变分量子线路接口实现鸢尾花(Iris)数据集上的三分类模型。

与前文均为二分类任务的示例不同,本例将变分量子线路多个量子比特上的测量期望值作为多分类任务的输出。模型的输入为鸢尾花数据的4个经典特征,特征归一化到 :math:`[0, \pi]` 后,通过 ``RY`` 逻辑门进行角度编码,分别作用在4个量子比特上;随后数据经过由各量子比特上的 ``rot`` 旋转逻辑门以及相邻量子比特间的 ``CNOT`` 纠缠逻辑门构成的可变参数子线路;最后测量前3个量子比特Z方向的期望值,得到3个输出值作为三分类的预测值,通过 ``CrossEntropyLoss`` 交叉熵损失与类别标签计算损失,并使用 ``Adam`` 优化器对线路中的可变参数进行训练。

示例使用4个量子比特,8层可变参数子线路,在120条训练数据上训练100轮后,模型在30条测试数据上的分类准确率约为96.7%。以下代码运行需要额外安装 `scikit-learn`。

以下代码实现变分量子线路:

.. code-block::

    import numpy as np
    from sklearn.datasets import load_iris

    from pyvqnet.nn import CrossEntropyLoss, Parameter
    from pyvqnet.optim.adam import Adam
    from pyvqnet.data.data import data_generator
    from pyvqnet.qnn.vqc import QMachine, QModule, ry, rot, cnot, MeasureAll
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)


    class IrisVQC(QModule):
        def __init__(self, nq=4, nl=8):
            super(IrisVQC, self).__init__()
            self.qm = QMachine(nq)
            self.nq = nq
            self.nl = nl
            self.w = Parameter((nl, nq * 3))
            pauli_str_list = [{"Z" + str(i): 1.0} for i in range(3)]
            self.ma = MeasureAll(obs=pauli_str_list)

        def forward(self, x):
            self.qm.reset_states(x.shape[0])
            # 角度编码: 4个特征分别编码到4个量子比特的RY逻辑门
            for i in range(x.shape[1]):
                ry(self.qm, i % self.nq, x[:, [i]])
            # 可变参数子线路: 每层由各量子比特上的rot逻辑门
            # 以及相邻量子比特间的CNOT纠缠逻辑门构成
            for l in range(self.nl):
                weights_l = self.w[l]
                for q in range(self.nq):
                    rot(self.qm, q, weights_l[3 * q:3 * q + 3])
                for q in range(self.nq):
                    cnot(self.qm, [q, (q + 1) % self.nq])
            # 测量前3个量子比特的Z方向期望值,作为3个类别的输出
            return self.ma(self.qm)

以下代码为训练数据载入以及训练流程代码:

.. code-block::

    def load_iris_data():
        data = load_iris()
        x = data.data.astype(np.float32)
        y = data.target.astype(np.int64)
        # 将特征归一化到[0, π],作为RY门的角度编码值
        x = (x - x.min(0)) / (x.max(0) - x.min(0)) * np.pi
        idx = np.random.permutation(len(x))
        x, y = x[idx], y[idx]
        # 前120条数据作为训练集,剩余30条作为测试集,标签为类别索引
        return (x[:120], y[:120]), (x[120:], y[120:])


    def evaluate_accuracy(model, x, y, batch_size=30):
        correct = 0
        for xb, yb in data_generator(x, y, batch_size=batch_size, shuffle=False):
            output = model(xb)
            pred = np.array(output.data).argmax(1)
            label = np.asarray(yb.data if hasattr(yb, "data") else yb).reshape(-1)
            correct += int(np.sum(pred == label))
        return correct / len(x)


    def run_iris_vqc():
        (x_train, y_train), (x_test, y_test) = load_iris_data()
        model = IrisVQC(4, 8)
        optimizer = Adam(model.parameters(), lr=0.03)
        loss_func = CrossEntropyLoss()
        epochs = 100
        for epoch in range(epochs):
            correct, n_train = 0, 0
            for xb, yb in data_generator(x_train,
                                         y_train,
                                         batch_size=16,
                                         shuffle=True):
                optimizer.zero_grad()
                output = model(xb)
                loss = loss_func(yb, output)
                loss.backward()
                optimizer.step()
                pred = np.array(output.data).argmax(1)
                label = np.asarray(
                    yb.data if hasattr(yb, "data") else yb).reshape(-1)
                correct += int(np.sum(pred == label))
                n_train += xb.shape[0]
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"epoch {epoch + 1:3d}  loss {np.array(loss.data):.4f}"
                      f"  train accuracy {correct / n_train:.3f}")

        print("test accuracy:", evaluate_accuracy(model, x_test, y_test))


    if __name__ == "__main__":
        run_iris_vqc()
    """
    epoch   1  loss 0.7887  train accuracy 0.500
    epoch  10  loss 0.4943  train accuracy 0.942
    epoch  20  loss 0.5213  train accuracy 0.942
    epoch  30  loss 0.5411  train accuracy 0.942
    epoch  40  loss 0.4623  train accuracy 0.933
    epoch  50  loss 0.4880  train accuracy 0.908
    epoch  60  loss 0.4811  train accuracy 0.942
    epoch  70  loss 0.4881  train accuracy 0.942
    epoch  80  loss 0.4294  train accuracy 0.950
    epoch  90  loss 0.5326  train accuracy 0.950
    epoch 100  loss 0.5314  train accuracy 0.942
    test accuracy: 0.9666666666666667
    """

运行上述代码,训练集准确率随训练轮数变化情况如下图所示:

.. image:: ./images/iris_vqc_acc.png

量子持续学习示例
================================================================

下面的例子使用 ``pyvqnet.qnn.vqc`` 变分量子线路接口复现了论文 `Quantum Continual Learning Overcoming Catastrophic Forgetting <https://arxiv.org/abs/2108.02786>`_ 中的持续学习任务设定与基于参数漂移上界的抗遗忘方法。

持续学习(Continual Learning)研究模型按顺序学习多个任务的场景:当模型在任务2上继续训练时,其在任务1上的性能往往会显著下降,这种现象被称为灾难性遗忘(Catastrophic Forgetting)。该论文证明了量子神经网络的遗忘程度可以被任务2训练引起的参数漂移距离 :math:`\Vert \theta - \theta^{*} \Vert` 所界定的上界控制,因此可以在任务2的损失函数中加入二次正则项 :math:`\lambda \Vert \theta - \theta^{*} \Vert^{2}` (:math:`\theta^{*}` 为任务1训练结束时的参数),通过限制参数漂移来抑制对任务1的遗忘。

本例使用手写数字数据集(sklearn ``digits`` 8×8)构造两个顺序的二分类任务:任务1为数字0与9的分类,任务2为数字1与7的分类。模型的输入为64维图像特征,通过 ``VQC_AmplitudeEmbedding`` 振幅编码到6个量子比特上;可变参数子线路由6层砖块式结构构成,每层在各量子比特上作用 ``RX`` 与 ``RZ`` 逻辑门,并在相邻量子比特间加入 ``CNOT`` 纠缠;最后测量第0个量子比特Z方向的期望值,经映射 :math:`(z+1)/2` 得到二分类概率,使用二元交叉熵损失与 ``Adam`` 优化器训练。

示例流程为:阶段一在任务1上训练模型40轮,记录参数 :math:`\theta^{*}`;阶段二从相同参数出发,分别以无正则(基线)以及带正则项(:math:`\lambda = 0.1, 0.2`)三种方式在任务2上继续训练40轮,并记录每轮训练后模型在任务1测试集上的精度。以下代码运行需要额外安装 `scikit-learn`。

以下代码实现变分量子线路以及损失、精度计算:

.. code-block::

    import numpy as np
    from sklearn.datasets import load_digits

    from pyvqnet.nn import Parameter
    from pyvqnet.optim.adam import Adam
    from pyvqnet.tensor import QTensor, tensor
    from pyvqnet.qnn.vqc import (QMachine, QModule, VQC_AmplitudeEmbedding,
                                 rx, rz, cnot, MeasureAll)
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_QUBITS = 6
    N_LAYERS = 6


    class QClassifier(QModule):
        def __init__(self, nq=N_QUBITS, nl=N_LAYERS):
            super(QClassifier, self).__init__()
            self.qm = QMachine(nq)
            self.nq = nq
            self.nl = nl
            self.w = Parameter((nl, nq, 2))
            self.ma = MeasureAll(obs=[{"Z0": 1.0}])

        def forward(self, x):
            # 将64维输入振幅编码到nq个量子比特
            self.qm.reset_states(x.shape[0])
            VQC_AmplitudeEmbedding(x, self.qm)
            for l in range(self.nl):
                for q in range(self.nq):
                    rx(self.qm, q, self.w[l, q, 0])
                    rz(self.qm, q, self.w[l, q, 1])
                # 砖块式纠缠: 偶数层连(0,1),(2,3)..., 奇数层连(1,2),(3,4)...
                pairs = range(0, self.nq - 1, 2) if l % 2 == 0 else range(
                    1, self.nq - 1, 2)
                for q in pairs:
                    cnot(self.qm, [q, q + 1])
            # Z0期望值 [-1,1] 映射为分类概率 [0,1]
            z = self.ma(self.qm)
            return (z + 1) / 2


    def bce(y, p):
        eps = 1e-7
        p = tensor.clip(p, eps, 1.0 - eps)
        return -tensor.mean(y * tensor.log(p) + (1 - y) * tensor.log(1 - p))


    def accuracy(model, x, y):
        p = np.array(model(x).data)
        return float(np.mean((p.ravel() > 0.5) == (y.ravel() > 0.5)))

以下代码为数据构造、两阶段持续学习训练流程:

.. code-block::

    def load_tasks():
        data = load_digits()

        def pick(a, b):
            keep = (data.target == a) | (data.target == b)
            x = data.data[keep].astype(np.float32)
            y = (data.target[keep] == a).astype(np.float32).reshape(-1, 1)
            idx = np.random.permutation(len(x))
            x, y = x[idx], y[idx]
            n = int(len(x) * 0.8)
            return (x[:n], y[:n]), (x[n:], y[n:])

        # 任务1: 数字0 vs 9;  任务2: 数字1 vs 7
        tr1, te1 = pick(0, 9)
        tr2, te2 = pick(1, 7)
        return tr1, te1, tr2, te2


    def train_task(model, tr, te, te_other, epochs, lam=0.0, anchor=None,
                   lr=0.01, batch=32, tag=""):
        opt = Adam(model.parameters(), lr=lr)
        x, y = tr
        hist_t, hist_o = [], []
        for ep in range(epochs):
            idx = np.random.permutation(len(x))
            for i in range(0, len(x), batch):
                xb, yb = x[idx[i:i + batch]], y[idx[i:i + batch]]
                opt.zero_grad()
                p = model(xb)
                loss = bce(QTensor(yb), p)
                # 量子持续学习正则: lam * ||w - w*||^2, 限制参数漂移
                if lam > 0 and anchor is not None:
                    reg = tensor.sum((model.w - QTensor(anchor)) ** 2)
                    loss = loss + lam * reg
                loss.backward()
                opt.step()
            hist_t.append(accuracy(model, te[0], te[1]))
            hist_o.append(accuracy(model, te_other[0], te_other[1]))
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"{tag} epoch {ep+1:3d} loss {np.array(loss.data):.4f} "
                      f"new_task={hist_t[-1]:.3f} old_task={hist_o[-1]:.3f}")
        return hist_t, hist_o


    def main():
        tr1, te1, tr2, te2 = load_tasks()

        # 阶段一: 任务1训练, 并通过 state_dict 保存参数 theta*
        model = QClassifier()
        print("== 阶段一: 任务1训练 (0 vs 9) ==")
        train_task(model, tr1, te1, te1, epochs=40, tag="task1")
        w_star = np.array(model.w.data).copy()
        sd_star = model.state_dict()

        # 阶段二a: 无正则基线 -> 灾难性遗忘
        print("== 阶段二a: 无正则基线 ==")
        m_base = QClassifier()
        m_base.load_state_dict(sd_star)
        base_new, base_old = train_task(m_base, tr2, te2, te1, epochs=40,
                                        tag="base")

        # 阶段二b: 遗忘上界正则 lam * ||w - w*||^2
        for lam in [0.1, 0.2]:
            print(f"== 阶段二b: 量子持续学习正则 (lam={lam}) ==")
            m_qcl = QClassifier()
            m_qcl.load_state_dict(sd_star)
            qcl_new, qcl_old = train_task(m_qcl, tr2, te2, te1, epochs=40,
                                          lam=lam, anchor=w_star, tag="qcl")
            print("正则(lam=%.1f): 任务1精度 %.3f -> %.3f, "
                  "任务2最终精度 %.3f" % (lam, qcl_old[0], qcl_old[-1],
                                          qcl_new[-1]))
        print("基线: 任务1精度 %.3f -> %.3f, 任务2最终精度 %.3f" %
              (base_old[0], base_old[-1], base_new[-1]))


    if __name__ == "__main__":
        main()
    """
    == 阶段一: 任务1训练 (0 vs 9) ==
    task1 epoch  40 loss 0.3707 new_task=1.000 old_task=1.000
    任务1测试精度: 1.0
    == 阶段二a: 无正则基线 ==
    base epoch   1 loss 0.6347 new_task=0.603 old_task=0.972
    base epoch  10 loss 0.4055 new_task=1.000 old_task=0.431
    base epoch  40 loss 0.3690 new_task=1.000 old_task=0.444
    == 阶段二b: 量子持续学习正则 (lam=0.1) ==
    qcl epoch  10 loss 0.5961 new_task=0.890 old_task=0.792
    qcl epoch  40 loss 0.5718 new_task=0.890 old_task=0.778
    == 阶段二b: 量子持续学习正则 (lam=0.2) ==
    qcl epoch  10 loss 0.6830 new_task=0.726 old_task=0.944
    qcl epoch  40 loss 0.6899 new_task=0.726 old_task=0.958

    基线: 任务1精度 0.972 -> 0.444, 任务2最终精度 1.000
    正则(lam=0.1): 任务1精度 0.972 -> 0.778, 任务2最终精度 0.890
    正则(lam=0.2): 任务1精度 0.972 -> 0.958, 任务2最终精度 0.726
    """

运行上述代码,阶段二训练过程中模型在任务1测试集上的精度变化如下图所示。无正则的基线在学会任务2(精度1.000)的同时,任务1精度从0.972骤降至0.444,发生灾难性遗忘;加入正则项后,参数漂移受到约束,任务1精度得到保持,且 :math:`\lambda` 越大对旧任务的保护越强,同时新任务的学习速度越慢,体现了持续学习中稳定性与可塑性之间的权衡。

.. image:: ./images/qcl_forgetting.png

Quantum Kitchen Sinks 示例
================================================================

下面的例子使用 ``pyvqnet.qnn.vqc`` 变分量子线路接口实现了 `Quantum kitchen sinks: An algorithm for machine learning on near-term quantum hardware <https://arxiv.org/pdf/1806.08321.pdf>`_ 中的 Quantum Kitchen Sinks 算法。

与前文示例中需要训练量子线路参数的模型不同,Quantum Kitchen Sinks 算法中的量子线路是免训练的:每条量子线路先以随机的输入线性变换将经典数据角度编码到量子比特上,再经过一层随机的旋转逻辑门与固定的 ``CNOT`` 纠缠逻辑门,线路参数在整个训练过程中保持不变。多条这样的随机线路对输入数据测量得到的Z方向期望值,构成了输入数据在量子特征空间中的随机特征;最后只需在该特征空间上训练一个经典线性分类器(本例使用闭式解的岭回归)即可。

这种结构与经典机器学习中的随机特征(Random Features)方法类似:量子线路提供了丰富的非线性特征,而量子部分无需任何梯度计算与参数优化,训练开销全部集中在经典的线性模型上。为了展示量子特征的作用,本例使用线性不可分的双月牙形数据集(sklearn ``make_moons``,200个样本):直接在原始2维特征上训练线性分类器,与先经过20条随机量子线路映射为40维量子特征再训练线性分类器进行对比。以下代码运行需要额外安装 `scikit-learn`。

以下代码实现随机量子特征线路以及岭回归线性分类器:

.. code-block::

    import numpy as np
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split

    from pyvqnet.qnn.vqc import QMachine, ry, rx, rz, cnot, MeasureAll
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_SINKS = 20  # 随机量子特征线路的个数, 每个测量2个Z期望 -> 40个特征


    class QKSFeatureMap:
        """免训练的随机量子线路: 随机线性角度编码 + 随机旋转层, 输出Z期望值."""

        def __init__(self, nq=2, seed=7):
            self.nq = nq
            self.qm = QMachine(nq)
            rng = np.random.RandomState(seed)
            # 随机输入线性变换: 每个量子比特的编码角度为 pi * (w . x + b)
            self.enc_w = rng.uniform(-1.5, 1.5, size=(nq, 2)).astype(np.float32)
            self.enc_b = rng.uniform(0, 2 * np.pi, size=(nq, 1)).astype(np.float32)
            # 每个量子比特两层随机旋转参数 (RX, RZ)
            self.rand1 = rng.uniform(0, 2 * np.pi, size=(nq, 2)).astype(np.float32)
            self.rand2 = rng.uniform(0, 2 * np.pi, size=(nq, 2)).astype(np.float32)
            self.ma = MeasureAll(obs=[{"Z" + str(i): 1.0} for i in range(nq)])

        def __call__(self, x):
            # x: (batch, 2) 输入特征
            self.qm.reset_states(x.shape[0])
            for q in range(self.nq):
                # 随机线性组合的角度编码, 为每条线路提供不同的特征频率
                ang = (x @ self.enc_w[q].reshape(2, 1) + self.enc_b[q]) * np.pi
                ry(self.qm, q, ang.astype(np.float32))
                rx(self.qm, q, self.rand1[q, 0])
                rz(self.qm, q, self.rand1[q, 1])
            cnot(self.qm, [0, 1])
            for q in range(self.nq):
                rx(self.qm, q, self.rand2[q, 0])
                rz(self.qm, q, self.rand2[q, 1])
            return np.array(self.ma(self.qm).data)  # (batch, 2)


    def build_features(x, sinks):
        feats = [sink(x) for sink in sinks]
        z = np.concatenate(feats, axis=1)          # (batch, 2*N_SINKS)
        return np.concatenate([z, np.ones((len(z), 1))], axis=1)  # 加偏置列


    def ridge_fit(feat, y, lam=1e-3):
        # 岭回归闭式解: w = (A^T A + lam I)^-1 A^T y,  y in {-1, +1}
        d = feat.shape[1]
        reg = lam * np.eye(d)
        reg[-1, -1] = 0.0                          # 不正则化偏置
        return np.linalg.solve(feat.T @ feat + reg, feat.T @ y)


    def accuracy(feat, y, w):
        return float(np.mean((feat @ w > 0) == (y > 0)))

以下代码为数据构造、模型训练与对比的流程:

.. code-block::

    def main():
        x, y = make_moons(n_samples=200, noise=0.15, random_state=42)
        x = x.astype(np.float32)
        y = 2.0 * y - 1.0                          # {0,1} -> {-1,+1}
        x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.4,
                                                  random_state=42)

        # 经典基线: 原始2维特征上的线性分类器
        f_tr = np.concatenate([x_tr, np.ones((len(x_tr), 1))], axis=1)
        f_te = np.concatenate([x_te, np.ones((len(x_te), 1))], axis=1)
        w_cls = ridge_fit(f_tr, y_tr)
        print("经典线性基线: train %.3f  test %.3f" %
              (accuracy(f_tr, y_tr, w_cls), accuracy(f_te, y_te, w_cls)))

        # Quantum Kitchen Sinks: 20条随机量子线路特征 + 同样的线性分类器
        sinks = [QKSFeatureMap(seed=7 + i) for i in range(N_SINKS)]
        qf_tr = build_features(x_tr, sinks)
        qf_te = build_features(x_te, sinks)
        w_qks = ridge_fit(qf_tr, y_tr)
        print("Quantum Kitchen Sinks: train %.3f  test %.3f" %
              (accuracy(qf_tr, y_tr, w_qks), accuracy(qf_te, y_te, w_qks)))


    if __name__ == "__main__":
        main()
    """
    经典线性基线: train 0.867  test 0.825
    Quantum Kitchen Sinks: train 1.000  test 0.975
    """

运行上述代码,两个模型在数据集上的决策边界如下图所示。由于双月牙形数据线性不可分,直接在原始特征上训练的线性分类器只能达到约0.83的测试精度;而经过免训练的随机量子线路映射后,同样的线性分类器在量子特征空间中可以达到约0.98的测试精度,说明随机量子线路为线性模型提供了充足的非线性特征。

.. image:: ./images/qks_decision.png

投影量子核与保真度核示例
================================================================

下面的例子使用 ``pyvqnet.qnn.vqc`` 接口实现了论文 `Power of data in quantum machine learning <https://arxiv.org/abs/2011.01938>`_ 中的两种量子核:指数(保真度)核与投影量子核,并展示了保真度核的集中化现象。

量子核方法将经典数据 :math:`x` 通过量子编码线路 :math:`U(x)` 映射为量子态 :math:`|\psi(x)\rangle`,并在量子态空间中定义核函数。指数核(保真度核)直接使用两个量子态的保真度: :math:`K(x, x') = |\langle\psi(x)|\psi(x')\rangle|^2`。论文指出,随着编码所用量子比特数的增大,不同输入的量子态趋于相互正交,保真度核矩阵将集中化为近似单位阵,从而失去分辨能力。投影量子核为此将量子态投影到每个量子比特的约化密度矩阵上:提取各量子比特的Bloch向量 :math:`(\langle X_i\rangle, \langle Y_i\rangle, \langle Z_i\rangle)` 作为经典特征向量,再使用高斯核 :math:`\exp(-\gamma \Vert f(x)-f(x')\Vert^2)` 计算核值。局部投影保留了编码数据的局部结构信息,不受全局保真度集中化的影响。

本例使用手写数字数据集中数字0与9的样本(与 `量子核函数模型` 一节一致,PCA降维到16维),在16个量子比特上用 ``RY`` 角度编码构造直积态量子编码,并采用 ``少样本`` 设定(仅20条训练数据)进行核岭回归分类对比。由于态矢模拟器可以直接读取 ``QMachine`` 中的量子态矢 ``qm.states``,保真度核与Bloch向量均可在态矢上直接计算。以下代码运行需要额外安装 `scikit-learn`。

以下代码实现量子编码器、两种量子核以及核岭回归分类:

.. code-block::

    import numpy as np
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA

    from pyvqnet.qnn.vqc import QMachine, ry
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_QUBITS = 16
    N_TRAIN = 20


    class QuantumEncoder:
        """RY角度编码的直积态量子编码器,输出量子态矢与各比特Bloch向量."""

        def __init__(self, nq=N_QUBITS):
            self.qm = QMachine(nq)
            self.nq = nq

        def states(self, x):
            # 每个量子比特独立进行RY角度编码, 产生直积态
            self.qm.reset_states(x.shape[0])
            for i in range(self.nq):
                ry(self.qm, i, x[:, [i]])
            st = np.array(self.qm.states.data)
            return st.reshape(len(x), -1)  # (batch, 2^nq)

        def bloch_features(self, x):
            # 从态矢计算每个量子比特约化密度矩阵的Bloch向量
            psi = self.states(x).reshape(len(x), *([2] * self.nq))
            feats = []
            for i in range(self.nq):
                axes = tuple(j for j in range(1, self.nq + 1) if j != i + 1)
                probs = (np.abs(psi) ** 2).sum(axis=axes)      # (batch, 2)
                z = probs[:, 0] - probs[:, 1]
                moved = np.moveaxis(psi, i + 1, -1).reshape(len(x), -1, 2)
                a0, a1 = moved[..., 0], moved[..., 1]
                xexp = 2 * np.real(np.conj(a0) * a1).sum(-1)
                yexp = 2 * np.imag(np.conj(a0) * a1).sum(-1)
                feats += [xexp, yexp, z]
            return np.stack(feats, axis=1)  # (batch, 3*nq)


    def fidelity_kernel(s1, s2):
        # 指数核(保真度核): K(x,x') = |<psi(x)|psi(x')>|^2
        return np.abs(s1 @ np.conj(s2.T)) ** 2


    def projected_kernel(f1, f2, gamma=None):
        # 投影量子核: Bloch向量投影为经典向量后使用高斯核
        d2 = (np.sum(f1 ** 2, 1)[:, None] + np.sum(f2 ** 2, 1)[None, :]
              - 2 * f1 @ f2.T)
        if gamma is None:
            med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
            gamma = 1.0 / med
        return np.exp(-gamma * d2)


    def kernel_ridge(K_tr, y_tr, K_te, y_te, lam=0.01):
        # 核岭回归分类: alpha = (K + lam I)^-1 y, 预测符号
        alpha = np.linalg.solve(K_tr + lam * np.eye(len(y_tr)), y_tr)
        return (float(np.mean((K_tr @ alpha > 0) == (y_tr > 0))),
                float(np.mean((K_te @ alpha > 0) == (y_te > 0))))

以下代码为数据构造以及集中化现象验证、两种量子核的分类对比流程:

.. code-block::

    def load_data(n_components=N_QUBITS):
        data = load_digits()
        keep = (data.target == 0) | (data.target == 9)
        x = data.data[keep].astype(np.float32)
        y = (data.target[keep] == 0).astype(np.float32)
        x = PCA(n_components=n_components, random_state=42).fit_transform(x)
        x = (x - x.min(0)) / (x.max(0) - x.min(0)) * np.pi
        idx = np.random.permutation(len(x))
        x, y = x[idx], y[idx]
        n = N_TRAIN
        return (x[:n], 2.0 * y[:n] - 1.0), (x[n:], 2.0 * y[n:] - 1.0)


    def main():
        (x_tr, y_tr), (x_te, y_te) = load_data()

        # 随着量子比特数增大, 保真度核的非对角元均值不断减小(集中化现象)
        print("== 保真度核的集中化现象 (非对角元均值) ==")
        for nq in [2, 4, 8, 16]:
            enc = QuantumEncoder(nq)
            s = enc.states(x_tr)
            K = fidelity_kernel(s, s)
            off = (K.sum() - np.trace(K)) / (len(K) ** 2 - len(K))
            print("nqubits=%2d: %.4f" % (nq, off))

        # 16量子比特下两种量子核的少样本分类对比
        enc = QuantumEncoder(N_QUBITS)
        s_tr, s_te = enc.states(x_tr), enc.states(x_te)
        f_tr, f_te = enc.bloch_features(x_tr), enc.bloch_features(x_te)

        Kf_tr = fidelity_kernel(s_tr, s_tr)
        Kf_te = fidelity_kernel(s_te, s_tr)
        Kp_tr = projected_kernel(f_tr, f_tr)
        Kp_te = projected_kernel(f_te, f_tr)

        tr, te = kernel_ridge(Kf_tr, y_tr, Kf_te, y_te)
        print("指数(保真度)核: train %.3f  test %.3f" % (tr, te))
        tr, te = kernel_ridge(Kp_tr, y_tr, Kp_te, y_te)
        print("投影量子核:     train %.3f  test %.3f" % (tr, te))


    if __name__ == "__main__":
        main()
    """
    == 保真度核的集中化现象 (非对角元均值) ==
    nqubits= 2: 0.5720
    nqubits= 4: 0.3708
    nqubits= 8: 0.2317
    nqubits=16: 0.0816
    指数(保真度)核: train 1.000  test 0.991
    投影量子核:     train 1.000  test 1.000
    """

运行上述代码,两种量子核在20条训练数据上的训练核矩阵(按类别排序)如下图所示。保真度核矩阵随着量子比特数增大非对角元均值从0.572降至0.082,逐渐集中化为单位阵;而投影量子核矩阵仍保持清晰的类别块状结构。在本例的少样本分类任务上两种量子核均能达到约0.99以上的测试精度;论文中进一步表明,当编码维度继续增大或数据集结构更复杂时,保真度核的集中化会使其泛化性能显著下降,而投影量子核由于保留了局部结构信息,依然是有效的量子核设计方案。

.. image:: ./images/pqk_kernels.png

线路结构对可训练性的影响示例
================================================================

下面的例子使用 ``pyvqnet.qnn.vqc`` 变分量子线路接口验证了论文 `Structure makes quantum circuits trainable <https://arxiv.org/abs/2611.18378>`_ 中的核心结论:变分量子线路是否存在贫瘠高原,取决于线路本身的结构。

贫瘠高原现象指随着量子比特数与线路深度的增加,代价函数关于线路参数的梯度方差按指数规律衰减到零,使变分量子算法无法有效训练。该论文指出,最坏情况下的指数衰减来自无结构的随机深线路与全局代价函数的组合;而当线路保持结构化的浅层设计并配合局部代价函数时,参数梯度方差不会随规模指数消失,线路依然是可训练的。

本例构造两种变分量子线路并对比其参数梯度方差随量子比特数的变化:

- ``深层随机线路``: 深度随比特数线性增长(共 :math:`n` 层),每层为所有比特上的 ``RX``/``RY``/``RZ`` 旋转门加链式 ``CNOT`` 纠缠,代价函数取所有比特Z方向期望的平均值(全局代价)。足够深的随机参数初始化使线路接近随机酉变换,对应贫瘠高原的最坏情形;
- ``结构化浅层线路``: 固定2层砖块式结构,每层为各比特旋转门加近邻 ``CNOT`` 纠缠(偶数层连接(0,1),(2,3)...,奇数层连接(1,2),(3,4)...),代价函数仅取第0个比特的Z方向期望值(局部代价)。

对每种比特数(4至12),在30组随机参数初始化下通过VQNet自动微分计算代价函数对全部线路参数的梯度,统计梯度方差。以下代码实现两种线路以及梯度方差统计:

.. code-block::

    import numpy as np

    from pyvqnet.nn import Parameter
    from pyvqnet.tensor import QTensor
    from pyvqnet.qnn.vqc import QMachine, QModule, rx, ry, rz, cnot, MeasureAll
    from pyvqnet.utils import set_random_seed


    class DeepRandomQNN(QModule):
        """深层随机线路: 深度随比特数线性增长, 链式纠缠, 全局代价(所有Z期望的平均)."""

        def __init__(self, nq):
            super(DeepRandomQNN, self).__init__()
            self.qm = QMachine(nq)
            self.nq = nq
            self.nl = nq  # 深度 = 比特数, 随机参数下近似随机酉变换
            self.w = Parameter((self.nl, nq, 3))
            obs = [{"Z" + str(i): 1.0} for i in range(nq)]
            self.ma = MeasureAll(obs=obs)

        def forward(self):
            self.qm.reset_states(1)
            for l in range(self.nl):
                for q in range(self.nq):
                    rx(self.qm, q, self.w[l, q, 0])
                    ry(self.qm, q, self.w[l, q, 1])
                    rz(self.qm, q, self.w[l, q, 2])
                for q in range(self.nq - 1):
                    cnot(self.qm, [q, q + 1])
            z = self.ma(self.qm)      # (1, nq)
            return z.sum() / self.nq  # 全局代价


    class StructuredLocalQNN(QModule):
        """结构化浅层线路: 固定2层砖块式近邻纠缠, 局部代价(第0比特Z期望)."""

        def __init__(self, nq):
            super(StructuredLocalQNN, self).__init__()
            self.qm = QMachine(nq)
            self.nq = nq
            self.nl = 2
            self.w = Parameter((self.nl, nq, 3))
            self.ma = MeasureAll(obs=[{"Z0": 1.0}])

        def forward(self):
            self.qm.reset_states(1)
            for l in range(self.nl):
                for q in range(self.nq):
                    rx(self.qm, q, self.w[l, q, 0])
                    ry(self.qm, q, self.w[l, q, 1])
                    rz(self.qm, q, self.w[l, q, 2])
                # 砖块式近邻纠缠: 偶数层连(0,1),(2,3)...; 奇数层连(1,2),(3,4)...
                pairs = range(0, self.nq - 1, 2) if l % 2 == 0 else range(
                    1, self.nq - 1, 2)
                for q in pairs:
                    cnot(self.qm, [q, q + 1])
            return self.ma(self.qm)[0, 0]  # 局部代价

以下代码为梯度方差统计实验流程:

.. code-block::

    def grad_variance(model_fn, n_trials=30):
        """随机参数初始化下, 全部线路参数梯度的方差."""
        grads = []
        for t in range(n_trials):
            set_random_seed(1000 + t)
            model = model_fn()
            loss = model()
            loss.backward()
            g = np.array(model.w.grad.data)
            grads.append(g.ravel())
        return float(np.concatenate(grads).var())


    def main():
        print("nqubits  deep_random(global)  structured(local)")
        for nq in [4, 6, 8, 10, 12]:
            v_deep = grad_variance(lambda: DeepRandomQNN(nq))
            v_loc = grad_variance(lambda: StructuredLocalQNN(nq))
            print("%7d  %.3e  %.3e" % (nq, v_deep, v_loc))


    if __name__ == "__main__":
        main()
    """
    nqubits  deep_random(global)  structured(local)
          4  5.075e-03  4.013e-02
          6  1.214e-03  2.515e-02
          8  2.700e-04  1.888e-02
         10  5.898e-05  1.385e-02
         12  1.521e-05  1.314e-02
    """

运行上述代码,两种线路的参数梯度方差随量子比特数的变化如下图所示。深层随机线路配合全局代价时,梯度方差从 :math:`5.1\times 10^{-3}` 指数衰减到 :math:`1.5\times 10^{-5}` (约每增加一个比特衰减一半),呈现典型的贫瘠高原;而结构化浅层线路配合局部代价时,梯度方差始终保持在 :math:`10^{-2}` 量级,不随规模指数消失,两者在12比特时相差约3个数量级。这与论文的结论一致:在设计变分量子线路时,通过保持浅层结构化的线路设计与局部化的代价函数,可以避免贫瘠高原,保证线路的可训练性。

.. image:: ./images/trainability_structure.png

纠缠结构对变分量子分类器的影响示例
================================================================

下面的例子使用 ``pyvqnet.qnn.vqc`` 变分量子线路接口验证了论文 `Quantum Entanglement in Variational Quantum Classification for Breast Cancer Diagnosis <https://arxiv.org/abs/2609.34617>`_ 中的核心实验:在相同的数据集与训练配置下,对比变分量子分类器中不同纠缠拓扑结构对分类性能的影响。

量子线路中的纠缠结构决定了线路能够表达的经典数据关联类型。无纠缠的线路等价于各量子比特上独立的一维函数,无法表达特征之间的关联;线性链式纠缠只能传播近邻关联;环形纠缠额外闭合了首尾比特,使关联可以双向传播。该论文在威斯康星乳腺癌诊断数据集(WDBC)上使用相同 ``EfficientSU2`` 拟设、不同纠缠结构的线路进行训练,发现纠缠结构对分类精度具有显著影响。

本例使用 sklearn 的 WDBC 数据集(569条样本,30维特征),PCA降维到4维并归一化到 :math:`[0, \pi]` 后通过 ``RY`` 角度编码到4个量子比特;可变参数子线路由4层 ``RY``/``RZ`` 旋转门构成,层间分别使用无纠缠、线性链式纠缠 (:math:`(0,1),(1,2),(2,3)`) 与环形纠缠(线性链外加 :math:`(3,0)`)三种拓扑;测量第0个比特Z方向期望作为二分类输出,使用二元交叉熵与 ``Adam`` 训练30轮。以下代码运行需要额外安装 `scikit-learn`。

以下代码实现三种纠缠拓扑的变分量子分类器:

.. code-block::

    import numpy as np
    from sklearn.datasets import load_breast_cancer
    from sklearn.decomposition import PCA

    from pyvqnet.nn import Parameter
    from pyvqnet.optim.adam import Adam
    from pyvqnet.tensor import QTensor, tensor
    from pyvqnet.qnn.vqc import QMachine, QModule, ry, rz, cnot, MeasureAll
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_QUBITS = 4
    N_LAYERS = 4


    class EntangledVQC(QModule):
        """EfficientSU2风格线路: RY/RZ层 + 可选纠缠拓扑, 测量Z0作二分类输出."""

        def __init__(self, nq=N_QUBITS, nl=N_LAYERS, entanglement="linear"):
            super(EntangledVQC, self).__init__()
            self.qm = QMachine(nq)
            self.nq = nq
            self.nl = nl
            self.ent = entanglement
            self.w = Parameter((nl, nq, 2))
            self.ma = MeasureAll(obs=[{"Z0": 1.0}])

        def forward(self, x):
            self.qm.reset_states(x.shape[0])
            for i in range(self.nq):
                ry(self.qm, i, x[:, [i]])
            for l in range(self.nl):
                for q in range(self.nq):
                    ry(self.qm, q, self.w[l, q, 0])
                    rz(self.qm, q, self.w[l, q, 1])
                if self.ent == "linear":
                    for q in range(self.nq - 1):
                        cnot(self.qm, [q, q + 1])
                elif self.ent == "circular":
                    for q in range(self.nq - 1):
                        cnot(self.qm, [q, q + 1])
                    cnot(self.qm, [self.nq - 1, 0])
                # "none": 不加纠缠门
            return (self.ma(self.qm) + 1) / 2  # (batch,1) 概率

以下代码为数据载入与三种拓扑的对比训练流程:

.. code-block::

    def load_wbcd(n_components=N_QUBITS):
        data = load_breast_cancer()
        x = PCA(n_components=n_components,
                random_state=42).fit_transform(data.data)
        x = (x - x.min(0)) / (x.max(0) - x.min(0)) * np.pi
        y = data.target.reshape(-1, 1).astype(np.float32)
        idx = np.random.permutation(len(x))
        x, y = x[idx], y[idx]
        n = int(len(x) * 0.8)
        return (x[:n].astype(np.float32), y[:n]), (x[n:].astype(np.float32),
                                                   y[n:])


    def bce(y, p):
        eps = 1e-7
        p = tensor.clip(p, eps, 1.0 - eps)
        return -tensor.mean(y * tensor.log(p) + (1 - y) * tensor.log(1 - p))


    def accuracy(model, x, y):
        p = np.array(model(x).data)
        return float(np.mean((p.ravel() > 0.5) == (y.ravel() > 0.5)))


    def train(entanglement, epochs=30):
        (x_tr, y_tr), (x_te, y_te) = load_wbcd()
        model = EntangledVQC(entanglement=entanglement)
        opt = Adam(model.parameters(), lr=0.02)
        for ep in range(epochs):
            idx = np.random.permutation(len(x_tr))
            for i in range(0, len(x_tr), 32):
                xb, yb = x_tr[idx[i:i + 32]], y_tr[idx[i:i + 32]]
                opt.zero_grad()
                loss = bce(QTensor(yb), model(xb))
                loss.backward()
                opt.step()
        return accuracy(model, x_tr, y_tr), accuracy(model, x_te, y_te)


    def main():
        for ent in ["none", "linear", "circular"]:
            tr, te = train(ent)
            print("%-10s final: train %.3f  test %.3f" % (ent, tr, te))


    if __name__ == "__main__":
        main()
    """
    none       final: train 0.835  test 0.781
    linear     final: train 0.840  test 0.833
    circular   final: train 0.824  test 0.868
    """

运行上述代码,三种纠缠拓扑下的测试精度如下图所示。无纠缠线路的测试精度为0.781,加入线性链式纠缠后提升到0.833,环形纠缠进一步提升到0.868。纠缠结构使线路能够表达特征之间的关联,且更丰富的纠缠拓扑带来更高的分类精度,这与论文在WDBC数据集上的观察一致:变分量子分类器的纠缠结构是影响其分类性能的重要因素。

.. image:: ./images/wdbc_entanglement.png

量子核单类异常检测示例
================================================================

下面的例子使用 ``pyvqnet.qnn.vqc`` 接口实现了论文 `Reduced Cost Quantum Kernel Training <https://arxiv.org/abs/2610.04190>`_ 中量子核模型的一种资源高效的运行模式:单类(one-class)异常检测。

异常检测任务只提供正常样本的训练数据,目标是识别出与正常分布偏离的异常样本。量子核方法可以将样本编码为量子态,通过量子态之间的保真度度量样本相似度:正常样本与正常训练集的平均保真度高,偏离正常分布的样本平均保真度低。相比需要成对构造完整核矩阵并训练核参数的模式,单类评分只需计算测试样本到正常训练集的核值,无需任何参数训练。

本例构造二维双簇的正常数据分布与远离簇心的均匀分布异常样本;量子特征映射将输入特征通过 ``RY`` 角度编码到3个量子比特,重复3次编码并用 ``CNOT`` 纠缠以引入特征间的非线性关联;异常评分取 :math:`1 - \frac{1}{N}\sum_i K(x, x_i)`,其中 :math:`K` 为保真度核,并使用ROC曲线下面积(AUC)与固定误报率下的检出率评估检测效果。以下代码运行需要额外安装 `scikit-learn`。

以下代码实现量子特征映射与保真度核:

.. code-block::

    import numpy as np
    from sklearn.metrics import roc_auc_score

    from pyvqnet.qnn.vqc import QMachine, ry, cnot
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_QUBITS = 3
    N_REPEAT = 3


    class QuantumEncoder:
        """重复角度编码+纠缠的量子特征映射(固定, 免训练)."""

        def __init__(self, nq=N_QUBITS, rep=N_REPEAT):
            self.qm = QMachine(nq)
            self.nq = nq
            self.rep = rep

        def states(self, x):
            self.qm.reset_states(x.shape[0])
            for _ in range(self.rep):
                ry(self.qm, 0, x[:, [0]])
                ry(self.qm, 1, x[:, [1]])
                cnot(self.qm, [0, 1])
                cnot(self.qm, [1, 2 % self.nq])
            st = np.array(self.qm.states.data)
            return st.reshape(len(x), -1)


    def fidelity_kernel(s1, s2):
        # 保真度核: K(x,x') = |<psi(x)|psi(x')>|^2
        return np.abs(s1 @ np.conj(s2.T)) ** 2

以下代码为数据构造与单类异常评分、评估流程:

.. code-block::

    def make_data():
        # 正常样本: 两个高斯簇; 异常样本: 均匀散布且远离簇心
        rng = np.random.RandomState(0)
        normal = np.concatenate([
            rng.randn(120, 2) * 0.12 + np.array([0.3, 0.3]),
            rng.randn(120, 2) * 0.12 + np.array([0.7, 0.7]),
        ])
        anomalies = rng.uniform(0.0, 1.0, size=(40, 2))
        d1 = np.linalg.norm(anomalies - [0.3, 0.3], axis=1)
        d2 = np.linalg.norm(anomalies - [0.7, 0.7], axis=1)
        anomalies = anomalies[(d1 > 0.30) & (d2 > 0.30)][:30]
        return normal, anomalies


    def main():
        normal, anomalies = make_data()
        idx = np.random.permutation(len(normal))
        x_train = normal[idx[:160]]          # 单类训练集: 仅正常样本
        x_normal_te = normal[idx[160:]]      # 正常测试样本
        x_anom_te = anomalies                # 异常测试样本

        enc = QuantumEncoder()
        s_tr = enc.states((x_train * np.pi).astype(np.float32))
        s_norm = enc.states((x_normal_te * np.pi).astype(np.float32))
        s_anom = enc.states((x_anom_te * np.pi).astype(np.float32))

        # 异常评分: 1 - 与正常训练集的平均保真度
        def score(s):
            return 1.0 - fidelity_kernel(s, s_tr).mean(1)

        sc_norm, sc_anom = score(s_norm), score(s_anom)
        print("正常样本平均评分: %.4f  异常样本平均评分: %.4f" %
              (sc_norm.mean(), sc_anom.mean()))

        y_true = np.concatenate([np.zeros(len(sc_norm)), np.ones(len(sc_anom))])
        y_score = np.concatenate([sc_norm, sc_anom])
        auc = roc_auc_score(y_true, y_score)
        print("异常检测 AUC: %.3f" % auc)

        # 固定阈值(训练集评分95分位)下的检测表现
        thr = np.quantile(score(s_tr), 0.95)
        tpr = float(np.mean(sc_anom > thr))       # 异常检出率
        fpr = float(np.mean(sc_norm > thr))       # 正常误报率
        print("阈值(训练集95分位): TPR %.3f  FPR %.3f" % (tpr, fpr))


    if __name__ == "__main__":
        main()
    """
    正常样本平均评分: 0.6269  异常样本平均评分: 0.8270
    异常检测 AUC: 0.975
    阈值(训练集95分位): TPR 0.857  FPR 0.025
    """

运行上述代码,数据分布与异常评分分布如下图所示。正常测试样本的评分集中在0.63附近,异常样本的评分集中在0.83附近,两者分离明显,异常检测AUC达到0.975;以训练集评分95分位为阈值时,可在2.5%误报率下检出85.7%的异常样本。该示例无需训练任何量子参数,展示了量子核在单类异常检测这类资源受限场景下的应用方式。

.. image:: ./images/qad_anomaly.png

编码方式对表达能力的影响示例
================================================================

下面的例子使用 ``pyvqnet.qnn.vqc`` 接口演示了论文 `Overcoming the Representational Limitations of Amplitude Encoding for Quantum Neural Networks <https://arxiv.org/abs/2610.41824>`_ 讨论的振幅编码表达能力局限:振幅编码将 :math:`d` 维输入归一化为 :math:`\log_2 d` 个量子比特上的量子态振幅,归一化过程丢失了输入向量的范数信息;而角度编码将每个分量作为旋转门的角度,保留了完整的幅值信息。

本例构造类别完全由向量范数决定的合成数据:8维输入的方向分布两类相同,类0的范数为0.5,类1的范数为2.5。由于振幅编码会先将输入归一化为单位向量,两类数据编码后的量子态分布完全相同,任何后续线路都无法区分;角度重上传编码将8个分量作为 ``RY`` 角度,在线路中多次重复编码并与可变参数层间隔排列,范数信息直接体现在各分量的角度幅值中。两种模型使用相同数量的可变参数层数与训练配置。

以下代码实现两种编码的量子神经网络:

.. code-block::

    import numpy as np

    from pyvqnet.nn import Parameter
    from pyvqnet.optim.adam import Adam
    from pyvqnet.tensor import QTensor, tensor
    from pyvqnet.qnn.vqc import (QMachine, QModule, VQC_AmplitudeEmbedding, ry,
                                 rot, cnot, MeasureAll)
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)


    class AmplitudeVQC(QModule):
        """振幅编码: 8维输入归一化为3比特量子态的振幅, 丢失范数信息."""

        def __init__(self, nq=3, nl=6):
            super(AmplitudeVQC, self).__init__()
            self.qm = QMachine(nq)
            self.nq = nq
            self.nl = nl
            self.w = Parameter((nl, nq, 3))
            self.ma = MeasureAll(obs=[{"Z0": 1.0}])

        def forward(self, x):
            self.qm.reset_states(x.shape[0])
            VQC_AmplitudeEmbedding(x, self.qm)
            for l in range(self.nl):
                for q in range(self.nq):
                    rot(self.qm, q, self.w[l, q, :])
                for q in range(self.nq - 1):
                    cnot(self.qm, [q, q + 1])
            return (self.ma(self.qm) + 1) / 2


    class AngleReuploadVQC(QModule):
        """角度重上传编码: 8个特征作为RY角度重复编码到4个比特, 保留幅值信息."""

        def __init__(self, nq=4, nl=6, nfeat=8):
            super(AngleReuploadVQC, self).__init__()
            self.qm = QMachine(nq)
            self.nq = nq
            self.nl = nl
            self.nfeat = nfeat
            self.w = Parameter((nl, nq, 3))
            self.ma = MeasureAll(obs=[{"Z0": 1.0}])

        def forward(self, x):
            self.qm.reset_states(x.shape[0])
            # 将8个特征均匀分配到 nl+1 次上传中, 与可变参数层间隔排列
            n_upload = self.nl + 1
            ends = [int(np.ceil(self.nfeat * (t + 1) / n_upload))
                    for t in range(n_upload)]
            start = 0
            for l in range(n_upload):
                for i in range(start, min(ends[l], self.nfeat)):
                    ry(self.qm, i % self.nq, x[:, [i]])
                start = ends[l]
                if l < self.nl:
                    for q in range(self.nq):
                        rot(self.qm, q, self.w[l, q, :])
                    for q in range(self.nq - 1):
                        cnot(self.qm, [q, q + 1])
            return (self.ma(self.qm) + 1) / 2

以下代码为数据构造、两种编码模型的训练对比流程:

.. code-block::

    def make_norm_data(n_per_class=120, dim=8, seed=0):
        # 两类样本方向分布相同, 仅范数不同: 类0范数小, 类1范数大
        rng = np.random.RandomState(seed)
        v = rng.randn(2 * n_per_class, dim).astype(np.float32)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        y = (np.arange(2 * n_per_class) % 2).reshape(-1, 1).astype(np.float32)
        norms = np.where(y == 0, 0.5, 2.5).astype(np.float32)
        x = v * norms
        idx = rng.permutation(len(x))
        x, y = x[idx], y[idx]
        n = int(len(x) * 0.75)
        return (x[:n], y[:n]), (x[n:], y[n:])


    def bce(y, p):
        eps = 1e-7
        p = tensor.clip(p, eps, 1.0 - eps)
        return -tensor.mean(y * tensor.log(p) + (1 - y) * tensor.log(1 - p))


    def accuracy(model, x, y):
        p = np.array(model(x).data)
        return float(np.mean((p.ravel() > 0.5) == (y.ravel() > 0.5)))


    def train_model(model, tr, te, epochs=40, lr=0.05):
        opt = Adam(model.parameters(), lr=lr)
        x, y = tr
        for ep in range(epochs):
            idx = np.random.permutation(len(x))
            for i in range(0, len(x), 32):
                xb, yb = x[idx[i:i + 32]], y[idx[i:i + 32]]
                opt.zero_grad()
                loss = bce(QTensor(yb), model(xb))
                loss.backward()
                opt.step()
        return accuracy(model, tr[0], tr[1]), accuracy(model, te[0], te[1])


    def main():
        tr, te = make_norm_data()
        # 振幅编码直接使用原始8维向量(内部归一化);
        # 角度编码将各分量缩放到[-pi, pi]范围
        xmax = np.abs(tr[0]).max()
        tr_a = (tr[0] / xmax * np.pi).astype(np.float32)
        te_a = (te[0] / xmax * np.pi).astype(np.float32)

        set_random_seed(7)
        m1 = AmplitudeVQC()
        acc1 = train_model(m1, tr, te)
        print("振幅编码:     train %.3f  test %.3f" % acc1)

        set_random_seed(7)
        m2 = AngleReuploadVQC()
        acc2 = train_model(m2, (tr_a, tr[1]), (te_a, te[1]))
        print("角度重上传编码: train %.3f  test %.3f" % acc2)


    if __name__ == "__main__":
        main()
    """
    振幅编码:     train 0.694  test 0.417
    角度重上传编码: train 0.961  test 0.917
    """

运行上述代码,数据分布与两种编码的测试精度如下图所示。振幅编码模型在范数决定的分类任务上测试精度仅0.417,接近随机猜测:归一化后两类数据的量子态分布完全相同,分类信息在线路之前已经丢失;角度重上传编码模型达到0.917的测试精度,范数信息通过各分量的角度幅值得到保留。该示例说明了编码方式对量子神经网络表达能力的决定性影响:振幅编码以 :math:`\log_2 d` 个比特编码 :math:`d` 维数据非常节省量子比特,但其归一化操作限制了可表达函数的类型,在选择数据编码方式时需要在比特开销与表达能力之间权衡。

.. image:: ./images/encoding_limits.png

量子孪生网络示例
================================================================

孪生网络(siamese network)用同一组参数的编码器处理两个输入,以输出的距离度量输入间的相似性,常用于验证(判断两个样本是否同类)与少样本学习。论文 `Local Cost Observable Circuits for Loss Signal Supervision in Quantum Siamese Networks <https://arxiv.org/abs/2612.25171>`_ 将这一结构引入量子机器学习:两个输入共享同一条变分量子线路编码器,以逐层局部可观测量监督嵌入距离,参数量不随任务对数增加。

本例实现量子孪生网络的基本形态:2维特征经 ``RY`` 门角度编码后,通过3层可训练旋转门与链式 ``CNOT`` 纠缠层,逐层记录各量子比特的 ``Z`` 期望作为12维嵌入;两个输入共用同一组参数,嵌入间的欧氏距离即为不相似度。训练采用对比损失:同类样本对的距离被拉近,异类样本对的距离被推到间隔之外。

以下代码实现共享量子编码器:

.. code-block::

    import numpy as np

    from pyvqnet.nn import Parameter
    from pyvqnet.optim.adam import Adam
    from pyvqnet.tensor import QTensor, tensor
    from pyvqnet.qnn.vqc import QMachine, QModule, ry, rot, cnot, MeasureAll
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_QUBITS = 4
    N_LAYERS = 3


    class SiameseEncoder(QModule):
        """共享量子编码器: 2维特征角度编码, 3层可训练旋转+链式CNOT.

        嵌入取逐层各比特的Z期望(局部可观代价监督), 共12维.
        两个输入共用同一组参数, 输出间的欧氏距离即不相似度.
        """

        def __init__(self):
            super(SiameseEncoder, self).__init__()
            self.qm = QMachine(N_QUBITS)
            self.w = Parameter((N_LAYERS, N_QUBITS, 3))
            self.ma = MeasureAll(obs=[{"Z" + str(i): 1.0} for i in range(N_QUBITS)])

        def forward(self, x):
            self.qm.reset_states(x.shape[0])
            ry(self.qm, 0, x[:, [0]])
            ry(self.qm, 1, x[:, [1]])
            feats = []
            for l in range(N_LAYERS):
                for q in range(N_QUBITS):
                    rot(self.qm, q, self.w[l, q, :])
                for q in range(N_QUBITS - 1):
                    cnot(self.qm, [q, q + 1])
                feats.append(self.ma(self.qm))
            return tensor.concatenate(feats, 1)

以下代码构造样本对数据并用对比损失训练孪生编码器,再以嵌入距离完成验证:

.. code-block::

    def make_clusters(n_per_class=90, seed=0):
        rng = np.random.RandomState(seed)
        a = np.clip(rng.randn(n_per_class, 2) * 0.10 + [0.35, 0.35], 0, 1)
        b = np.clip(rng.randn(n_per_class, 2) * 0.10 + [0.65, 0.65], 0, 1)
        return a.astype(np.float32), b.astype(np.float32)


    def make_pairs(xa, xb, n_pairs, rng):
        i = rng.randint(0, len(xa), n_pairs)
        same = rng.rand(n_pairs) < 0.5
        x2 = np.where(same[:, None], xa[rng.randint(0, len(xa), n_pairs)], xb[i])
        return xa[i], x2, same.astype(np.float32)


    def pair_loss(z1, z2, y, margin=2.0):
        """对比损失: 同类拉近嵌入距离, 异类推离到间隔margin以上."""
        d = tensor.sum((z1 - z2) * (z1 - z2), 1)
        hinge = tensor.relu(margin - d)
        return tensor.mean(y * d * d + (1 - y) * hinge * hinge)


    def embed_dist(model, x1, x2):
        z = model(tensor.concatenate([QTensor(x1), QTensor(x2)], 0))
        n = len(x1)
        dz = z[:n] - z[n:]
        return np.array((dz * dz).data).sum(1)


    def main():
        rng = np.random.RandomState(1)
        xa, xb = make_clusters()
        tr1, tr2, ytr = make_pairs(xa[:60], xb[:60], 60, rng)
        thr1, thr2, ythr = make_pairs(xa[:60], xb[:60], 40, rng)  # 阈值校准对
        te1, te2, yte = make_pairs(xa[60:], xb[60:], 400, rng)

        model = SiameseEncoder()
        opt = Adam(model.parameters(), lr=0.05)
        for ep in range(40):
            idx = np.random.permutation(len(ytr))
            for i in range(0, len(ytr), 12):
                b = idx[i:i + 12]
                xb_ = np.concatenate([tr1[b], tr2[b]], 0)
                opt.zero_grad()
                z = model(QTensor(xb_))
                n = len(b)
                loss = pair_loss(z[:n], z[n:], QTensor(ytr[b]))
                loss.backward()
                opt.step()
            if (ep + 1) % 20 == 0:
                print("epoch %2d  对比损失 %.4f" % (ep + 1, float(np.array(loss.data))))

        # 验证阈值取校准对上的最优分位
        d_thr = embed_dist(model, thr1, thr2)
        cand = np.quantile(d_thr, np.linspace(0.1, 0.9, 17))
        thr = max((np.mean((d_thr < t) == (ythr > 0.5)), t) for t in cand)[1]

        d_tr = embed_dist(model, tr1, tr2)
        d_te = embed_dist(model, te1, te2)
        acc_tr = float(np.mean((d_tr < thr) == (ytr > 0.5)))
        acc_te = float(np.mean((d_te < thr) == (yte > 0.5)))
        print("阈值 %.3f  训练对精度 %.3f  测试对精度 %.3f" % (thr, acc_tr, acc_te))
        print("同类平均距离 %.3f  异类平均距离 %.3f" %
              (d_te[yte > 0.5].mean(), d_te[yte < 0.5].mean()))


    if __name__ == "__main__":
        main()
    """
    epoch 20  对比损失 0.3409
    epoch 40  对比损失 0.4194
    阈值 0.425  训练对精度 0.933  测试对精度 0.922
    同类平均距离 0.117  异类平均距离 1.009
    """

运行上述代码,训练后测试样本对的嵌入距离分布如下图所示:同类对的距离集中在0.12附近,异类对的距离在1.0左右,两类分布在判定阈值两侧清晰分开,测试验证精度0.922。该结构只训练一个共享编码器,参数量与输入对的组织方式无关;配合逐层局部可观测量作嵌入,监督信号同时来自线路的中间层与读出层,是量子模型做度量学习的基本形态。

.. image:: ./images/siamese_verify.png

测量体阶数与特征交互学习示例
================================================================

机器学习任务的标签常常取决于多个输入特征的联合取值,而量子模型中这类信息由纠缠比特的关联携带。论文 `QOrder: Benchmarking classical and quantum learning of feature interactions by varying measurement body order <https://arxiv.org/abs/2612.21357>`_ 构造了一组合成任务:固定一条随机量子教师线路,通过改变测量项包含的比特数(测量体阶数)生成标签,体阶数越大,目标函数的Fourier谱越偏向高阶,特征交互越复杂。

本例在6比特布尔输入上复现该构造:教师线路为角度编码加3层固定随机旋转与链式 ``CNOT``,标签取 :math:`k` 体 ``Z`` 串期望的符号, :math:`k=1,2,3` 分别测量 ``Z0`` 、 ``Z0Z1`` 与 ``Z1Z2Z4``。对标签做Walsh-Hadamard变换可见, :math:`k=1,2,3` 的目标函数分别集中在1、2、3阶Fourier分量上,对应1、2、3个特征之间的交互。学习者为经典线性模型与结构相同的学生量子线路(角度编码+3层可训练旋转,可选链式 ``CNOT``,读出第0比特 ``Z`` 期望):无纠缠时第0比特的状态只受第0个特征影响,纠缠门把其余特征的信息传递到读出比特。

以下代码实现教师线路、Walsh谱分析与学生量子线路:

.. code-block::

    import numpy as np

    from pyvqnet.nn import Parameter
    from pyvqnet.optim.adam import Adam
    from pyvqnet.tensor import QTensor, tensor
    from pyvqnet.qnn.vqc import QMachine, QModule, ry, rz, rot, cnot, MeasureAll
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_QUBITS = 6
    X_ALL = np.array([[int(b) for b in format(i, "0%db" % N_QUBITS)]
                      for i in range(2 ** N_QUBITS)], dtype=np.float32)


    def fwht(f):
        """快速Walsh-Hadamard变换(布尔立方体上的Fourier变换)."""
        a = np.asarray(f, dtype=float).copy()
        h = 1
        while h < len(a):
            for i in range(0, len(a), h * 2):
                for j in range(i, i + h):
                    u, v = a[j], a[j + h]
                    a[j], a[j + h] = u + v, u - v
            h *= 2
        return a / len(a)


    def walsh_by_degree(y):
        """标签函数的Walsh谱质量按阶数(交互阶数)分布."""
        p = np.abs(fwht(2 * y - 1)) ** 2
        p = p / p.sum()
        degs = np.array([bin(i).count("1") for i in range(2 ** N_QUBITS)])
        return np.array([p[degs == d].sum() for d in range(4)])


    MEAS_POS = [[0], [0, 1], [1, 2, 4]]    # k=1/2/3 任务的测量项比特位置


    def teacher_labels(k):
        """固定教师线路(seed 6): 角度编码+3层随机旋转+链式CNOT, 测k体Z串."""
        rng = np.random.RandomState(6)
        qm = QMachine(N_QUBITS)
        qm.reset_states(2 ** N_QUBITS)
        for i in range(N_QUBITS):
            ry(qm, i, X_ALL[:, [i]] * np.pi)
        th = rng.uniform(0, 2 * np.pi, (3, N_QUBITS, 2)).astype(np.float32)
        for l in range(3):
            for q in range(N_QUBITS):
                ry(qm, q, np.full((2 ** N_QUBITS, 1), th[l, q, 0]))
                rz(qm, q, np.full((2 ** N_QUBITS, 1), th[l, q, 1]))
            for q in range(N_QUBITS - 1):
                cnot(qm, [q, q + 1])
        obs = {"Z" + str(i): 1.0 for i in MEAS_POS[k - 1]}
        ev = np.array(MeasureAll(obs=obs)(qm).data).ravel()
        return (ev > 0).astype(np.float32)


    class StudentQNN(QModule):
        """学生: 角度编码+3层可训练旋转(可选链式CNOT), 读出第0比特Z期望.

        无纠缠时第0比特只受x_0影响, 无法表达多特征交互;
        纠缠门把其余特征信息传递到读出比特.
        """

        def __init__(self, ent=True):
            super(StudentQNN, self).__init__()
            self.qm = QMachine(N_QUBITS)
            self.ent = ent
            self.w = Parameter((3, N_QUBITS, 3))
            self.ma = MeasureAll(obs=[{"Z0": 1.0}])

        def forward(self, x):
            self.qm.reset_states(x.shape[0])
            for i in range(N_QUBITS):
                ry(self.qm, i, x[:, [i]] * np.pi)
            for l in range(3):
                for q in range(N_QUBITS):
                    rot(self.qm, q, self.w[l, q, :])
                if self.ent:
                    for q in range(N_QUBITS - 1):
                        cnot(self.qm, [q, q + 1])
            return (self.ma(self.qm) + 1) / 2

以下代码对比三种学习者在不同体阶数任务上的测试精度(64个输入取40个训练):

.. code-block::

    def bce(y, p):
        eps = 1e-7
        p = tensor.clip(p, eps, 1 - eps)
        return -tensor.mean(y * tensor.log(p) + (1 - y) * tensor.log(1 - p))


    def train_student(ent, x, y, epochs=300, lr=0.1):
        model = StudentQNN(ent=ent)
        opt = Adam(model.parameters(), lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            loss = bce(QTensor(y.reshape(-1, 1)), model(QTensor(x)))
            loss.backward()
            opt.step()
        return model


    def eval_model(model, x, y):
        p = np.array(model(QTensor(x)).data).ravel()
        return float(np.mean((p > 0.5) == (y > 0.5)))


    def linear_baseline(x_tr, y_tr, x_te, y_te):
        A = np.concatenate([x_tr, np.ones((len(x_tr), 1))], 1)
        w = np.linalg.lstsq(A, 2 * y_tr - 1, rcond=None)[0]
        B = np.concatenate([x_te, np.ones((len(x_te), 1))], 1)
        return float(np.mean((B @ w > 0) == (y_te > 0.5)))


    def main():
        results = {}
        for k in [1, 2, 3]:
            y = teacher_labels(k)
            mass = walsh_by_degree(y)
            print("k=%d 目标Walsh谱(0-3阶): %s" % (k, " ".join("%.2f" % m for m in mass)))
            accs = {"线性": [], "量子无纠缠": [], "量子纠缠": []}
            for s in range(4):
                idx = np.random.RandomState(100 + s).permutation(2 ** N_QUBITS)
                tr, te = idx[:40], idx[40:]
                accs["线性"].append(linear_baseline(X_ALL[tr], y[tr], X_ALL[te], y[te]))
                for ent, key in [(False, "量子无纠缠"), (True, "量子纠缠")]:
                    set_random_seed(200 + 10 * s + ent)
                    np.random.seed(200 + 10 * s + ent)
                    m = train_student(ent, X_ALL[tr], y[tr])
                    accs[key].append(eval_model(m, X_ALL[te], y[te]))
            results[k] = {key: float(np.mean(v)) for key, v in accs.items()}
            print("   测试精度: " + "  ".join("%s %.3f" % (key, np.mean(v))
                                             for key, v in accs.items()))


    if __name__ == "__main__":
        main()
    """
    k=1 目标Walsh谱(0-3阶): 0.00 1.00 0.00 0.00
       测试精度: 线性 1.000  量子无纠缠 1.000  量子纠缠 1.000
    k=2 目标Walsh谱(0-3阶): 0.00 0.50 0.50 0.00
       测试精度: 线性 0.625  量子无纠缠 0.750  量子纠缠 0.927
    k=3 目标Walsh谱(0-3阶): 0.01 0.14 0.50 0.25
       测试精度: 线性 0.500  量子无纠缠 0.521  量子纠缠 0.802
    """

运行上述代码,目标函数的Walsh谱与三种学习者的精度如下图所示。 :math:`k=1` 时标签是单个特征的函数,三种学习者都达到1.0的测试精度; :math:`k=2` 时目标函数一半质量在2阶分量上,线性模型降到0.625,无纠缠量子线路靠剩下的1阶成分达到0.750,纠缠量子线路0.927; :math:`k=3` 时谱质量进一步向2、3阶移动,线性模型与无纠缠线路都跌到随机水平附近(0.500/0.521),纠缠线路仍保持0.802。纠缠门把其余特征的信息传递到读出比特,是量子线路表达特征交互的关键资源;测量体阶数越高,目标函数的高阶分量越多,缺乏相应表达能力的模型退化得越严重。

.. image:: ./images/qorder_interact.png

对称化编码与不变性学习示例
================================================================

许多学习任务的标签具有对称性:图像旋转或翻转后类别不变。把这种对称性显式写进模型,可以在不增加训练数据的情况下缩小假设空间。论文 `Fourier Symmetrization for Geometric Quantum Machine Learning <https://arxiv.org/abs/2610.01874>`_ 从Fourier表示出发证明:对量子模型在群作用上取平均(对称化)等价于把频率谱按群的轨道求和,能显著降低模型函数的方差;论文 `Invariance can prevent overfitting and shortcut learning in Quantum Neural Networks <https://arxiv.org/abs/2611.14368>`_ 在受控实验中进一步表明,不变性可以防止量子神经网络过拟合与捷径学习。

本例用4维输入模拟 :math:`2\times 2` 图像的四个像素,标签由像素之和的符号给出,对 :math:`2\times 2` 网格的旋转反射群(共8个元素)不变。对称化量子模型对输入的8个特征置换分别前向计算后取平均,保证输出严格不变;普通模型直接编码原始特征。两种模型线路结构与参数量完全相同。

以下代码实现普通与对称化两种量子分类器:

.. code-block::

    import numpy as np

    from pyvqnet.nn import Parameter
    from pyvqnet.optim.adam import Adam
    from pyvqnet.tensor import QTensor, tensor
    from pyvqnet.qnn.vqc import QMachine, QModule, ry, rot, cnot, MeasureAll
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_QUBITS = 4
    N_LAYERS = 2
    ANGLE = 1.5707963   # 特征[-1,1]映射到RY角度[-pi/2,pi/2]


    def d4_perms():
        """2x2网格D4群的8个作用, 表示为特征下标置换."""
        pos = np.array([(r, c) for r in (0, 1) for c in (0, 1)])
        perms = []
        for flip in [False, True]:
            for rot_k in range(4):
                p = pos.copy()
                if flip:
                    p = p[:, ::-1]
                for _ in range(rot_k):
                    p = np.stack([-p[:, 1], p[:, 0]], 1)
                newpos = (p - p.min(0)) % 2
                idx = [int(np.where((newpos == t).all(1))[0][0]) for t in pos]
                perms.append(idx)
        uniq = sorted({tuple(p) for p in perms})
        return [list(p) for p in uniq]


    PERMS = d4_perms()


    class PlainQNN(QModule):
        """角度编码 + 2层可训练旋转 + 链式CNOT, 读出Z0."""

        def __init__(self):
            super(PlainQNN, self).__init__()
            self.qm = QMachine(N_QUBITS)
            self.w = Parameter((N_LAYERS, N_QUBITS, 3))
            self.ma = MeasureAll(obs=[{"Z0": 1.0}])

        def forward_one(self, x):
            self.qm.reset_states(x.shape[0])
            for i in range(N_QUBITS):
                ry(self.qm, i, x[:, [i]] * ANGLE)
            for l in range(N_LAYERS):
                for q in range(N_QUBITS):
                    rot(self.qm, q, self.w[l, q, :])
                for q in range(N_QUBITS - 1):
                    cnot(self.qm, [q, q + 1])
            return (self.ma(self.qm) + 1) / 2

        def forward(self, x):
            return self.forward_one(x)


    class SymQNN(PlainQNN):
        """D4对称化: 对8个特征置换的输出取平均(群平均)."""

        def forward(self, x):
            outs = [self.forward_one(x[:, p]) for p in PERMS]
            out = outs[0]
            for o in outs[1:]:
                out = out + o
            return out / 8.0

以下代码构造数据并对比两种模型:场景一在训练集中注入与标签相关的捷径特征,测试集不含;场景二在干净数据上扫描训练样本数:

.. code-block::

    def make_data(n, rng, shortcut=0.0):
        x = rng.uniform(-1, 1, (n, 4)).astype(np.float32)
        y = (x.sum(1) > 0).astype(np.float32).reshape(-1, 1)
        if shortcut > 0:
            # 训练时第0特征叠加类别偏移, 形成捷径特征
            x = x + (2 * y - 1) * shortcut * \
                np.array([1, 0, 0, 0], dtype=np.float32)
        ang = (x * ANGLE).astype(np.float32)
        return ang, y


    def bce(y, p):
        eps = 1e-7
        p = tensor.clip(p, eps, 1 - eps)
        return -tensor.mean(y * tensor.log(p) + (1 - y) * tensor.log(1 - p))


    def acc(model, x, y):
        p = np.array(model(QTensor(x)).data)
        return float(np.mean((p.ravel() > 0.5) == (y.ravel() > 0.5)))


    def train(model, x, y, epochs=60, lr=0.05):
        opt = Adam(model.parameters(), lr=lr)
        for _ in range(epochs):
            idx = np.random.permutation(len(y))
            for i in range(0, len(y), 32):
                b = idx[i:i + 32]
                opt.zero_grad()
                loss = bce(QTensor(y[b]), model(QTensor(x[b])))
                loss.backward()
                opt.step()
        return model


    def main():
        rng = np.random.RandomState(0)
        # 场景一: 捷径学习 — 训练集第0特征含类别偏移, 测试集干净
        xtr, ytr = make_data(60, rng, shortcut=0.5)
        xte, yte = make_data(400, np.random.RandomState(1), shortcut=0.0)
        for cls, name in [(PlainQNN, "普通QNN"), (SymQNN, "D4对称化QNN")]:
            set_random_seed(7)
            np.random.seed(7)
            model = train(cls(), xtr, ytr)
            print("%s: train %.3f  干净测试 %.3f" %
                  (name, acc(model, xtr, ytr), acc(model, xte, yte)))
        # 场景二: 样本效率 — 干净训练集, 扫训练规模
        xall, yall = make_data(600, np.random.RandomState(2), shortcut=0.0)
        xte2, yte2 = xall[400:], yall[400:]
        print("样本效率(测试精度):")
        for n in [16, 32, 64, 128]:
            row = []
            for cls, name in [(PlainQNN, "普通"), (SymQNN, "对称化")]:
                accs = []
                for s in range(3):
                    set_random_seed(80 + s)
                    np.random.seed(80 + s)
                    model = train(cls(), xall[s * 100:s * 100 + n],
                                  yall[s * 100:s * 100 + n], epochs=50)
                    accs.append(acc(model, xte2, yte2))
                row.append("%s %.3f" % (name, np.mean(accs)))
            print("  n=%3d: %s" % (n, "  ".join(row)))


    if __name__ == "__main__":
        main()
    """
    普通QNN: train 0.817  干净测试 0.672
    D4对称化QNN: train 0.867  干净测试 0.880
    样本效率(测试精度):
      n= 16: 普通 0.620  对称化 0.892
      n= 32: 普通 0.658  对称化 0.908
      n= 64: 普通 0.695  对称化 0.907
      n=128: 普通 0.705  对称化 0.905
    """

运行上述代码,两个场景的结果如下图所示。捷径学习场景中,普通模型借助捷径特征把训练精度做到0.817,但在不含捷径的测试集上掉到0.672;对称化模型对特征置换取平均,无法区分像素位置,捷径特征被结构排除,测试精度0.880。样本效率场景中,对称化模型在16个训练样本时即达到0.892,且随样本数增加保持稳定;普通模型从0.620缓慢爬升,128个样本时仍落后约0.2。群平均以8倍的前向计算为代价,把标签的对称性转化为归纳偏置,这与对称化降低量子模型函数方差的 Fourier 分析一致。

.. image:: ./images/sym_invariance.png

量子极端学习机生成模型示例
================================================================

量子储备池计算与量子极端学习机(QELM)使用固定(免训练)的量子系统产生特征,学习只发生在线性经典读出上:既不对量子线路求梯度,也不存在贫瘠高原问题。论文 `Generative Models using Multi-layer Quantum Extreme Learning Machines <https://arxiv.org/abs/2611.20139>`_ 把这一范式用于生成建模:标量潜变量经过固定随机多层线路变换为可观测量特征,再由线性读出映射到数据空间。

本例实现QELM生成模型:潜变量 :math:`z` 经3层 :math:`RY(a\cdot z+b)` 门与链式 ``CNOT`` 组成的固定随机线路编码到6个量子比特,测量6个单比特 ``Z`` 期望与5个近邻 ``ZZ`` 期望共11维特征;线性读出用岭回归闭式求解,把潜变量分布映射到目标分布。一维生成任务中潜变量与目标样本按分位数配对,线性读出学习的是目标分布的分位数函数;生成时从均匀分布采样 :math:`z` 即得到目标分布的样本。

以下代码实现固定量子特征映射与线性读出:

.. code-block::

    import numpy as np

    from pyvqnet.qnn.vqc import QMachine, ry, cnot, MeasureAll
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_QUBITS = 6


    class FixedQELM:
        """固定量子特征映射: 潜变量z经R层RY(a*z+b)+链式CNOT, 测Z与ZZ可观测量."""

        def __init__(self, n_layers=3, seed=3, pairs=True):
            rng = np.random.RandomState(seed)
            self.a = rng.uniform(0.5, 2.0, (n_layers, N_QUBITS)).astype(np.float32)
            self.b = rng.uniform(0, 2 * np.pi, (n_layers, N_QUBITS)).astype(np.float32)
            self.nl = n_layers
            obs = [{"Z" + str(i): 1.0} for i in range(N_QUBITS)]
            if pairs:
                obs += [{"Z%d Z%d" % (i, i + 1): 1.0} for i in range(N_QUBITS - 1)]
            self.qm = QMachine(N_QUBITS)
            self.ma = MeasureAll(obs=obs)

        def features(self, z):
            z = z.astype(np.float32).reshape(-1, 1)
            self.qm.reset_states(len(z))
            for l in range(self.nl):
                for q in range(N_QUBITS):
                    ry(self.qm, q, z * self.a[l, q] + self.b[l, q])
                for q in range(N_QUBITS - 1):
                    cnot(self.qm, [q, q + 1])
            return np.array(self.ma(self.qm).data)


    def ridge_fit(phi, y, lam=1e-4):
        """岭回归闭式解: 线性读出唯一的可训练部分."""
        A = np.concatenate([phi, np.ones((len(phi), 1))], 1)
        reg = lam * np.eye(A.shape[1])
        reg[-1, -1] = 0
        return np.linalg.solve(A.T @ A + reg, A.T @ y)


    def energy_distance_1d(x, y):
        """一维能量距离: 生成分布与目标分布的距离度量."""
        return float(2 * np.abs(x[:, None] - y[None]).mean()
                     - np.abs(x[:, None] - x[None]).mean()
                     - np.abs(y[:, None] - y[None]).mean())

以下代码构造三峰目标分布,对比不同丰富度的量子特征对生成质量的影响:

.. code-block::

    def target_data(n, rng):
        """一维三峰混合高斯分布, 裁剪到[-1,1]."""
        centers = np.array([-0.6, 0.0, 0.65])
        comp = rng.choice(3, n, p=[0.3, 0.4, 0.3])
        x = centers[comp] + rng.normal(0, 0.08, n)
        return np.clip(x, -1, 1).astype(np.float32)


    def main():
        rng = np.random.RandomState(0)
        y_tr = target_data(800, rng)
        y_te = target_data(400, rng)
        # 分位数配对: 潜变量取目标样本的秩, 线性读出学习分位数函数
        rank = np.argsort(np.argsort(y_tr))
        z_tr = (rank / 800 * 2 * np.pi).astype(np.float32)
        for nl, pairs, name in [(1, False, "1层 仅Z   (6特征)"),
                                (2, False, "2层 仅Z   (6特征)"),
                                (3, False, "3层 仅Z   (6特征)"),
                                (3, True, "3层 Z+ZZ  (11特征)")]:
            elm = FixedQELM(n_layers=nl, pairs=pairs)
            phi = elm.features(z_tr)
            W = ridge_fit(phi, y_tr)
            z_gen = rng.uniform(0, 2 * np.pi, 800)
            gen = (np.concatenate([elm.features(z_gen), np.ones((800, 1))], 1)
                   @ W).ravel()
            print("%s: 能量距离 %.3f  生成std %.3f 目标std %.3f" %
                  (name, energy_distance_1d(gen, y_te), gen.std(), y_te.std()))


    if __name__ == "__main__":
        main()
    """
    1层 仅Z   (6特征): 能量距离 0.065  生成std 0.291 目标std 0.496
    2层 仅Z   (6特征): 能量距离 0.032  生成std 0.387 目标std 0.496
    3层 仅Z   (6特征): 能量距离 0.038  生成std 0.400 目标std 0.496
    3层 Z+ZZ  (11特征): 能量距离 0.003  生成std 0.493 目标std 0.496
    """

运行上述代码,生成分布与目标分布的对比如下图所示。特征丰富度直接决定生成质量:1层仅单比特 ``Z`` 特征时,读出函数过于平滑,生成分布的方差只有0.291,三峰结构被抹平;加入多层与近邻 ``ZZ`` 关联特征后,能量距离从0.065降到0.003,生成样本的标准差0.493与目标0.496几乎一致。整个训练过程只包含一次6比特量子线路的特征提取与一次线性方程组求解,不经过任何量子梯度。

.. image:: ./images/qelm_generate.png

量子图卷积网络示例
================================================================

图结构数据的节点分类通常依靠邻居信息聚合(图卷积)。论文 `Quantum Graph Convolutional Networks: Implementation and Trainability Analysis <https://arxiv.org/abs/2609.19983>`_ 在简化图卷积(SGC)框架下用量子分类器替换经典线性层,评估了量子图卷积网络的实现与训练行为。其核心流程是:先在经典侧完成 :math:`K` 跳邻居聚合,再把聚合后的节点特征送入量子线路分类。

本例在两类随机块模型(SBM)图上复现该流程:每个节点的原始2维特征噪声较大(标准差0.30,单节点几乎不可分),邻居聚合相当于对图做低通滤波,同类节点的特征被平滑到一起;聚合后的特征经 ``RY`` 角度编码进入3层可训练旋转+链式 ``CNOT`` 的量子分类器,读出第0比特 ``Z`` 期望完成二分类。

以下代码实现SBM数据、邻居聚合与量子节点分类器:

.. code-block::

    import numpy as np

    from pyvqnet.nn import Parameter
    from pyvqnet.optim.adam import Adam
    from pyvqnet.tensor import QTensor, tensor
    from pyvqnet.qnn.vqc import QMachine, QModule, ry, rot, cnot, MeasureAll
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_QUBITS = 4
    N_LAYERS = 3


    class VQCNodeClassifier(QModule):
        """节点特征 -> 角度编码 + 3层可训练旋转(可选链式CNOT) -> Z0读出."""

        def __init__(self, ent=True):
            super(VQCNodeClassifier, self).__init__()
            self.qm = QMachine(N_QUBITS)
            self.ent = ent
            self.w = Parameter((N_LAYERS, N_QUBITS, 3))
            self.ma = MeasureAll(obs=[{"Z0": 1.0}])

        def forward(self, x):
            self.qm.reset_states(x.shape[0])
            ry(self.qm, 0, x[:, [0]])
            ry(self.qm, 1, x[:, [1]])
            for l in range(N_LAYERS):
                for q in range(N_QUBITS):
                    rot(self.qm, q, self.w[l, q, :])
                if self.ent:
                    for q in range(N_QUBITS - 1):
                        cnot(self.qm, [q, q + 1])
            return (self.ma(self.qm) + 1) / 2


    def make_sbm(n_per=25, p_in=0.5, p_out=0.05, seed=0):
        """两类随机块模型图: 社区0/1各25节点, 2维高斯节点特征(噪声较大)."""
        rng = np.random.RandomState(seed)
        n = 2 * n_per
        y = np.concatenate([np.zeros(n_per), np.ones(n_per)])
        means = np.array([[0.35, 0.35], [0.65, 0.65]])
        x = means[y.astype(int)] + rng.normal(0, 0.30, (n, 2))
        x = np.clip(x, 0, 1)
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                p = p_in if y[i] == y[j] else p_out
                if rng.rand() < p:
                    A[i, j] = A[j, i] = 1
        return x.astype(np.float32), y.astype(np.float32), A


    def propagate(x, A, k):
        """SGC式K跳聚合: X <- norm(A+I)^K X, 再缩放到[0,pi]."""
        Ahat = A + np.eye(len(A))
        d = Ahat.sum(1)
        D = np.diag(1.0 / np.sqrt(d))
        Ak = D @ Ahat @ D
        Xk = x
        for _ in range(k):
            Xk = Ak @ Xk
        Xk = (Xk - Xk.min(0)) / (Xk.max(0) - Xk.min(0)) * np.pi
        return Xk.astype(np.float32)

以下代码对比不同聚合跳数下经典线性基线与两种量子分类器的节点分类精度:

.. code-block::

    def bce(y, p):
        eps = 1e-7
        p = tensor.clip(p, eps, 1 - eps)
        return -tensor.mean(y * tensor.log(p) + (1 - y) * tensor.log(1 - p))


    def train_q(ent, x, y, epochs=60, lr=0.05):
        model = VQCNodeClassifier(ent=ent)
        opt = Adam(model.parameters(), lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            loss = bce(QTensor(y.reshape(-1, 1)), model(QTensor(x)))
            loss.backward()
            opt.step()
        return model


    def acc_q(model, x, y):
        p = np.array(model(QTensor(x)).data).ravel()
        return float(np.mean((p > 0.5) == (y > 0.5)))


    def logreg(x_tr, y_tr, x_te, y_te):
        A = np.concatenate([x_tr, np.ones((len(x_tr), 1))], 1)
        w = np.linalg.lstsq(A, 2 * y_tr - 1, rcond=None)[0]
        B = np.concatenate([x_te, np.ones((len(x_te), 1))], 1)
        return float(np.mean((B @ w > 0) == (y_te > 0.5)))


    def main():
        x, y, A = make_sbm()
        res = {(k, m): [] for k in [0, 1, 2]
               for m in ["经典logreg", "量子(无纠缠)", "量子(链式纠缠)"]}
        for s in range(3):
            set_random_seed(10 + s)
            np.random.seed(10 + s)
            idx = np.random.permutation(len(y))
            tr, te = idx[:25], idx[25:]
            for k in [0, 1, 2]:
                xk = propagate(x, A, k)
                res[(k, "经典logreg")].append(logreg(xk[tr], y[tr], xk[te], y[te]))
                for ent, mname in [(False, "量子(无纠缠)"), (True, "量子(链式纠缠)")]:
                    set_random_seed(20 + s)
                    np.random.seed(20 + s)
                    model = train_q(ent, xk[tr], y[tr])
                    res[(k, mname)].append(acc_q(model, xk[te], y[te]))
        for k in [0, 1, 2]:
            row = ["K=%d" % k]
            for m in ["经典logreg", "量子(无纠缠)", "量子(链式纠缠)"]:
                row.append("%s %.3f±%.3f" %
                           (m, np.mean(res[(k, m)]), np.std(res[(k, m)])))
            print("  ".join(row))


    if __name__ == "__main__":
        main()
    """
    K=0  经典logreg 0.707±0.050  量子(无纠缠) 0.520±0.000  量子(链式纠缠) 0.693±0.050
    K=1  经典logreg 0.907±0.068  量子(无纠缠) 0.760±0.065  量子(链式纠缠) 0.893±0.019
    K=2  经典logreg 0.947±0.038  量子(无纠缠) 0.867±0.019  量子(链式纠缠) 0.947±0.019
    """

运行上述代码,原始特征与两跳聚合后的特征分布以及各方法精度如下图所示。原始特征下无纠缠量子分类器接近随机猜测(0.520),纠缠量子分类器与经典线性基线都在0.7左右;一跳聚合后纠缠量子分类器升到0.893,两跳聚合后达到0.947,与经典基线持平。邻居聚合把图结构信息编码进节点特征,是量子图卷积的关键环节;量子分类器在其上提供了与经典线性读出相当的非线性分类能力。

.. image:: ./images/qgcn_sbm.png

有限测量预算下的量子线性模型训练示例
================================================================

由固定量子线路特征加线性读出组成的量子线性模型,训练数据来自对量子系统的测量:期望值只能通过有限次测量(shots)估计,测量次数直接构成训练成本。论文 `How to train quantum models with a single shot per state <https://arxiv.org/abs/2611.35093>`_ 研究了这一设定,指出批量最小二乘在欠测量条件下受随机病态性影响,而逐样本的在线更新在每态仅一次测量时仍能稳定训练,可与流式数据配合。

本例复现该对比:固定线路把2维输入编码到4个量子比特,测量6个单比特 ``Z`` 与2个 ``ZZ`` 期望共8维特征,目标值由这些特征的固定线性组合给出(教师-学生设定)。特征测量用二项采样模拟:每个特征测 :math:`S` 次,期望估计为 :math:`2k/S-1`。训练只用15个态,对比两种读出训练方式——批量最小二乘(一次性求解)与在线随机梯度下降(样本逐个到达,每步使用新采样的含噪特征)。

以下代码实现固定量子特征与测量采样:

.. code-block::

    import numpy as np

    from pyvqnet.qnn.vqc import QMachine, ry, rx, cnot, MeasureAll
    from pyvqnet.utils import set_random_seed

    set_random_seed(42)
    np.random.seed(42)

    N_QUBITS = 4
    OBS_LIST = [{"Z%d" % i: 1.0} for i in range(N_QUBITS)] + \
               [{"Z0 Z1": 1.0}, {"Z2 Z3": 1.0}]
    N_FEAT = len(OBS_LIST)


    def quantum_features(x, th):
        """固定参数线路特征: 编码2维输入 + 2层固定旋转/CNOT, 测Z与ZZ可观测量."""
        qm = QMachine(N_QUBITS)
        qm.reset_states(len(x))
        ry(qm, 0, x[:, [0]])
        ry(qm, 1, x[:, [1]])
        for l in range(2):
            for q in range(N_QUBITS):
                ry(qm, q, np.full((len(x), 1), th[l, q, 0]))
                rx(qm, q, np.full((len(x), 1), th[l, q, 1]))
            for q in range(N_QUBITS - 1):
                cnot(qm, [q, q + 1])
        return np.array(MeasureAll(obs=OBS_LIST)(qm).data)


    def shot_estimate(exact, S, rng):
        """每个特征测S次: 二项采样估计期望, S=None表示精确期望值."""
        if S is None:
            return exact
        p = np.clip((1 + exact) / 2, 0, 1)
        counts = rng.binomial(S, p)
        return 2 * counts / S - 1

以下代码对比不同测量预算下两种训练方式:

.. code-block::

    def batch_ls(phi_noisy, y, lam=1e-6):
        """一次性批量最小二乘(几乎不正则)."""
        A = np.concatenate([phi_noisy, np.ones((len(y), 1))], 1)
        reg = lam * np.eye(A.shape[1])
        reg[-1, -1] = 0
        return np.linalg.solve(A.T @ A + reg, A.T @ y)


    def online_sgd(phi_row_fn, y, epochs=30, lr0=0.1, rng=None):
        """流式更新: 样本逐个到达, 每个样本用新采样的含噪特征做一步SGD."""
        w = np.zeros(N_FEAT + 1)
        for ep in range(epochs):
            order = rng.permutation(len(y))
            for i in order:
                a = np.append(phi_row_fn(i), 1.0)
                err = a @ w - y[i]
                w = w - (lr0 / (1 + ep)) * err * a
        return w


    def main():
        rng = np.random.RandomState(0)
        th = rng.uniform(0, 2 * np.pi, (2, N_QUBITS, 2)).astype(np.float32)
        w_star = rng.normal(0, 1, N_FEAT + 1).astype(np.float32)
        w_star[-1] = 0

        def gen(n, seed):
            r = np.random.RandomState(seed)
            x = r.uniform(0, np.pi, (n, 2)).astype(np.float32)
            phi = quantum_features(x, th)
            y = phi @ w_star[:-1] + w_star[-1] + r.normal(0, 0.02, n)
            return x, phi, y.astype(np.float32)

        x_tr, phi_tr, y_tr = gen(15, 1)          # 欠采样: 15个训练态
        x_te, phi_te, y_te = gen(200, 2)
        teA = np.concatenate([phi_te, np.ones((len(y_te), 1))], 1)
        print("目标 y 训练集 std %.3f" % y_tr.std())
        for S in [1, 2, 4, 8, 16, None]:
            mses_ls, mses_sg = [], []
            for rep in range(5):                  # 5次独立测量采样
                phi_ls = shot_estimate(phi_tr, S, np.random.RandomState(10 + rep))
                w_ls = batch_ls(phi_ls, y_tr)
                mses_ls.append(float(np.mean((teA @ w_ls - y_te) ** 2)))

                def phi_row(i, S=S, rng=np.random.RandomState(20 + rep)):
                    return shot_estimate(phi_tr[i], S, rng)

                w_sg = online_sgd(phi_row, y_tr, rng=np.random.RandomState(30 + rep))
                mses_sg.append(float(np.mean((teA @ w_sg - y_te) ** 2)))
            tag = "精确特征" if S is None else "S=%d    " % S
            print("%s  最小二乘 MSE %.4f   在线SGD MSE %.4f" %
                  (tag, np.mean(mses_ls), np.mean(mses_sg)))


    if __name__ == "__main__":
        main()
    """
    目标 y 训练集 std 0.627
    S=1      最小二乘 MSE 0.1908   在线SGD MSE 0.1618
    S=2      最小二乘 MSE 0.1493   在线SGD MSE 0.1272
    S=4      最小二乘 MSE 0.1102   在线SGD MSE 0.0917
    S=8      最小二乘 MSE 0.0758   在线SGD MSE 0.0685
    S=16      最小二乘 MSE 0.0393   在线SGD MSE 0.0541
    精确特征  最小二乘 MSE 0.0005   在线SGD MSE 0.0390
    """

运行上述代码,测试误差随测量预算的变化如下图所示。每态仅测1次时,批量最小二乘的测试MSE为0.191,在线更新为0.162。原因在于:每个特征只测1次时,测量结果只有0或1两种可能,期望估计只能是 :math:`+1` 或 :math:`-1`,含噪程度达到最坏;批量最小二乘把所有训练态的这种粗粒度含噪特征一次性联立求解,误差被放大,而在线更新在多轮迭代中对到达的样本重新测量,噪声在逐样本的累计更新中被平均掉。测量次数增大后两者差距缩小, :math:`S=16` 时最小二乘反超;使用精确期望值时最小二乘降至0.0005,但精确期望意味着每个特征需要大量测量。在线更新允许数据以流式到达、每态只测一次即可开始训练,适合测量预算紧张的场景。

.. image:: ./images/oneshot_budget.png

使用量子经典混合神经网络模型实现一种强化学习算法的示例
================================================================

载入必要库,定义全局变量,其中 `pygame==2.1.3,gym==0.23.0` 。

.. code-block::

    import numpy as np
    import random
    import gym
    import time
    from matplotlib import animation
    from pyvqnet.nn import Module,Parameter
    from pyvqnet.nn import MeanSquaredError
    from pyvqnet.optim.adam import Adam
    from pyvqnet.tensor import tensor,QTensor,kfloat32

    from pyvqnet.qnn.vqc import u3,cnot,rx,ry,rz,\
        QMachine,QModule,MeasureAll

    import matplotlib
    from matplotlib import pyplot as plt
    try:
        matplotlib.use("TkAgg")
    except:  
        print("Can not use matplot TkAgg")
    def display_frames_as_gif(frames, c_index):
        patch = plt.imshow(frames[0])
        plt.axis('off')
        def animate(i):
            patch.set_data(frames[i])
        anim = animation.FuncAnimation(plt.gcf(), animate, frames=len(frames), interval=5)
        name_result = "./result_"+str(c_index)+".gif"
        anim.save(name_result, writer='pillow', fps=10)
    CIRCUIT_SIZE = 4
    MAX_ITERATIONS = 50
    MAX_STEPS = 250
    BATCHSIZE = 5
    TARGET_MAX = 20
    GAMMA = 0.99
    STATE_T = 0
    ACTION = 1
    REWARD = 2
    STATE_NT = 3
    DONE = 4
    n_qubits= 4
    n_layers=2
    env = gym.make("FrozenLake-v1", is_slippery = False, map_name = '4x4')
    state = env.reset()

    targ_counter = 0
    sampled_vs = []
    memory = {}
    param = QTensor(0.01 * np.random.randn(n_layers, n_qubits, 3))
    bias = QTensor([[0.0, 0.0, 0.0, 0.0]])


量子神经网络模型定义代码:

.. code-block::

    import os

    def layer_circuit(qm,qubits, weights):

        # Entanglement block
        cnot(qm, [qubits[0], qubits[1]])
        cnot(qm, [qubits[1], qubits[2]])
        cnot(qm, [qubits[2], qubits[3]])
    
        # u3 gate
        for i in range(len(qubits)):

            u3(qm,qubits[i],weights[i])

    def encoder(encodings):
        encodings = int(encodings.to_numpy()[0])
        return [i for i, b in enumerate(f'{encodings:0{CIRCUIT_SIZE}b}') if b == '1']


    class QDRL_MODULE(QModule):
        def __init__(self,num_qubits,n_layers=2):
            super().__init__()
            self.num_qubits = num_qubits
            self.qm = QMachine(num_qubits)
            self.weights = Parameter((n_layers,num_qubits,3))

            pauli_str_list = []
            for position in range(self.num_qubits):
                pauli_str = {"Z" + str(position): 1.0}
                pauli_str_list.append(pauli_str)
            self.ma = MeasureAll(obs=pauli_str_list)

        def forward(self,x):
            qubits = range(self.num_qubits)
            all_ma = []
            # x is batch data
            for i in range(x.shape[0]):
                # each data should have unique initial statesvector
                self.qm.reset_states(1)
                if x[i]:
                    wires = encoder(x[i])
                    for wire in wires:
                        rx(self.qm,qubits[wire], np.pi)
                        rz(self.qm,qubits[wire], np.pi)

                for w in range(self.weights.shape[0]):
                    layer_circuit(self.qm,qubits, self.weights[w])
                all_ma.append(self.ma(self.qm))
            return tensor.cat(all_ma)

    class DRLModel(Module):
        def __init__(self):
            super(DRLModel, self).__init__()
            self.quantum_circuit = QDRL_MODULE(n_qubits,n_layers)
        def forward(self, x):
            quanutum_result = self.quantum_circuit(x)
            return quanutum_result

训练代码:

.. code-block::

    param_targ = param.copy().reshape([1, -1]).to_numpy()
    bias_targ = bias.copy()
    loss_func = MeanSquaredError()
    model = DRLModel()
    opt = Adam(model.parameters(), lr=5)
    for i in range(MAX_ITERATIONS):
        start = time.time()
        state_t = env.reset()
        a_init = env.action_space.sample()
        total_reward = 0
        done = False
        frames = []
        for t in range(MAX_STEPS):
            frames.append(env.render(mode='rgb_array'))
            time.sleep(0.1)
            input_x = QTensor([[state_t]],dtype=kfloat32)
            acts = model(input_x) + bias
            act_t = tensor.QTensor.argmax(acts)

            act_t_np = int(act_t.to_numpy())
            print(f'Episode: {i}, Steps: {t}, act: {act_t_np}')
            state_nt, reward, done, info = env.step(action=act_t_np)
            targ_counter += 1
            input_state_nt = QTensor([[state_nt]],dtype=kfloat32)
            act_nt = QTensor.argmax(model(input_state_nt)+bias)
            act_nt_np = int(act_nt.to_numpy())
            memory[i, t] = (state_t, act_t, reward, state_nt, done)
            if len(memory) >= BATCHSIZE:

                sampled_vs = [memory[k] for k in random.sample(list(memory), BATCHSIZE)]
                target_temp = []
                for s in sampled_vs:
                    if s[DONE]:
                        target_temp.append(QTensor(s[REWARD]).reshape([1, -1]))
                    else:
                        input_s = QTensor([[s[STATE_NT]]],dtype=kfloat32)
                        out_temp = s[REWARD] + GAMMA * tensor.max(model(input_s) + bias_targ)
                        out_temp = out_temp.reshape([1, -1])
                        target_temp.append(out_temp)
                target_out = []
                for b in sampled_vs:
                    input_b = QTensor([[b[STATE_T]]], requires_grad=True,dtype=kfloat32)
                    out_result = model(input_b) + bias
                    index = int(b[ACTION].to_numpy())
                    out_result_temp = out_result[0][index].reshape([1, -1])
                    target_out.append(out_result_temp)
                opt.zero_grad()
                target_label = tensor.concatenate(target_temp, 1)
                output = tensor.concatenate(target_out, 1)
                loss = loss_func(target_label, output)
                loss.backward()
                opt.step()
            # update parameters in target circuit
            if targ_counter == TARGET_MAX:
                param_targ = param.copy().reshape([1, -1]).to_numpy()
                bias_targ = bias.copy()
                targ_counter = 0
            state_t, act_t_np = state_nt, act_nt_np
            if done:
                print("reward", reward)
                if reward == 1.0:
                    frames.append(env.render(mode='rgb_array'))
                    display_frames_as_gif(frames, i)
                    exit()
                break
        end = time.time()

    """
    # Episode: 0, Steps: 0, act: 0
    # Episode: 0, Steps: 1, act: 0
    # Episode: 0, Steps: 2, act: 0
    # Episode: 0, Steps: 3, act: 0
    # Episode: 0, Steps: 4, act: 0
    # Episode: 0, Steps: 5, act: 3
    # Episode: 0, Steps: 6, act: 0
    # Episode: 0, Steps: 7, act: 0
    # Episode: 0, Steps: 8, act: 1
    # Episode: 0, Steps: 9, act: 3
    # Episode: 0, Steps: 10, act: 0
    # Episode: 0, Steps: 11, act: 1
    # Episode: 0, Steps: 12, act: 2
    # reward 0.0
    # Episode: 1, Steps: 0, act: 3
    # Episode: 1, Steps: 1, act: 1
    # Episode: 1, Steps: 2, act: 0
    # Episode: 1, Steps: 3, act: 0
    # Episode: 1, Steps: 4, act: 2
    # reward 0.0
    # Episode: 2, Steps: 0, act: 0
    # Episode: 2, Steps: 1, act: 2
    # Episode: 2, Steps: 2, act: 2
    # Episode: 2, Steps: 3, act: 1
    # Episode: 2, Steps: 4, act: 3
    # Episode: 2, Steps: 5, act: 1
    # Episode: 2, Steps: 6, act: 1
    # Episode: 2, Steps: 7, act: 3
    # Episode: 2, Steps: 8, act: 2
    # reward 0.0
    # Episode: 3, Steps: 0, act: 0
    # Episode: 3, Steps: 1, act: 0
    # Episode: 3, Steps: 2, act: 0
    # Episode: 3, Steps: 3, act: 1
    # Episode: 3, Steps: 4, act: 1
    # Episode: 3, Steps: 5, act: 2
    # Episode: 3, Steps: 6, act: 3
    # reward 0.0
    # Episode: 4, Steps: 0, act: 0
    # Episode: 4, Steps: 1, act: 0
    # Episode: 4, Steps: 2, act: 1
    # Episode: 4, Steps: 3, act: 0
    # Episode: 4, Steps: 4, act: 2
    # reward 0.0
    # Episode: 5, Steps: 0, act: 3
    # Episode: 5, Steps: 1, act: 1
    # Episode: 5, Steps: 2, act: 1
    # Episode: 5, Steps: 3, act: 0
    # Episode: 5, Steps: 4, act: 1
    # reward 0.0
    # Episode: 6, Steps: 0, act: 2
    # Episode: 6, Steps: 1, act: 3
    # Episode: 6, Steps: 2, act: 3
    # Episode: 6, Steps: 3, act: 0
    # Episode: 6, Steps: 4, act: 0
    # Episode: 6, Steps: 5, act: 1
    # Episode: 6, Steps: 6, act: 1
    # Episode: 6, Steps: 7, act: 2
    # Episode: 6, Steps: 8, act: 3
    # reward 0.0
    # Episode: 7, Steps: 0, act: 2
    # Episode: 7, Steps: 1, act: 1
    # reward 0.0
    # Episode: 8, Steps: 0, act: 0
    # Episode: 8, Steps: 1, act: 2
    # Episode: 8, Steps: 2, act: 1
    # reward 0.0
    # Episode: 9, Steps: 0, act: 0
    # Episode: 9, Steps: 1, act: 0
    # Episode: 9, Steps: 2, act: 0
    # Episode: 9, Steps: 3, act: 0
    # Episode: 9, Steps: 4, act: 3
    # Episode: 9, Steps: 5, act: 2
    # Episode: 9, Steps: 6, act: 3
    # Episode: 9, Steps: 7, act: 0
    # Episode: 9, Steps: 8, act: 0
    # Episode: 9, Steps: 9, act: 1
    # Episode: 9, Steps: 10, act: 0
    # Episode: 9, Steps: 11, act: 1
    # Episode: 9, Steps: 12, act: 3
    # Episode: 9, Steps: 13, act: 0
    # Episode: 9, Steps: 14, act: 0
    # Episode: 9, Steps: 15, act: 0
    # Episode: 9, Steps: 16, act: 2
    # reward 0.0
    # Episode: 10, Steps: 0, act: 0
    # Episode: 10, Steps: 1, act: 0
    # Episode: 10, Steps: 2, act: 0
    # Episode: 10, Steps: 3, act: 1
    # Episode: 10, Steps: 4, act: 2
    # reward 0.0
    # Episode: 11, Steps: 0, act: 0
    # Episode: 11, Steps: 1, act: 0
    # Episode: 11, Steps: 2, act: 1
    # Episode: 11, Steps: 3, act: 0
    # Episode: 11, Steps: 4, act: 0
    # Episode: 11, Steps: 5, act: 2
    # reward 0.0
    # Episode: 12, Steps: 0, act: 0
    # Episode: 12, Steps: 1, act: 0
    # Episode: 12, Steps: 2, act: 3
    # Episode: 12, Steps: 3, act: 0
    # Episode: 12, Steps: 4, act: 0
    # Episode: 12, Steps: 5, act: 0
    # Episode: 12, Steps: 6, act: 3
    # Episode: 12, Steps: 7, act: 3
    # Episode: 12, Steps: 8, act: 0
    # Episode: 12, Steps: 9, act: 0
    # Episode: 12, Steps: 10, act: 3
    # Episode: 12, Steps: 11, act: 0
    # Episode: 12, Steps: 12, act: 1
    # Episode: 12, Steps: 13, act: 1
    # Episode: 12, Steps: 14, act: 0
    # Episode: 12, Steps: 15, act: 0
    # Episode: 12, Steps: 16, act: 2
    # Episode: 12, Steps: 17, act: 1
    # Episode: 12, Steps: 18, act: 1
    # Episode: 12, Steps: 19, act: 3
    # Episode: 12, Steps: 20, act: 0
    # Episode: 12, Steps: 21, act: 0
    # Episode: 12, Steps: 22, act: 2
    # Episode: 12, Steps: 23, act: 3
    # reward 0.0
    # Episode: 13, Steps: 0, act: 3
    # Episode: 13, Steps: 1, act: 0
    # Episode: 13, Steps: 2, act: 0
    # Episode: 13, Steps: 3, act: 1
    # Episode: 13, Steps: 4, act: 3
    # Episode: 13, Steps: 5, act: 0
    # Episode: 13, Steps: 6, act: 2
    # Episode: 13, Steps: 7, act: 3
    # Episode: 13, Steps: 8, act: 0
    # Episode: 13, Steps: 9, act: 1
    # Episode: 13, Steps: 10, act: 3
    # Episode: 13, Steps: 11, act: 1
    # Episode: 13, Steps: 12, act: 1
    # Episode: 13, Steps: 13, act: 2
    # Episode: 13, Steps: 14, act: 0
    # Episode: 13, Steps: 15, act: 2
    # Episode: 13, Steps: 16, act: 0
    # Episode: 13, Steps: 17, act: 0
    # Episode: 13, Steps: 18, act: 1
    # reward 0.0
    # Episode: 14, Steps: 0, act: 1
    # Episode: 14, Steps: 1, act: 2
    # reward 0.0
    # Episode: 15, Steps: 0, act: 3
    # Episode: 15, Steps: 1, act: 2
    # Episode: 15, Steps: 2, act: 1
    # reward 0.0
    # Episode: 16, Steps: 0, act: 1
    # Episode: 16, Steps: 1, act: 1
    # Episode: 16, Steps: 2, act: 1
    # reward 0.0
    # Episode: 17, Steps: 0, act: 2
    # Episode: 17, Steps: 1, act: 2
    # Episode: 17, Steps: 2, act: 3
    # Episode: 17, Steps: 3, act: 1
    # Episode: 17, Steps: 4, act: 0
    # reward 0.0
    # Episode: 18, Steps: 0, act: 3
    # Episode: 18, Steps: 1, act: 2
    # Episode: 18, Steps: 2, act: 3
    # Episode: 18, Steps: 3, act: 1
    # reward 0.0
    # Episode: 19, Steps: 0, act: 0
    # Episode: 19, Steps: 1, act: 3
    # Episode: 19, Steps: 2, act: 2
    # Episode: 19, Steps: 3, act: 1
    # reward 0.0
    # Episode: 20, Steps: 0, act: 3
    # Episode: 20, Steps: 1, act: 0
    # Episode: 20, Steps: 2, act: 1
    # Episode: 20, Steps: 3, act: 2
    # reward 0.0
    # Episode: 21, Steps: 0, act: 0
    # Episode: 21, Steps: 1, act: 0
    # Episode: 21, Steps: 2, act: 0
    # Episode: 21, Steps: 3, act: 3
    # Episode: 21, Steps: 4, act: 0
    # Episode: 21, Steps: 5, act: 0
    # Episode: 21, Steps: 6, act: 0
    # Episode: 21, Steps: 7, act: 1
    # Episode: 21, Steps: 8, act: 0
    # Episode: 21, Steps: 9, act: 0
    # Episode: 21, Steps: 10, act: 1
    # Episode: 21, Steps: 11, act: 3
    # Episode: 21, Steps: 12, act: 3
    # Episode: 21, Steps: 13, act: 1
    # Episode: 21, Steps: 14, act: 1
    # Episode: 21, Steps: 15, act: 0
    # Episode: 21, Steps: 16, act: 3
    # Episode: 21, Steps: 17, act: 1
    # Episode: 21, Steps: 18, act: 3
    # Episode: 21, Steps: 19, act: 0
    # Episode: 21, Steps: 20, act: 3
    # Episode: 21, Steps: 21, act: 2
    # Episode: 21, Steps: 22, act: 3
    # Episode: 21, Steps: 23, act: 0
    # Episode: 21, Steps: 24, act: 3
    # Episode: 21, Steps: 25, act: 3
    # Episode: 21, Steps: 26, act: 0
    # Episode: 21, Steps: 27, act: 0
    # Episode: 21, Steps: 28, act: 3
    # Episode: 21, Steps: 29, act: 0
    # Episode: 21, Steps: 30, act: 0
    # Episode: 21, Steps: 31, act: 3
    # Episode: 21, Steps: 32, act: 1
    # Episode: 21, Steps: 33, act: 0
    # Episode: 21, Steps: 34, act: 2
    # reward 0.0
    # Episode: 22, Steps: 0, act: 3
    # Episode: 22, Steps: 1, act: 0
    # Episode: 22, Steps: 2, act: 3
    # Episode: 22, Steps: 3, act: 3
    # Episode: 22, Steps: 4, act: 3
    # Episode: 22, Steps: 5, act: 1
    # Episode: 22, Steps: 6, act: 2
    # reward 0.0
    # Episode: 23, Steps: 0, act: 0
    # Episode: 23, Steps: 1, act: 0
    # Episode: 23, Steps: 2, act: 0
    # Episode: 23, Steps: 3, act: 2
    # Episode: 23, Steps: 4, act: 3
    # Episode: 23, Steps: 5, act: 2
    # Episode: 23, Steps: 6, act: 0
    # Episode: 23, Steps: 7, act: 0
    # Episode: 23, Steps: 8, act: 0
    # Episode: 23, Steps: 9, act: 1
    # Episode: 23, Steps: 10, act: 3
    # Episode: 23, Steps: 11, act: 0
    # Episode: 23, Steps: 12, act: 2
    # Episode: 23, Steps: 13, act: 1
    # reward 0.0
    # Episode: 24, Steps: 0, act: 0
    # Episode: 24, Steps: 1, act: 3
    # Episode: 24, Steps: 2, act: 1
    # Episode: 24, Steps: 3, act: 1
    # Episode: 24, Steps: 4, act: 0
    # Episode: 24, Steps: 5, act: 2
    # Episode: 24, Steps: 6, act: 2
    # Episode: 24, Steps: 7, act: 1
    # Episode: 24, Steps: 8, act: 1
    # Episode: 24, Steps: 9, act: 1
    # Episode: 24, Steps: 10, act: 2
    # reward 1.0
    """

使用量子变分线路在GPU上拟合一个傅里叶级数的示例
=================================================


通过参数化的量子线路将数据输入映射到预测的模型,量子计算机可用于监督学习。虽然已经做了大量工作来研究这种方法的实际意义,
但这些模型的许多重要理论特性仍然未知。在这里,我们研究了将数据编码到模型中的策略如何影响参数化量子电路作为函数逼近器的表达能力。

本例参照 `The effect of data encoding on the expressive power of variational quantum machine learning models <https://arxiv.org/pdf/2008.08605.pdf>`_ 论文将量子计算机设计的常见量子机器学习模型与傅里叶级数联系起来。

其中量子模型为:

.. image:: ./images/single_qubit_model_circuit.png
   :width: 600 px
   :align: center

|


导入必须的库并且使用 ``pyvqnet.qnn.vqc`` 定义变分量子线路模型:

.. code-block::


    import numpy as np
    from pyvqnet.nn import Module,Parameter
    from pyvqnet.nn import MeanSquaredError
    from pyvqnet.optim.adam import Adam
    from pyvqnet.tensor import QTensor
    from pyvqnet import kfloat32, kint64
    from pyvqnet.device import DEV_GPU

    from pyvqnet.qnn.vqc import QMachine,QModule,rx,rz,ry,\
        MeasureAll

    np.random.seed(42)

    degree = 1  # degree of the target function
    scaling = 1  # scaling of the data
    coeffs = [0.15 + 0.15j]*degree  # coefficients of non-zero frequencies
    coeff0 = 0.1  # coefficient of zero frequency
    r = 1
    weights = 2 * np.pi * np.random.random(size=(r+1, 3))  # some random initial weights

    x = np.linspace(-6, 6, 70)

    def target_function(x):
        """Generate a truncated Fourier series, where the data gets re-scaled."""
        res = coeff0
        for idx, coeff in enumerate(coeffs):
            exponent = np.complex128(scaling * (idx+1) * x * 1j)
            conj_coeff = np.conjugate(coeff)
            res += coeff * np.exp(exponent) + conj_coeff * np.exp(-exponent)
        return np.real(res)

    x = np.linspace(-6, 6, 70)
    target_y = np.array([target_function(xx) for xx in x])


    def vqc_s(qm,qubits,x):
        rx(qm,qubits[0],x)

    def vqc_w(qm,qubits,theta):
        rz(qm,qubits[0],theta[0])
        ry(qm,qubits[0],theta[1])
        rz(qm,qubits[0],theta[2])

    class QModel(QModule):
        def __init__(self,num_qubits):
            super().__init__()
            self.num_qubits = num_qubits
            self.qm = QMachine(num_qubits)
            pauli_str_list =[]
            for position in range(num_qubits):
                pauli_str = {"Z" + str(position): 1.0}
                pauli_str_list.append(pauli_str)
            self.ma = MeasureAll(obs=pauli_str_list)
            self.weights = Parameter((2,3))
        def forward(self,x):
            self.qm.reset_states(x.shape[0])
            qubits = range(self.num_qubits)
            vqc_w(self.qm,qubits, self.weights[0])
            vqc_s(self.qm,qubits, x)
                    
            vqc_w(self.qm,qubits, self.weights[1])

            return self.ma(self.qm)

    class Model(Module):
        def __init__(self):
            super(Model, self).__init__()
            self.q_fourier_series = QModel(1)

        def forward(self, x):
            return self.q_fourier_series(x)


训练代码,我们此处使用 GPU 进行训练,我们需要将模型 `Model` 以及输入的 `data` , `label` 使用 ``toGPU`` 或者指定 `device` 的方式将数据放到 GPU 上。
其他接口与使用 CPU 进行训练的代码没有区别。

.. code-block::


    def run():
        model = Model()
        model.toGPU(DEV_GPU)
        optimizer = Adam(model.parameters(), lr=0.5)
        batch_size = 2
        epoch = 5
        loss = MeanSquaredError()
        print("start training..............")
        model.train()
        max_steps = 50
        for i in range(epoch):
            sum_loss = 0
            count = 0
            for step in range(max_steps):
                optimizer.zero_grad()
                # Select batch of data
                batch_index = np.random.randint(0, len(x), (batch_size,))
                x_batch = x[batch_index].reshape(batch_size,1)
                y_batch = target_y[batch_index].reshape(batch_size,1)
                #load data into GPU
                data, label = QTensor(x_batch,dtype=kfloat32,device=DEV_GPU), QTensor(y_batch,dtype=kfloat32,device=DEV_GPU)
                result = model(data)
                loss_b = loss(label, result)
                loss_b.backward()
                optimizer._step()
                sum_loss += loss_b.item()
                count += batch_size
            print(f"epoch:{i}, #### loss:{sum_loss/count} ")

            

    if __name__ == "__main__":
        run()
    """
    epoch:0, #### loss:0.03909379681921564 
    epoch:1, #### loss:0.005479114687623223 
    epoch:2, #### loss:0.019679916104651057 
    epoch:3, #### loss:0.00861194647848606 
    epoch:4, #### loss:0.0035393996626953595 
    """


量子奇异值分解
===================================

下面例子实现论文 `Variational Quantum Singular Value Decomposition <https://arxiv.org/abs/2006.02336>`_ 中的算法。 

奇异值分解 (Singular Value Decomposition,简称 ``SVD``) 是线性代数中一种重要的矩阵分解,它作为特征分解在任意维数矩阵上的推广,在机器学习领域中被广泛应用,常用于矩阵压缩、推荐系统以及自然语言处理等。

变分量子奇异值分解(Variational Quantum Singular Value Decomposition,简称 ``QSVD``)将SVD转换成优化问题,并通过变分量子线路求解。

论文中将矩阵奇异值分解分解成四个步骤求解:

    1. 输入带分解矩阵 :math:`\mathbf{M}`,想压缩到的阶数 :math:`\mathbf{T}`, 权重 :math:`\mathbf{W}`,参数话的酉矩阵 :math:`\mathbf{U}(\theta)` 和 :math:`\mathbf{V}(\phi)`
    2. 搭建量子神经网络估算奇异值 :math:`m_j = Re\langle\psi_j\mid U(\theta)^\dagger M V(\phi) \mid\psi_j\rangle`,并最大化加权奇异值的和 :math:`L(\theta, \phi) = \sum_{j=1}^{T} q_j \cdot \operatorname{Re}\langle\psi_j \mid U(\theta)^\dagger MV(\phi) \mid \psi_j\rangle`, 其中,加权是为了让计算出的奇异值从大到小排列
    3. 读出最大化时参数值,计算出 :math:`\mathbf{U}(\alpha^{*})` 和 :math:`\mathbf{V}(\beta^{*})`
    4. 输出结果: 奇异值 :math:`m_1, \dots, m_r`,和奇异矩阵 :math:`\mathbf{U}(\alpha^{*})` 和 :math:`\mathbf{V}(\beta^{*})`

.. image:: ./images/qsvd.png
   :width: 700 px
   :align: center

|

伪代码如下:

.. image:: ./images/qsvd_algorithm.png
   :width: 700 px
   :align: center

|

量子线路设计如下:

.. code-block::

    q0: ──RY(v_theta0)────RZ(v_theta3)────●─────────X────RY(v_theta6)─────RZ(v_theta9)────●─────────X────RY(v_theta12)────RZ(v_theta15)────●─────────X────RY(v_theta18)────RZ(v_theta21)────●─────────X────RY(v_theta24)────RZ(v_theta27)────●─────────X────RY(v_theta30)────RZ(v_theta33)────●─────────X────RY(v_theta36)────RZ(v_theta39)────●─────────X────RY(v_theta42)────RZ(v_theta45)────●─────────X────RY(v_theta48)────RZ(v_theta51)────●─────────X────RY(v_theta54)────RZ(v_theta57)────●─────────X────RY(v_theta60)────RZ(v_theta63)────●─────────X────RY(v_theta66)────RZ(v_theta69)────●─────────X────RY(v_theta72)────RZ(v_theta75)────●─────────X────RY(v_theta78)────RZ(v_theta81)────●─────────X────RY(v_theta84)────RZ(v_theta87)────●─────────X────RY(v_theta90)────RZ(v_theta93)────●─────────X────RY(v_theta96)────RZ(v_theta99)─────●─────────X────RY(v_theta102)────RZ(v_theta105)────●─────────X────RY(v_theta108)────RZ(v_theta111)────●─────────X────RY(v_theta114)────RZ(v_theta117)────●─────────X──
                                          │         │                                     │         │                                      │         │                                      │         │                                      │         │                                      │         │                                      │         │                                      │         │                                      │         │                                      │         │                                      │         │                                      │         │                                      │         │                                      │         │                                      │         │                                      │         │                                       │         │                                        │         │                                        │         │                                        │         │
    q1: ──RY(v_theta1)────RZ(v_theta4)────X────●────┼────RY(v_theta7)────RZ(v_theta10)────X────●────┼────RY(v_theta13)────RZ(v_theta16)────X────●────┼────RY(v_theta19)────RZ(v_theta22)────X────●────┼────RY(v_theta25)────RZ(v_theta28)────X────●────┼────RY(v_theta31)────RZ(v_theta34)────X────●────┼────RY(v_theta37)────RZ(v_theta40)────X────●────┼────RY(v_theta43)────RZ(v_theta46)────X────●────┼────RY(v_theta49)────RZ(v_theta52)────X────●────┼────RY(v_theta55)────RZ(v_theta58)────X────●────┼────RY(v_theta61)────RZ(v_theta64)────X────●────┼────RY(v_theta67)────RZ(v_theta70)────X────●────┼────RY(v_theta73)────RZ(v_theta76)────X────●────┼────RY(v_theta79)────RZ(v_theta82)────X────●────┼────RY(v_theta85)────RZ(v_theta88)────X────●────┼────RY(v_theta91)────RZ(v_theta94)────X────●────┼────RY(v_theta97)────RZ(v_theta100)────X────●────┼────RY(v_theta103)────RZ(v_theta106)────X────●────┼────RY(v_theta109)────RZ(v_theta112)────X────●────┼────RY(v_theta115)────RZ(v_theta118)────X────●────┼──
                                               │    │                                          │    │                                           │    │                                           │    │                                           │    │                                           │    │                                           │    │                                           │    │                                           │    │                                           │    │                                           │    │                                           │    │                                           │    │                                           │    │                                           │    │                                           │    │                                            │    │                                             │    │                                             │    │                                             │    │
    q2: ──RY(v_theta2)────RZ(v_theta5)─────────X────●────RY(v_theta8)────RZ(v_theta11)─────────X────●────RY(v_theta14)────RZ(v_theta17)─────────X────●────RY(v_theta20)────RZ(v_theta23)─────────X────●────RY(v_theta26)────RZ(v_theta29)─────────X────●────RY(v_theta32)────RZ(v_theta35)─────────X────●────RY(v_theta38)────RZ(v_theta41)─────────X────●────RY(v_theta44)────RZ(v_theta47)─────────X────●────RY(v_theta50)────RZ(v_theta53)─────────X────●────RY(v_theta56)────RZ(v_theta59)─────────X────●────RY(v_theta62)────RZ(v_theta65)─────────X────●────RY(v_theta68)────RZ(v_theta71)─────────X────●────RY(v_theta74)────RZ(v_theta77)─────────X────●────RY(v_theta80)────RZ(v_theta83)─────────X────●────RY(v_theta86)────RZ(v_theta89)─────────X────●────RY(v_theta92)────RZ(v_theta95)─────────X────●────RY(v_theta98)────RZ(v_theta101)─────────X────●────RY(v_theta104)────RZ(v_theta107)─────────X────●────RY(v_theta110)────RZ(v_theta113)─────────X────●────RY(v_theta116)────RZ(v_theta119)─────────X────●──


以下是具体QSVD实现代码:

.. code-block::

    import os
    os.environ['OMP_NUM_THREADS'] = '1'

    import numpy as np
    import tqdm

    from pyvqnet.nn import Module
    from pyvqnet.tensor.tensor import QTensor
    from pyvqnet.tensor import tensor
    from pyvqnet.optim import Adam
    from pyvqnet.qnn import expval
    from pyvqnet.nn import Parameter
    from pyvqnet.dtype import *
    import pyvqnet
    from pyvqnet.qnn.vqc import ry, QMachine, cnot, rz

    n_qubits = 3  # qbits number
    cir_depth = 20  # circuit depth
    N = 2**n_qubits
    rank = 8  # learning rank
    step = 7
    ITR = 200  # iterations
    LR = 0.02  # learning rate

    if step == 0:
        weight = QTensor(np.ones(rank))
    else:
        weight = QTensor(np.arange(rank * step, 0, -step),requires_grad=True,dtype=kfloat32).reshape((-1,1))

    # Define random seed
    np.random.seed(42)

    def mat_generator():
        '''
        Generate a random complex matrix
        '''
        matrix = np.random.randint(
            10, size=(N, N)) + 1j * np.random.randint(10, size=(N, N))
        return matrix


    # Generate matrix M which will be decomposed
    M = mat_generator()

    # m_copy is generated to error analysis
    m_copy = np.copy(M)

    print('Random matrix M is: ')
    print(M)

    # Get SVD results
    U, D, v_dagger = np.linalg.svd(M, full_matrices=True)
    # Random matrix M is: 
    # [[6.+1.j 3.+9.j 7.+3.j 4.+7.j 6.+6.j 9.+8.j 2.+7.j 6.+4.j]
    #  [7.+1.j 4.+4.j 3.+7.j 7.+9.j 7.+8.j 2.+8.j 5.+0.j 4.+8.j]
    #  [1.+6.j 7.+8.j 5.+7.j 1.+0.j 4.+7.j 0.+7.j 9.+2.j 5.+0.j]
    #  [8.+7.j 0.+2.j 9.+2.j 2.+0.j 6.+4.j 3.+9.j 8.+6.j 2.+9.j]
    #  [4.+8.j 2.+6.j 6.+8.j 4.+7.j 8.+1.j 6.+0.j 1.+6.j 3.+6.j]
    #  [8.+7.j 1.+4.j 9.+2.j 8.+7.j 9.+5.j 4.+2.j 1.+0.j 3.+2.j]
    #  [6.+4.j 7.+2.j 2.+0.j 0.+4.j 3.+9.j 1.+6.j 7.+6.j 3.+8.j]
    #  [1.+9.j 5.+9.j 5.+2.j 9.+6.j 3.+0.j 5.+3.j 1.+3.j 9.+4.j]]

    print(D)
    # [54.8348498 19.1814107 14.9886625 11.6141956 10.1592704  7.6022325
    #  5.8104054  3.30116  ]

    def vqc_circuit(matrix, para):
        qm = QMachine(3)

        qm.set_states(matrix)

        num = 0
        for _ in range(20):
            for i in range(3):
                ry(q_machine=qm, params=para[num], wires=i)
                num += 1 

            for i in range(3):
                rz(q_machine=qm, params=para[num], wires=i)
                num += 1

            for i in range(2):
                cnot(q_machine=qm, wires=[i, i+1])

            cnot(q_machine=qm, wires=[2, 0])

        return qm.states

    i_matrix = np.identity(N)

    class VQC_svd(Module):
        def __init__(self):
            super(VQC_svd, self).__init__()

            self.params_u = list()
            self.params_v = list()

            self.params_u_single = Parameter((120, ), dtype=kfloat32)
            self.params_v_single = Parameter((120, ), dtype=kfloat32)


        def forward(self):
            qm_u_list = list()
            qm_v_list = list()

            for i in range(8):

                qm = vqc_circuit(QTensor(i_matrix[i], dtype=kcomplex64).reshape((1,2,2,2)), self.params_u_single)
                qm_u_list.append(qm)    

            for i in range(8):
                qm = vqc_circuit(QTensor(i_matrix[i], dtype=kcomplex64).reshape((1,2,2,2)), self.params_v_single)
                qm_v_list.append(qm)    

            result = []


            for i in range(8):
                states_u = qm_u_list[i].reshape((1,-1))
                states_u = tensor.conj(states_u)

                states_v = qm_v_list[i].reshape((-1,1))

                pred = tensor.matmul(states_u, QTensor(M,dtype=kcomplex64))
                pred = tensor.matmul(pred, states_v)

                result.append(tensor.real(pred))

            return qm_u_list, qm_v_list, result


        def __call__(self):
            return self.forward()

    def loss_(x, w):
        loss = tensor.mul(x, w)
        return loss

    def run():

        model = VQC_svd()
        opt = Adam(model.parameters(), lr = 0.02)
        for itr in tqdm.tqdm(range(ITR)):

            opt.zero_grad()
            model.train()
            qm_u_list, qm_v_list, result = model()
            loss = 0
            for i in range(8):
                loss -= loss_(result[i], weight[i])
            if(itr % 20 == 0):
                print(loss)
                print(result)
            loss.backward()
            opt.step()

        pyvqnet.utils.storage.save_parameters(model.state_dict(),f"vqc_svd_{ITR}.model")

    def eval():
        model = VQC_svd()
        model_para = pyvqnet.utils.storage.load_parameters(f"vqc_svd_{ITR}.model")
        model.load_state_dict(model_para)
        qm_u_list, qm_v_list, result = model()
        # U is qm_u_list
        # V is qm_v_list
        print(result)

    if __name__=="__main__":
        run()
    
运行的loss以及奇异值结果:

.. code-block::

    [[-145.04752]]  ## 20/200 [00:56<09:30,  3.17s/it]
    [[[-5.9279256]], [[0.7229557]], [[12.809682]], [[-3.2357244]], [[-5.232873]], [[4.5523396]], [[0.9724817]], [[7.733829]]]
     [[-4836.0083]] ## 40/200 [02:08<10:11,  3.82s/it]
    [[[30.293152]], [[21.15204]], [[26.832254]], [[11.953516]], [[9.615778]], [[9.914136]], [[5.34158]], [[0.7990487]]]
     [[-5371.0034]] ## 60/200 [03:31<10:04,  4.32s/it]
    [[[52.829674]], [[16.831125]], [[15.112174]], [[12.098673]], [[9.9859915]], [[8.895033]], [[5.1445904]], [[-1.2537733]]]
     [[-5484.087]]  ## 80/200 [05:03<09:23,  4.69s/it]
    [[[54.775055]], [[16.41207]], [[15.00042]], [[13.043125]], [[9.884815]], [[8.17144]], [[5.8188157]], [[-0.5532891]]]
     [[-5516.793]]  ## 100/200 [06:41<08:23,  5.04s/it]
    [[[54.797073]], [[17.457108]], [[14.50795]], [[13.288734]], [[9.7749815]], [[7.900285]], [[5.7255745]], [[-0.2063196]]]
     [[-5531.2007]] ## 120/200 [08:24<07:08,  5.35s/it]
    [[[54.816666]], [[18.107487]], [[14.094158]], [[13.305479]], [[9.837374]], [[7.7387457]], [[5.6890383]], [[-0.1503702]]]
     [[-5539.823]]  ## 140/200 [10:11<05:20,  5.34s/it]
    [[[54.822754]], [[18.518795]], [[13.9633045]], [[13.136647]], [[9.929082]], [[7.647796]], [[5.6548705]], [[-0.2427776]]]
     [[-5545.748]]  ## 160/200 [12:00<03:37,  5.43s/it]
    [[[54.825073]], [[18.766531]], [[14.041204]], [[12.855356]], [[10.009973]], [[7.5971537]], [[5.6524153]], [[-0.3767563]]]
     [[-5550.124]]  ## 180/200 [13:50<01:49,  5.45s/it]
    [[[54.82772]], [[18.913624]], [[14.219269]], [[12.547045]], [[10.063704]], [[7.569273]], [[5.6508512]], [[-0.4574079]]]
     [[-5553.423]]  ## 200/200 [15:40<00:00,  4.70s/it]
    [[[54.829308]], [[19.001402]], [[14.423045]], [[12.262444]], [[10.100731]], [[7.5507345]], [[5.6469355]], [[-0.4976197]]]



量子dropout实现
===================================

神经网络(NN)通常需要具有大量可训练参数的高度灵活的模型,以便学习特定的基础函数(或数据分布)。然而,仅仅能够以较低的样本内误差进行学习是不够的；泛化能力也是非常重要的。

表现力强的模型可能会出现过拟合问题,这意味着它们在训练数据上训练得太好,结果在新的未见数据上表现不佳。出现这种情况的原因是,模型学会了训练数据中的噪声,而不是可泛化到新数据的基本模式。

Dropout是经典深度神经网络(DNN)的一种常用技术,可防止计算单元过于专业化,降低过拟合风险。

论文 `A General Approach to Dropout in Quantum Neural Networks` 表明,使用过度参数化的 QNN 模型可以消除大量局部极小值,从而改变优化格局。一方面,参数数量的增加会使训练更快、更容易,但另一方面,它可能会使模型过度拟合数据。这也与重复编码经典数据以实现计算的非线性密切相关。正因如此,受经典 DNN 的启发,我们可以考虑在 QNN 中应用某种 "dropout" 技术。这相当于在训练过程中随机丢弃一些(组)参数化门,以达到更好的泛化效果。

接下来我将通过下面样例了展示如何利用量子dropout来避免在量子机器学习算法在训练中出现的过拟合问题,我们将dropout掉的逻辑门的参数设置为0来进行dropout。

首先是导入相应包

.. code-block::

    import pyvqnet 
    from pyvqnet.qnn.vqc import *
    import numpy as np
    from pyvqnet import tensor, kfloat32
    from sklearn.model_selection import train_test_split
    from matplotlib import ticker
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import MinMaxScaler
    from pyvqnet.nn import Parameter

设置全局变量

.. code-block::

    # 设置量子线路层数等相关全局变量
    n_qubits = 5
    inner_layers = 3
    layers = 3
    params_per_layer = n_qubits * inner_layers # 此时三个参数为全局变量, 若改成局部变量,注意样例使用地方修改
    
    # 设置模型训练相关参数
    epochs = 700
    n_run = 3
    seed =1234
    drop_rates = [(0.0, 0.0), (0.3, 0.2), (0.7, 0.7)]
    train_history = {}
    test_history = {}
    opt_params = {}

搭建简单的量子线路

.. code-block::

    from pyvqnet.qnn.vqc import ry, rz, rx, cnot

    def embedding(x, wires, qmachine):
        # Encodes the datum multiple times in the register,
        for i in wires:
            ry(qmachine, i, tensor.asin(x))
        for i in wires:
            rz(qmachine, i, tensor.acos(x ** 2))


    def var_ansatz(
        theta, wires, qmachine, rotations=[ry, rz, rx], entangler=cnot, keep_rotation=None
    ):

        # the length of `rotations` defines the number of inner layers
        N = len(wires)
        wires = list(wires)

        counter = 0
        # keep_rotations contains a list per each inner_layer
        for rots in keep_rotation:
            # we cicle over the elements of the lists inside keep_rotation
            for qb, keep_or_drop in enumerate(rots):
                rot = rotations[counter]  # each inner layer can have a different rotation

                angle = theta[counter * N + qb]
                # conditional statement implementing dropout
                # if `keep_or_drop` is negative the rotation is dropped
                if keep_or_drop < 0:
                    angle_drop = tensor.QTensor(0.0)
                else:
                    angle_drop = angle
                    
                rot(qmachine, wires[qb], angle_drop)
            for qb in wires[:-1]:
                entangler(qmachine, wires=[wires[qb], wires[qb + 1]])
            counter += 1

    def qnn_circuit(x, theta, keep_rot, n_qubits, layers, qm):
        for i in range(layers):
            embedding(x, wires=range(n_qubits), qmachine=qm)

            keep_rotation = keep_rot[i]

            var_ansatz(
                theta[i * params_per_layer : (i + 1) * params_per_layer],
                wires=range(n_qubits),qmachine=qm,
                entangler=cnot,
                keep_rotation=keep_rotation,
            )
        
        return qm

生成dropout列表,根据dropout列表来对量子线路中的逻辑门随机dropout

.. code-block::

    def make_dropout(rng, layer_drop_rate, rot_drop_rate, layers):
        drop_layers = []

        for lay in range(layers):
            out = np.random.choice(np.array(range(2)), p=np.array([1 - layer_drop_rate, layer_drop_rate]))

            if out == 1:  # 需dropout的层
                drop_layers.append(lay)

        keep_rot = []

        for i in range(layers):
            # 每个列表分为层
            # 这与我们使用的 QNN 相关
            keep_rot_layer = [list(range(n_qubits)) for j in range(1, inner_layers + 1)]

            if i in drop_layers:  # 如果需要在这一层应用 dropout
                keep_rot_layer = [] 
                inner_keep_r = [] 
                for param in range(params_per_layer):
                    # 每个旋转在层内有概率 p=rot_drop_rate 被丢弃
                    # 根据这个概率,我们为每个参数(旋转)采样
                    # 是否需要丢弃它
                    out = np.random.choice(np.array(range(2)), p=np.array([1 - rot_drop_rate, rot_drop_rate]))

                    if out == 0:  # 如果需要保留
                        inner_keep_r.append(param % n_qubits)  # % 是必须的,因为我们逐层工作
                    else:  # 如果旋转需要丢弃
                        inner_keep_r.append(-1)

                    if param % n_qubits == n_qubits - 1:  # 如果是寄存器的最后一个量子比特
                        keep_rot_layer.append(inner_keep_r)
                        inner_keep_r = []

            keep_rot.append(keep_rot_layer)

        return np.array(keep_rot)

将量子线路添加至量子神经网络模块

.. code-block::

    from pyvqnet.qnn.vqc import ry, rz, rx, cnot

    class QNN(pyvqnet.nn.Module):
        
        def __init__(self, layers):
            super(QNN, self).__init__()
            self.qm = QMachine(n_qubits, dtype=pyvqnet.kcomplex64)
            self.para = Parameter((params_per_layer * layers,))
            self.ma = MeasureAll(obs={"Z0":1})

        def forward(self, x:QTensor, keep_rot):
            self.qm.reset_states(x.shape[0])
            qm = qnn_circuit(x, self.para, keep_rot, n_qubits, layers, self.qm)
            x = self.ma(qm)
            return x

制作sin数据集

.. code-block::

    from pyvqnet.qnn.vqc import ry, rz, rx, cnot

    def make_sin_dataset(dataset_size=100, test_size=0.4, noise_value=0.4, plot=False):
        """1D regression problem y=sin(x*\pi)"""
        # x-axis
        x_ax = np.linspace(-1, 1, dataset_size)
        y = [[np.sin(x * np.pi)] for x in x_ax]
        np.random.seed(123)
        # noise vector
        noise = np.array([np.random.normal(0, 0.5, 1) for i in y]) * noise_value
        X = np.array(x_ax)
        y = np.array(y + noise)  # apply noise

        # split the dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=40, shuffle=True
        )

        X_train = X_train.reshape(-1, 1)
        X_test = X_test.reshape(-1, 1)


        return X_train, X_test, y_train, y_test

    X, X_test, y, y_test = make_sin_dataset(dataset_size=20, test_size=0.25)


    scaler = MinMaxScaler(feature_range=(-1, 1))
    y = scaler.fit_transform(y)
    y_test = scaler.transform(y_test)

    fig, ax = plt.subplots()
    plt.plot(X, y, "o", label="Training")
    plt.plot(X_test, y_test, "o", label="Test")

    plt.plot(
        np.linspace(-1, 1, 100),
        [np.sin(x * np.pi) for x in np.linspace(-1, 1, 100)],
        linestyle="dotted",
        label=r"$\sin(x)$",
    )
    plt.ylabel(r"$y = \sin(\pi\cdot x) + \epsilon$")
    plt.xlabel(r"$x$")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
    plt.legend()

    plt.show()


.. image:: ./images/dropout_sin.png
   :width: 600 px
   :align: center

|

模型训练代码

.. code-block::


    from pyvqnet.qnn.vqc import ry, rz, rx, cnot

    for layer_drop_rate, rot_drop_rate in drop_rates:
        costs_per_comb = []
        test_costs_per_comb = []
        opt_params_per_comb = []
        # 多次执行
        for tmp_seed in range(seed, seed + n_run):
            
            rng = np.random.default_rng(tmp_seed)
            assert len(X.shape) == 2  # X must be a matrix

            assert X.shape[0] == y.shape[0]  # compatibility check

            # lists for saving single run training and test cost trend
            costs = []
            test_costs = []
            model = QNN(layers)
            optimizer = pyvqnet.optim.Adam(model.parameters(), lr=0.001)
            loss = pyvqnet.nn.MeanSquaredError()
            
            for epoch in range(epochs):
                # 生成dropout列表
                keep_rot = make_dropout(rng, layer_drop_rate, rot_drop_rate, layers)
                # 更新rng
                rng = np.random.default_rng(tmp_seed)
                
                optimizer.zero_grad()
                data, label = QTensor(X,requires_grad=True,dtype=kfloat32), QTensor(y,
                                                    dtype=kfloat32,
                                                    requires_grad=False)

                result = model(data, keep_rot)
                cost = loss(label, result)
                costs.append(cost)
                cost.backward()
                optimizer._step()

                ## 测试
                keep_rot = np.array(
                    [
                        [list(range((n_qubits))) for j in range(1, inner_layers + 1)]
                        for i in range(layers)
                    ]
                )
                
                
                data_test, label_test = QTensor(X_test,requires_grad=True,dtype=kfloat32), QTensor(y_test,
                                                    dtype=kfloat32,
                                                    requires_grad=False)
                result_test = model(data_test, keep_rot)
                test_cost = loss(label_test, result_test)
                test_costs.append(test_cost)
                
                if epoch % 5 == 0:
                    print(
                        f"{layer_drop_rate:.1f}-{rot_drop_rate:.1f} ",
                        f"run {tmp_seed-seed} - epoch {epoch}/{epochs}",
                        f"--- Train cost:{cost}",
                        f"--- Test cost:{test_cost}",
                        end="\r",
                    )

            costs_per_comb.append(costs)
            test_costs_per_comb.append(test_costs)
            opt_params_per_comb.append(model.parameters())

        train_history[(layer_drop_rate, rot_drop_rate)] = costs_per_comb
        test_history[(layer_drop_rate, rot_drop_rate)] = test_costs_per_comb
        opt_params[(layer_drop_rate, rot_drop_rate)] = opt_params_per_comb

    ## 0.0-0.0  run 0 - epoch 695/700 --- Train cost:0.3917597 --- Test cost:0.2427316
    ## 0.0-0.0  run 1 - epoch 695/700 --- Train cost:0.3917596 --- Test cost:0.2349882
    ## 0.0-0.0  run 2 - epoch 695/700 --- Train cost:0.3917597 --- Test cost:0.2103992
    ## 0.3-0.2  run 0 - epoch 695/700 --- Train cost:0.3920721 --- Test cost:0.2155183
    ## 0.3-0.2  run 1 - epoch 695/700 --- Train cost:0.3932508 --- Test cost:0.2353068
    ## 0.3-0.2  run 2 - epoch 695/700 --- Train cost:0.392473 --- Test cost:0.20580922
    ## 0.7-0.7  run 0 - epoch 695/700 --- Train cost:0.3922218 --- Test cost:0.2057379

通过在训练时对模型的参数们进行随机dropout方式,能够预防模型的过拟合问题,不过需要对dropout的概率进行合适的设计,不然也会导致模型训练结果不佳。

量子线路玻尔兹曼机
===================================


量子线路玻尔兹曼机（Quantum Circuit Born Machines, QCBMs） 在无监督生成建模中展现出前景，旨在通过纯量子态学习和表示经典数据集的概率分布。由于其高表达能力，它们备受欢迎。玻尔兹曼机利用量子波函数的概率解释，用纯量子态而非热分布（如玻尔兹曼机）来表示概率分布。这使得玻尔兹曼机能够通过对量子比特进行投影测量直接生成样本，提供了比吉布斯采样方法更快的替代方案。

对于一个数据集 :math:`\mathcal{D} = \{x\}` , 包含来自未知目标分布 :math:`\pi(x)` 的独立同分布样本，QCBM 用于生成与目标分布高度相似的样本。QCBM 将输入乘积态 :math:`|\textbf{0} \rangle` 转换为一个参数化量子态 :math:`|\psi_{\boldsymbol{\theta}}\rangle`。在计算基下测量这个输出态会产生比特样本 :math:`x \sim p_\theta(x)`.

.. math::

   p_{\boldsymbol{\theta}}(x) = |\langle x | \psi_{\boldsymbol{\theta}} \rangle|^2.

目标是使模型概率分布 :math:`p_{\boldsymbol{\theta}}` 与目标分布 :math:`\pi` 对齐。

在本例，我们将使用 VQNet 实现一个基于梯度的 QCBM 算法。我们将描述模型和学习算法，然后将其应用于 :math:`3 \times 3` 条纹和格子数据集以及双高斯峰。

为了训练 QCBM，我们使用平方最大平均差异（MMD）作为损失函数:

.. math::

    \mathcal{L}(\boldsymbol{\theta}) = \left|\sum_{x} p_{\boldsymbol{\theta}}(x) \phi(x)- \sum_{x} \pi(x) \phi(x)  \right|^2,

其中 :math:`\phi(x)` 将 :math:`x` 映射到一个更大的特征空间。使用核函数 :math:`K(x,y) = \phi(x)^T\phi(y)` 允许我们在一个低维空间中工作。
我们为此目的使用了径向基函数（RBF）核，其定义为：

.. math::

    K(x,y) = \frac{1}{c}\sum_{i=1}^c \exp \left( \frac{|x-y|^2}{2\sigma_i^2} \right).

这里，:math:`\sigma_i` 是控制高斯核宽度的带宽参数。当且仅当 :math:`p_{\boldsymbol{\theta}}` 逼近 :math:`\pi` 时，:math:`\mathcal{L}` 逼近于零。

 :math:`K(x,y)` 形式的损失函数如下：

.. math::

    \mathcal{L} = \underset{x, y \sim p_{\boldsymbol{\theta}}}{\mathbb{E}}[{K(x,y)}]-2\underset{x\sim p_{\boldsymbol{\theta}},y\sim \pi}{\mathbb{E}}[K(x,y)]+\underset{x, y \sim \pi}{\mathbb{E}}[K(x, y)]
 

.. code-block::

    import matplotlib.pyplot as plt

    import numpy as np
    import pyvqnet
    from pyvqnet import tensor
    from pyvqnet.qnn.vqc import VQC_StronglyEntanglingTemplate,QMachine,Probability,QModule
    from pyvqnet.optim import Adam
    from pyvqnet.utils import set_random_seed

    # this definition of MMD, QCBM and QC
    class MMD:
        def __init__(self, scales, space):
            gammas = 1 / (2 * (scales**2))
            sq_dists = tensor.abs(space.reshape([-1,1]) - space.reshape([1,-1])) ** 2
            tl = [tensor.exp(-gamma * sq_dists) for gamma in gammas]
            self.K = sum(tl) / len(scales)
            self.scales = scales

        def k_expval(self, px, py):
            # Kernel expectation value
            d1 = px @ self.K
    
            d1 = d1.reshape([d1.shape[0],1,-1])
            py = py.reshape([py.shape[0],-1,1])
            d2  = d1 @ py
            #(b,1,1)
            return d2.reshape((d2.shape[0],1))

        def __call__(self, px, py):
            pxy = px - py
            #(b,2**n)
            return self.k_expval(pxy, pxy)


    
    class QCBM(QModule):

        def __init__(self, circ, mmd, py):
            super().__init__()
            self.circ = circ
            self.mmd = mmd
            self.py = py  # target distribution π(x)


        def forward(self, x, *args, **kwargs):
            px = self.circ(x)
            return self.mmd(px, self.py), px

    class QC(QModule):
        def __init__(self,n_qubits,cir):
            super().__init__()
            self.n_qubits = n_qubits
            self.cir =cir
            self.qm = QMachine(n_qubits)
        def forward(self, x, *args, **kwargs):
            self.qm.reset_states(1)
            self.cir(self.qm)
            p = Probability(wires=list(range(self.n_qubits)))
            px = p(self.qm)
            return px


    def get_bars_and_stripes(n):
        bitstrings = [list(np.binary_repr(i, n))[::-1] for i in range(2**n)]
        bitstrings = np.array(bitstrings, dtype=int)

        stripes = bitstrings.copy()
        stripes = np.repeat(stripes, n, 0)
        stripes = stripes.reshape(2**n, n * n)

        bars = bitstrings.copy()
        bars = bars.reshape(2**n * n, 1)
        bars = np.repeat(bars, n, 1)
        bars = bars.reshape(2**n, n * n)
        return np.vstack((stripes[0 : stripes.shape[0] - 1], bars[1 : bars.shape[0]]))


    n = 3
    size = n**2
    data = get_bars_and_stripes(n)

    sample = data[1].reshape(n, n)


    #我们计算了有效配置所表示的整数。我们稍后将使用它们来评估 QCBM 的性能。
    #我们可以计算目标概率分布 :math:\pi(x)，它在下方进行了可视化。


    bitstrings = []
    nums = []
    for d in data:
        bitstrings += ["".join(str(int(i)) for i in d)]
        nums += [int(bitstrings[-1], 2)]

    probs = np.zeros([2**size])
    probs[nums] = 1 / len(data)


    n_qubits = size
    
    n_layers = 6

    set_random_seed(1)
    ser_cir = VQC_StronglyEntanglingTemplate(n_layers,n_qubits)


    bandwidth = tensor.QTensor([0.25, 0.5, 1])

    space = tensor.arange(0,2**n_qubits,dtype=pyvqnet.kfloat32)

    mmd = MMD(bandwidth, space)
    #模型定义
    qc =QC(n_qubits,ser_cir)

    qcbm = QCBM(qc, mmd, tensor.QTensor(probs,dtype=pyvqnet.kfloat32))
    #优化器定义
    opt = Adam(qcbm.parameters(),lr=0.1)


    #优化函数
    x = tensor.QTensor([1.0])   # QCBM takes no input; the module call needs an argument
    def update_step(qmodel):
        opt.zero_grad()
        loss_val, qcbm_probs = qmodel(x)
        loss_val.backward()
        opt.step()

        qcbm_probs = qcbm_probs.numpy()
        py =  qmodel.py.numpy()
        kl_div = -np.sum(py * np.nan_to_num(np.log(qcbm_probs /py)))
        return   loss_val, kl_div


    history = []
    divs = []

    #start train with optim and qcbm
    n_iterations = 100

    for i in range(n_iterations):
        loss_val, kl_div = update_step(qcbm)

        if i % 10 == 0:
            print(f"Step: {i} Loss: {loss_val} KL-div: {kl_div}")

        history.append(loss_val.numpy().flatten())
        divs.append(kl_div)

    
    # 可视化损失函数以及KL散度


    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].plot(history)
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel("MMD Loss")

    ax[1].plot(divs, color="green")
    ax[1].set_xlabel("Iteration")
    ax[1].set_ylabel("KL Divergence")
    plt.show()


    qcbm_probs = qcbm.circ(x).numpy()

    plt.figure(figsize=(12, 5))

    plt.bar(
        np.arange(2**size),
        probs,
        width=2.0,
        label=r"$\pi(x)$",
        alpha=0.4,
        color="tab:blue",
    )
    plt.bar(
        np.arange(2**size),
        qcbm_probs.reshape(qcbm_probs.shape[1]),
        width=2.0,
        label=r"$p_\theta(x)$",
        alpha=0.9,
        color="tab:green",
    )

    plt.xlabel("Samples")
    plt.ylabel("Prob. Distribution")

    plt.xticks(nums, bitstrings, rotation=80)
    plt.legend(loc="upper right")
    plt.subplots_adjust(bottom=0.3)
    plt.show()

    Step: 0 Loss: 
    [[0.0712946]]
    <QTensor [1, 1] DEV_CPU float32> KL-div: 4.144454479217529
    Step: 10 Loss: 
    [[0.043952]]
    <QTensor [1, 1] DEV_CPU float32> KL-div: 1.584778070449829
    Step: 20 Loss: 
    [[0.0375699]]
    <QTensor [1, 1] DEV_CPU float32> KL-div: 1.3772146701812744
    Step: 30 Loss: 
    [[0.0326503]]
    <QTensor [1, 1] DEV_CPU float32> KL-div: 1.1701034307479858
    Step: 40 Loss: 
    [[0.0284262]]
    <QTensor [1, 1] DEV_CPU float32> KL-div: 0.9935445189476013
    Step: 50 Loss: 
    [[0.025721]]
    <QTensor [1, 1] DEV_CPU float32> KL-div: 0.9313041567802429
    Step: 60 Loss: 
    [[0.0167068]]
    <QTensor [1, 1] DEV_CPU float32> KL-div: 0.7336779832839966
    Step: 70 Loss: 
    [[0.008169]]
    <QTensor [1, 1] DEV_CPU float32> KL-div: 0.34903156757354736
    Step: 80 Loss: 
    [[0.0048605]]
    <QTensor [1, 1] DEV_CPU float32> KL-div: 0.2442738115787506
    Step: 90 Loss: 
    [[0.0030521]]
    <QTensor [1, 1] DEV_CPU float32> KL-div: 0.1849963366985321

将目标概率分布与 QCBM 预测结果进行比较，如下图：

.. image:: ./images/qcbm.png
   :width: 600 px
   :align: center

|


基于QGRU 进行时序数据预测
===================================
`论文 <https://ieeexplore.ieee.org/abstract/document/10806779>`__ 实现了一种新型的 QRNN 模型，它可以作为 QRNN 的典型模型。
其中，量子循环块 (QRB) 以硬件高效的方式构建，并通过交错堆叠 QRB 来构建 QRNN，这可以大大降低算法对量子器件相干时间的要求。
以下示例基于torch后端（需要安装torch）搭建了一个QGRU模型进行时序数据预测。此外需要下载示例数据 :download:`ba.csv <images/ba.csv>` 到本地。

.. code-block::

    
    import pyvqnet.qnn.vqc as vqc
    from pyvqnet.nn import ParameterList,Parameter, ParameterDict
    import numpy as np
    from typing import Tuple, List, Iterator

    # 首先使用pyvqnet.vqc的接口构建含参量子逻辑线路的计算部分。
    def pqc_circuit(q_machine, n_qubits, params, wires):
        
        for wire in wires:
            vqc.hadamard(q_machine, wires=wire)

        for i in range(n_qubits-1):
            vqc.cnot(q_machine, wires=[wires[i], wires[i+1]])
        vqc.cnot(q_machine,  wires=[wires[-1], wires[0]])

        if n_qubits == 2:
            vqc.cnot(q_machine, wires=[1, 0])
            vqc.cnot(q_machine, wires=[0, 1])
        else:
            for i in range(n_qubits):
                vqc.cnot(q_machine, wires=[wires[(i+2)%n_qubits], wires[i]])

        param_idx = 0
        for wire in wires:
            vqc.rx(q_machine,  wires=wire, params = params[param_idx])
            param_idx += 1
            vqc.rz(q_machine,  wires=wire, params = params[param_idx])
            param_idx += 1
            vqc.rx(q_machine, wires=wire, params = params[param_idx])
            param_idx += 1

    #接着构建量子qgru线路部分
    def gru_circuit(q_machine, qubits, encoder_params, pqc_params):

        vqc.ry(q_machine, wires=qubits[1], params = encoder_params)
        vqc.ry(q_machine, wires=qubits[3] , params = encoder_params)
        vqc.ry(q_machine,  wires=qubits[6], params = encoder_params)

        pqc_circuit(q_machine, 2, pqc_params['a'], [qubits[1], qubits[2]])
        pqc_circuit(q_machine,2, pqc_params['b'], [qubits[3], qubits[4]])
        pqc_circuit(q_machine,2,  pqc_params['c'], [qubits[0], qubits[1]])
        pqc_circuit(q_machine,2, pqc_params['d'], [qubits[4], qubits[5]])
        pqc_circuit(q_machine,2, pqc_params['e'], [qubits[5], qubits[6]])
        pqc_circuit(q_machine, 2, pqc_params['f'], [qubits[2], qubits[5]])

        pqc_circuit(q_machine, 4, pqc_params['g'], [qubits[0], qubits[1], qubits[2], qubits[5]])

    #由于到相邻时刻之间，QGRU 的比特之间有交叉，我们构造一个函数来生成不同时刻 QGRU 所作用的量子比特。注意到对于长度为 x_length 的序列，共需要 4 + 3 * x_length 个量子比特，
    # 我们先将起始时刻编码隐藏状态的 4 个比特定义为 q_0\sim q_3, 而将其余比特作为 “辅助比特” 不断添加进来。

    def get_apply_qubits(x_length):
        
        qubits = []
        aux_qubits = list(range(4, 4 + 3 * x_length))
        j = 3  # aux 计数
        qubits = [[0, 4, 1, 5, 2, 3, 6]]

        for i in range(x_length - 1):
            tem = [qubits[-1][0], aux_qubits[j], qubits[-1][1], aux_qubits[j+1], 
                qubits[-1][2], qubits[-1][5], aux_qubits[j+2]]
            qubits.append(tem)
            j += 3
        return qubits

    """完整的 QGRNN 电路"""
    def qgrnn_circuit(qm, x, pqc_params):
        
        x_length = x.shape[1]
        qubit_sets = get_apply_qubits(x_length)
        
        for i in range(x_length):
            # 每个时间步使用对应的编码参数
            gru_circuit(qm,qubit_sets[i], 
                    encoder_params=x[:,i],
                    pqc_params=pqc_params)


    #数据集构建
    class NumpyDataset:
        def __init__(self, data: Tuple[np.ndarray, np.ndarray], batch_size: int = 1, shuffle: bool = False):
            
            self.x, self.y = data
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.num_samples = len(self.x)
            self.indices = np.arange(self.num_samples)
            
            if self.shuffle:
                np.random.shuffle(self.indices)
        
        def __iter__(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
            self.current = 0
            return self
        
        def __next__(self) -> Tuple[np.ndarray, np.ndarray]:
            if self.current >= self.num_samples:
                raise StopIteration
            
            end = min(self.current + self.batch_size, self.num_samples)
            batch_indices = self.indices[self.current:end]
            
            batch_x = self.x[batch_indices]
            batch_y = self.y[batch_indices]
            
            self.current = end
            return batch_x, batch_y
        
        def __len__(self) -> int:
            return (self.num_samples + self.batch_size - 1) // self.batch_size

    def get_dataset_numpy(file_name: str = 'ba', x_length: int = 5, rate: float = 0.8, batch_size: int = 4) -> Tuple[NumpyDataset, NumpyDataset, NumpyDataset]:
        
    
        data = np.loadtxt(f'{file_name}.csv', delimiter=',', skiprows=1, usecols=[4])
        
        # 数据标准化到 [-1, 1]
        min_val, max_val = data.min(), data.max()
        scaled_data = 2 * ((data - min_val) / (max_val - min_val)) - 1
        
        # 创建时间序列样本
        x, y = [], []
        size = len(data)
        for i in range(size - x_length):
            x.append(scaled_data[i:i + x_length])
            y.append(scaled_data[i + x_length])
        
        x = np.array(x)
        y = np.array(y).reshape([-1,1])
        
        # 划分数据集
    
        point1 = int(rate * size)
        
        train_data = (x[:point1], y[:point1])
        
        test_data = (x[point1:], y[point1:])
        
        # 创建数据集对象
        train_dataset = NumpyDataset(train_data, batch_size=batch_size, shuffle=True)
        
        test_dataset = NumpyDataset(test_data, batch_size=8)
        
        return train_dataset,   test_dataset


    ##################################################

    file_name = 'ba'
    x_length = 4
    rate = 0.8
    batch_size = 16
    epoch = 1
    nq = 16
    train_dataset, test_dataset = get_dataset_numpy(file_name, x_length, rate, batch_size)
    pqc_params = ParameterDict({
            'a': Parameter([6]),  # 2-qubit PQC
            'b': Parameter([6]),
            'c': Parameter([6]),
            'd': Parameter([6]),
            'e': Parameter([6]),
            'f': Parameter([6]),
            'g': Parameter([12])  # 4-qubit PQC
        })

    """
    接下来，我们装配并训练模型，包括线路、模拟器、哈密顿量、网络层、优化器、损失函数。本文使用 $q_3$ 的期望值作为预测依据，故而将哈密顿量设为了 $Z_3$。
    """
    class QM(vqc.QModule):
        def __init__(self, nq = 4, name=""):
            super().__init__(name)
            self.qm = vqc.QMachine(nq)
            
            self.pqc_params = pqc_params
            self.w = Parameter([1])
            self.ma = vqc.MeasureAll({"Z3":1})
        def forward(self,x):
            self.qm.reset_states(x.shape[0]
            )
            qgrnn_circuit(self.qm, x, pqc_params)
            y =self.ma(self.qm)
            return y*self.w
    #定义模型
    model =QM(nq)
    #模型训练过程
    from pyvqnet.optim import Adam
    from pyvqnet.nn import MeanSquaredError
    from pyvqnet import QTensor,kfloat32
    mse = MeanSquaredError()
    optim = Adam(model.parameters())
    for e in range(epoch):
        for i, (batch_x, batch_y) in enumerate(train_dataset):
            optim.zero_grad()
            pred = model(QTensor(batch_x,dtype=kfloat32))
            loss = mse(QTensor(batch_y,dtype=kfloat32),pred)
            loss.backward()
            optim.step()
            print(loss)