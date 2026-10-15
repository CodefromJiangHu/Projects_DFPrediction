import numpy as np
from sko.tools import func_transformer
import matplotlib.pyplot as plt

# AVOA 相关的库
from OptimalAlgrithms_AVOA import AVA as opl_AVOA
from OptimalAlgrithms_AFT import AFT as opl_AFT
from OptimalAlgrithms_QPSO import QPSO as opl_QPSO

def sampleGeneartor():
    X = np.arange(0, 5, 0.01)
    Y = X**3 - 4*X**2 + 1*X - 3
    e = np.random.normal(0, 2, 500)
    Y = Y + e
    plt.scatter(X, Y, 0.5)
    return X, Y

# region 1、Whale Optimization Algorithm
class woa():
    # 初始化
    def __init__(self, fitFunc, LB=np.array([-5, -5, -5, -5]), \
                 UB=np.array([5, 5, 5, 5]), dim=4, b=1, whale_num=20, max_iter=500):
        # self.fitFunc = func_transformer(fitFunc)

        self.fitFunc = fitFunc
        # self.X_train = X_train
        # self.Y_train = Y_train
        self.LB = LB
        self.UB = UB
        self.dim = dim
        self.whale_num = whale_num
        self.max_iter = max_iter
        self.b = b
        # Initialize the locations of whale
        self.X = np.random.uniform(0, 1, (whale_num, dim)) * (UB - LB) + LB
        self.gBest_score = np.inf
        self.gBest_curve = np.zeros(max_iter)
        self.gBest_X = np.zeros(dim)

        # 适应度函数

    # def fitFunc(self, input):
    #     a = input[0];
    #     b = input[1];
    #     c = input[2];
    #     d = input[3]
    #     Y_Hat = a * self.X_train ** 3 + b * self.X_train ** 2 + c * self.X_train + d
    #     fitFunc = np.sum((Y_Hat - self.Y_train) ** 2) / np.shape(Y_Hat)[0]
    #     return fitFunc
    #
    #     # 优化模块

    def opt(self):
        t = 0
        while t < self.max_iter:
            for i in range(self.whale_num):
                self.X[i, :] = np.clip(self.X[i, :], self.LB, self.UB)  # Check boundries
                fitness = self.fitFunc(self.X[i, :])
                # Update the gBest_score and gBest_X
                if fitness < self.gBest_score:
                    self.gBest_score = fitness
                    self.gBest_X = self.X[i, :].copy()

            a = 2 * (self.max_iter - t) / self.max_iter
            # Update the location of whales
            for i in range(self.whale_num):
                p = np.random.uniform()
                R1 = np.random.uniform()
                R2 = np.random.uniform()
                A = 2 * a * R1 - a
                C = 2 * R2
                l = 2 * np.random.uniform() - 1

                if p >= 0.5:
                    D = abs(self.gBest_X - self.X[i, :])
                    self.X[i, :] = D * np.exp(self.b * l) * np.cos(2 * np.pi * l) + self.gBest_X
                else:
                    if abs(A) < 1:
                        D = abs(C * self.gBest_X - self.X[i, :])
                        self.X[i, :] = self.gBest_X - A * D
                    else:
                        rand_index = np.random.randint(low=0, high=self.whale_num)
                        X_rand = self.X[rand_index, :]
                        D = abs(C * X_rand - self.X[i, :])
                        self.X[i, :] = X_rand - A * D

            self.gBest_curve[t] = self.gBest_score
            if (t % 100 == 0):
                print('At iteration: ' + str(t))
            t += 1
        return self.gBest_curve, self.gBest_X
# endregion


#region 2、Afican Vulture Optimization Algorithm
class avoa():
    # 初始化
    def __init__(self, fitFunc, LB=np.array([-5, -5, -5, -5]), \
                 UB=np.array([5, 5, 5, 5]), dim=4, pop=20, max_iter=500):
        # self.fitFunc = func_transformer(fitFunc)

        self.fitFunc = fitFunc
        # self.X_train = X_train
        # self.Y_train = Y_train
        self.LB = LB.flatten() # 需要压扁为1维数组
        self.UB = UB.flatten() # 需要压扁为1维数组
        self.dim = dim
        self.pop = pop
        self.max_iter = max_iter
        # Initialize the locations of whale
        # self.X = np.random.uniform(0, 1, (pop, dim)) * (UB - LB) + LB
        self.gBest_score = np.inf
        self.gBest_curve = np.zeros(max_iter)
        self.gBest_X = np.zeros(dim)
        # 适应度函数

    def opt(self):
        Curve, GbestPositon, GbestScore = opl_AVOA(self.pop, self.dim, self.LB, self.UB, self.max_iter, self.fitFunc)  # Afican Vulture Optimization Algorithm
        self.gBest_X = GbestPositon.flatten()
        self.gBest_curve = Curve.flatten()
        return self.gBest_curve, self.gBest_X

#endregion

#region 3、Ali baba and the Forty Thieves (AFT) algorithm
class aft():
    # 初始化
    def __init__(self, fitFunc, LB=np.array([-5, -5, -5, -5]), \
                 UB=np.array([5, 5, 5, 5]), dim=4, pop_Thieves=20, max_iter=500):
        # self.fitFunc = func_transformer(fitFunc)

        self.fitFunc = fitFunc
        # self.X_train = X_train
        # self.Y_train = Y_train
        self.LB = LB.flatten()  # 需要压扁为1维数组
        self.UB = UB.flatten()  # 需要压扁为1维数组
        self.dim = dim
        self.pop = pop_Thieves
        self.max_iter = max_iter
        # Initialize the locations of whale
        # self.X = np.random.uniform(0, 1, (pop, dim)) * (UB - LB) + LB
        self.gBest_score = np.inf
        self.gBest_curve = np.zeros(max_iter)
        self.gBest_X = np.zeros(dim)
        # 适应度函数
    def opt(self):
        Curve, GbestPositon, GbestScore = opl_AFT(self.pop, self.max_iter,  self.LB, self.UB, self.dim,
                                                   self.fitFunc)  # Afican Vulture Optimization Algorithm
        self.gBest_X = GbestPositon.flatten()
        self.gBest_curve = Curve.flatten()
        return self.gBest_curve, self.gBest_X


#endregion


#region 4、Ali baba and the Forty Thieves (QPSO) algorithm
"""
量子粒子群优化（QPSO）算法是一种基于粒子群优化（PSO）的改进算法，其灵感来源于量子力学和量子行为。QPSO通过引入量子概念，提高了搜索空间的覆盖能力，从而更有效地找到最优解。下面是使用Python实现QPSO算法的基本步骤：
初始化：设定粒子的数量、位置和速度。在QPSO中，由于量子行为，粒子没有明确的速度和位置，而是概率分布。
定义目标函数：这是需要优化的函数。
更新粒子：在QPSO中，粒子的位置更新依据量子行为和概率分布。
评估粒子：使用目标函数评估每个粒子的适应度。
更新全局最优和个体最优：根据粒子的适应度，更新个体最优位置和全局最优位置。
重复迭代：重复步骤3至5，直到满足结束条件（如达到最大迭代次数或适应度达到预设阈值）。
"""
# class QPSO:
#     def __init__(self, objective_func, particle_size, dimensions, max_iter):
#         self.objective_func = objective_func
#         self.particle_size = particle_size
#         self.dimensions = dimensions
#         self.max_iter = max_iter
#         self.particles_position = np.random.rand(self.particle_size, self.dimensions)
#         self.pbest_position = self.particles_position.copy()
#         self.pbest_value = np.full((self.particle_size,), float('inf'))
#         self.gbest_value = float('inf')
#         self.gbest_position = np.zeros(self.dimensions)
#
#     def update_particles(self):
#         for i in range(self.particle_size):
#             fitness = self.objective_func(self.particles_position[i])
#
#             # Update individual best
#             if fitness < self.pbest_value[i]:
#                 self.pbest_value[i] = fitness
#                 self.pbest_position[i] = self.particles_position[i].copy()
#
#             # Update global best
#             if fitness < self.gbest_value:
#                 self.gbest_value = fitness
#                 self.gbest_position = self.particles_position[i].copy()
#
#         # Update particle position
#         for i in range(self.particle_size):
#             u = np.random.rand(self.dimensions)
#             mbest = np.mean(self.pbest_position, axis=0)
#             phi = np.random.rand(self.dimensions)
#             self.particles_position[i] = phi * self.pbest_position[i] + (1 - phi) * self.gbest_position + \
#                                          np.log(1 / u) * (mbest - self.particles_position[i])
#
#     def run(self):
#         for _ in range(self.max_iter):
#             self.update_particles()
#         return self.gbest_value, self.gbest_position
#
#
# # Example objective function (Rosenbrock function)
# def objective_function(x):
#     return sum(100.0 * (x[1:] - x[:-1] ** 2.0) ** 2.0 + (1 - x[:-1]) ** 2.0)


class qpso():
    # 初始化
    def __init__(self, fitFunc, LB=np.array([-5, -5, -5, -5]), \
                 UB=np.array([5, 5, 5, 5]), dim=4, pop=20, max_iter=500):
        # self.fitFunc = func_transformer(fitFunc)

        self.fitFunc = fitFunc
        # self.X_train = X_train
        # self.Y_train = Y_train
        self.LB = LB.flatten() # 需要压扁为1维数组
        self.UB = UB.flatten() # 需要压扁为1维数组
        self.dim = dim
        self.pop = pop
        self.max_iter = max_iter
        # Initialize the locations of whale
        # self.X = np.random.uniform(0, 1, (pop, dim)) * (UB - LB) + LB
        self.gBest_score = np.inf
        self.gBest_curve = np.zeros(max_iter)
        self.gBest_X = np.zeros(dim)
        # 适应度函数

    def opt(self):
        Curve, GbestPositon, GbestScore = opl_QPSO(self.pop, self.dim, self.LB, self.UB, self.max_iter, self.fitFunc).run()  # Afican Vulture Optimization Algorithm
        self.gBest_X = GbestPositon.flatten()
        self.gBest_curve = Curve.flatten()
        return self.gBest_curve, self.gBest_X

#endregion



# the object function for test
def fitFunc(input):
    a = input[0];
    b = input[1];
    c = input[2];
    d = input[3]
    X_train = X
    Y_train = Y
    Y_Hat = a * X_train ** 3 + b * X_train ** 2 + c * X_train + d
    fitFunc = np.sum((Y_Hat - Y_train) ** 2) / np.shape(Y_Hat)[0]
    return fitFunc

    # 优化模块

if __name__ == '__main__':
    # 1、鲸鱼优化算法
    flag_WOA = False
    # 2、非洲秃鹰算法
    flag_AVOA = False
    # 3、阿里巴巴和四十大盗算法
    flag_AFT = False
    # 4、量子粒子群优化算法
    flag_QPSO = True
    if flag_WOA:
        X, Y = sampleGeneartor()
        fitnessCurve, para = woa(fitFunc, dim=4, whale_num=60, max_iter=2000,LB=np.array([-5.0,-5.0,-5.0,-5.0]),UB=np.array([5,5,5,5])).opt()
        yPre = para[0] * X ** 3 + para[1] * X ** 2 + para[2] * X + para[3]
        plt.scatter(X, yPre, 0.5)
        plt.figure()
        plt.plot(fitnessCurve, linewidth='0.5')
        plt.show()

    if flag_AVOA:
        X, Y = sampleGeneartor()
        fitnessCurve, para = avoa(fitFunc, dim=4, pop=60, max_iter=2000, LB=np.array([-5.0, -5.0, -5.0, -5.0]),
                                 UB=np.array([5, 5, 5, 5])).opt()
        yPre = para[0] * X ** 3 + para[1] * X ** 2 + para[2] * X + para[3]
        plt.scatter(X, yPre, 0.5)
        plt.figure()
        plt.plot(fitnessCurve, linewidth='0.5')
        plt.show()

    if flag_AFT:
        X, Y = sampleGeneartor()
        fitnessCurve, para = aft(fitFunc, dim=4, pop=60, max_iter=2000, LB=np.array([-5.0, -5.0, -5.0, -5.0]),
                                  UB=np.array([5, 5, 5, 5])).opt()
        yPre = para[0] * X ** 3 + para[1] * X ** 2 + para[2] * X + para[3]
        plt.scatter(X, yPre, 0.5)
        plt.figure()
        plt.plot(fitnessCurve, linewidth='0.5')
        plt.show()

    if flag_QPSO:
        X, Y = sampleGeneartor()
        fitnessCurve, para = qpso(fitFunc, dim=4, pop=60, max_iter=2000, LB=np.array([-5.0, -5.0, -5.0, -5.0]),
                                 UB=np.array([5, 5, 5, 5])).opt()
        yPre = para[0] * X ** 3 + para[1] * X ** 2 + para[2] * X + para[3]
        plt.scatter(X, yPre, 0.5)
        plt.figure()
        plt.plot(fitnessCurve, linewidth='0.5')
        plt.show()
