import matplotlib.pyplot as plt
from matplotlib import rcParams

# 使用系统默认字体
rcParams.update({
    "axes.unicode_minus": False,
    "axes.labelsize": 10,
    "font.size": 10,
})


def plot(instance, path, *results):
    plotColor = ["#0000FF", "#FF3030"]

    maxIter = [res.config["max_generations"] for res in results][0]
    envChangeFrequency = [res.config["env_change_freq"] for res in results][0]
    if len(set([res.config["max_generations"] for res in results])) > 1 or len(set([res.config["env_change_freq"] for res in results])) > 1:
        raise RuntimeError("参数设置错误！")

    iters = [i for i in range(maxIter)]
    styles = ["-.", "-"]
    for idx, res in enumerate(results):
        objVals = [res[5] for res in res.midRes]
        plt.plot(iters, objVals, linewidth=1.6, color=plotColor[idx], linestyle=styles[idx])

    plt.tick_params(labelsize=8)
    plt.xlabel('Iteration')
    plt.ylabel('Objective Value')
    names = ["QHH" if res.algoName == "QHH" else "GA" for res in results]
    plt.legend(names, loc="upper right")
    fig_name = path + "cg.svg"
    plt.savefig(fig_name, bbox_inches='tight')
    plt.clf()

