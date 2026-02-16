#選択したファイルから選択した横軸に対する縦軸を全点プロットする
#コラプス有無で色分けしている
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

red_patch = mpatches.Patch(color='red', label='collapse')
blue_patch = mpatches.Patch(color='blue', label='No collapse')

path = "/Users/tanabeeito/Desktop/卒業研究/result/1chmag_result/N=1024/result.csv"
df = pd.read_csv(path)
df = df[df["plasma"] == 1]
df = df[df["Irmp"] != 0]

# 横軸
time = df["sudden_change"]

# 縦軸
features = ["Vloop", "phase", "amp", "coherence","q_mean"]

plt.figure(figsize=(10, 3 * len(features)))

for i, feat in enumerate(features, 1):
    plt.subplot(len(features), 1, i)
    plt.scatter(time, df[feat], s=20, alpha=0.7,
                c=df["valid"], cmap="coolwarm")
    plt.ylabel(feat, fontsize=20)
    
    # x軸の設定
    if i != len(features):
        plt.tick_params(labelbottom=False)
    else:
        plt.xlabel("sudden_change [ms]", fontsize=20)

    #plt.xlim(15, 18)   # 必要なら調整
    plt.grid(True)
    plt.tick_params(labelsize=14)

plt.tight_layout()
plt.subplots_adjust(hspace=0.25)
plt.legend(handles=[red_patch, blue_patch], loc='upper right', fontsize=16)

plt.show()