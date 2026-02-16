#周波数ごとの振幅比(÷Irmp)、位相差、コヒーレンスをプロットする
#振幅比のみlogスケール
#tatejiku_listでプロットする特徴量を決め、dfのcsvを設定する
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("/Users/tanabeeito/Desktop/卒業研究/result/1chmag_result/N=1024/result.csv")

tatejiku_list = ["amp", "phase", "coherence"]

df_plot = df.dropna(subset=["amp", "phase", "coherence", "Irmp", "frmp", "valid", "sudden_change"])
#df_plot = df_plot[df_plot["sudden_change"] <= 16.5]
df_no  = df_plot[df_plot["valid"] == 0]
df_yes = df_plot[df_plot["valid"] == 1]

plt.rcParams["font.size"] = 20

for tatejiku in tatejiku_list:
    plt.figure()
    if tatejiku == "amp":
        y_no  = df_no[tatejiku]  / df_no["Irmp"]
        y_yes = df_yes[tatejiku] / df_yes["Irmp"]
        plt.yscale("log")
        ylabel = f"{tatejiku} / Irmp"
        title  = "Amp Ratio / Irmp"
    elif tatejiku == "phase":
        y_no  = df_no[tatejiku]
        y_yes = df_yes[tatejiku]
        ylabel = "Phase difference [rad]"
        title  = "Phase difference"
    elif tatejiku == "coherence":
        y_no  = df_no[tatejiku]
        y_yes = df_yes[tatejiku]
        ylabel = "Coherence"
        title  = "Coherence"

    plt.scatter(df_no["frmp"],  y_no,  s=10, alpha=0.5, label="no collapse")
    plt.scatter(df_yes["frmp"], y_yes, s=10, alpha=0.5, label="collapse")

    plt.title(title)
    plt.xlabel("frmp [Hz]")
    plt.ylabel(ylabel)
    plt.legend(fontsize=18)
    plt.grid(True)
    plt.show()